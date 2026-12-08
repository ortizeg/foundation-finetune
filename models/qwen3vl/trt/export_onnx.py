"""Export the fine-tuned Qwen3-VL-4B to two fp16 ONNX graphs for TensorRT.

vision.onnx  patches [N, 1536] of one fixed 1920x1088 image -> image embeddings
             and the three DeepStack feature maps
text.onnx    Q new positions (Q = whole prompt, or 1 per generated token) plus a
             static KV cache -> last-position logits and the new K/V slice

Rotary tables are computed outside the text graph (fp32 on the host): angles from
positions in the thousands are not representable in fp16. RMSNorm is rewritten to
divide by the absolute maximum first, so squaring cannot overflow fp16.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import torch
from PIL import Image
from torch import nn
from transformers import AutoProcessor, Qwen3VLForConditionalGeneration
from transformers.models.qwen3_vl import modeling_qwen3_vl as mq

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from qfmt import PROMPT  # noqa: E402

MAX_PIXELS = 2_100_000
CACHE_LEN = 3584  # 2090 prompt tokens + room for 1494 generated (830 was the longest seen)


class SafeRMSNorm(nn.Module):
    def __init__(self, norm: nn.Module) -> None:
        super().__init__()
        self.weight = norm.weight
        self.eps = norm.variance_epsilon

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        y = x / (x.abs().amax(dim=-1, keepdim=True) + 1e-4)
        return self.weight * (y * torch.rsqrt(y.pow(2).mean(-1, keepdim=True) + self.eps))


class Vision(nn.Module):
    def __init__(self, visual: nn.Module, grid: torch.Tensor) -> None:
        super().__init__()
        self.v = visual
        dev = visual.patch_embed.proj.weight.device
        grid = grid.to(dev)
        with torch.no_grad():
            idx, w = mq.get_vision_interpolation_indices_and_weights(
                grid, num_grid_per_side=visual.num_grid_per_side,
                mode=visual.interpolation_mode,
                align_corners=visual.interpolation_align_corners,
                spatial_merge_size=visual.config.spatial_merge_size, kwargs={})
            pos = mq.get_vision_position_ids(grid, visual.spatial_merge_size, kwargs={})
            cu, _ = mq.get_vision_attention_seqlens(grid, visual.config, kwargs={})
            pos_embed = (visual.pos_embed(idx).float() * w[:, :, None].float()).sum(1)
            cos, sin = visual.rotary_pos_emb(pos_embed, pos)
        self.register_buffer("pos_embed", pos_embed.half())
        self.register_buffer("cos", cos.float())
        self.register_buffer("sin", sin.float())
        self.register_buffer("cu", cu)

    def forward(self, pixel_values: torch.Tensor):
        v = self.v
        proj = v.patch_embed.proj
        # Conv3d with kernel == stride is a linear layer on the flattened patch.
        x = pixel_values @ proj.weight.flatten(1).t() + proj.bias + self.pos_embed
        deep = []
        for i, blk in enumerate(v.blocks):
            x = blk(x, cu_seqlens=self.cu, position_embeddings=(self.cos, self.sin))
            if i in v.deepstack_visual_indexes:
                deep.append(v.deepstack_merger_list[v.deepstack_visual_indexes.index(i)](x))
        return v.merger(x), torch.stack(deep)


def rotate_half(x: torch.Tensor) -> torch.Tensor:
    a, b = x.chunk(2, dim=-1)
    return torch.cat((-b, a), dim=-1)


class Text(nn.Module):
    def __init__(self, lm: nn.Module, head: nn.Module) -> None:
        super().__init__()
        self.lm = lm
        self.head = head
        for layer in lm.layers:
            layer.input_layernorm = SafeRMSNorm(layer.input_layernorm)
            layer.post_attention_layernorm = SafeRMSNorm(layer.post_attention_layernorm)
            layer.self_attn.q_norm = SafeRMSNorm(layer.self_attn.q_norm)
            layer.self_attn.k_norm = SafeRMSNorm(layer.self_attn.k_norm)
        lm.norm = SafeRMSNorm(lm.norm)

    def forward(self, inputs_embeds: torch.Tensor, deepstack: torch.Tensor, cos: torch.Tensor,
                sin: torch.Tensor, cache_k: torch.Tensor, cache_v: torch.Tensor,
                mask: torch.Tensor):
        """inputs_embeds [1,Q,H], deepstack [3,Q,H], cos/sin [1,Q,D], cache [layers,kv,L,D],
        mask [1,1,Q,L+Q]."""
        x = inputs_embeds
        c, s = cos[:, :, None], sin[:, :, None]
        new_k, new_v = [], []
        for i, layer in enumerate(self.lm.layers):
            a = layer.self_attn
            d, groups = a.head_dim, a.num_key_value_groups
            kv = cache_k.shape[1]
            h = layer.input_layernorm(x)
            q = a.q_norm(a.q_proj(h).view(1, -1, kv * groups, d))
            k = a.k_norm(a.k_proj(h).view(1, -1, kv, d))
            v = a.v_proj(h).view(1, -1, kv, d)
            q = q * c + rotate_half(q) * s
            k = k * c + rotate_half(k) * s
            k = k[0].transpose(0, 1)  # [kv, Q, d]
            v = v[0].transpose(0, 1)
            new_k.append(k)
            new_v.append(v)
            keys = torch.cat([cache_k[i], k], dim=1)  # [kv, L+Q, d]
            vals = torch.cat([cache_v[i], v], dim=1)
            # [kv, groups*Q, d] so each key/value head is multiplied once, not repeated.
            q = q[0].transpose(0, 1).reshape(kv, -1, d) * a.scaling
            w = (q @ keys.transpose(1, 2)).reshape(kv, groups, -1, keys.shape[1]) + mask
            w = w.softmax(dim=-1).reshape(kv, -1, keys.shape[1])
            y = (w @ vals).reshape(kv * groups, -1, d).transpose(0, 1)
            x = x + a.o_proj(y.reshape(1, -1, kv * groups * d))
            x = x + layer.mlp(layer.post_attention_layernorm(x))
            if i < deepstack.shape[0]:
                x = x + deepstack[i : i + 1]
        logits = self.head(self.lm.norm(x[:, -1:]))[:, 0]
        return logits, torch.stack(new_k), torch.stack(new_v)


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--ckpt", required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--part", choices=["vision", "text"], required=True)
    a = p.parse_args()
    out = a.out / a.part
    out.mkdir(parents=True, exist_ok=True)
    processor = AutoProcessor.from_pretrained(a.ckpt)
    processor.image_processor.size = {**dict(processor.image_processor.size),
                                      "longest_edge": MAX_PIXELS}
    msgs = [{"role": "user", "content": [{"type": "image", "image": Image.new("RGB", (1920, 1080))},
                                         {"type": "text", "text": PROMPT}]}]
    inp = processor.apply_chat_template(msgs, tokenize=True, add_generation_prompt=True,
                                        return_dict=True, return_tensors="pt")
    print("prompt tokens", inp["input_ids"].shape[1], "grid", inp["image_grid_thw"].tolist(),  # noqa: T201
          "pixel_values", tuple(inp["pixel_values"].shape), flush=True)
    model = Qwen3VLForConditionalGeneration.from_pretrained(
        a.ckpt, dtype=torch.float16, attn_implementation="sdpa").cuda().eval()
    if a.part == "vision":
        net = Vision(model.model.visual, inp["image_grid_thw"]).eval()
        pv = inp["pixel_values"].cuda().half()
        with torch.no_grad():
            img, deep = net(pv)
            ref = model.model.visual(pv, grid_thw=inp["image_grid_thw"].cuda())
            diff = (img - ref.pooler_output).abs()
            print("vision vs HF: max", float(diff.max()), "mean", float(diff.mean()),  # noqa: T201
                  "ref abs mean", float(ref.pooler_output.abs().mean()), flush=True)
            torch.onnx.export(net, (pv,), str(out / "vision.onnx"), input_names=["pixel_values"],
                              output_names=["image_embeds", "deepstack"], opset_version=17)
        return
    cfg = model.config.text_config
    layers, kv, d = cfg.num_hidden_layers, cfg.num_key_value_heads, cfg.head_dim
    net = Text(model.model.language_model, model.lm_head).eval()
    q = 4
    z = lambda *s: torch.zeros(s, dtype=torch.float16, device="cuda")  # noqa: E731
    mask = torch.full((1, 1, q, CACHE_LEN + q), -65000.0, dtype=torch.float16, device="cuda")
    mask[0, 0, :, CACHE_LEN:] = torch.triu(mask[0, 0, :, CACHE_LEN:], diagonal=1)
    dummy = (z(1, q, cfg.hidden_size), z(3, q, cfg.hidden_size), z(1, q, d), z(1, q, d),
             z(layers, kv, CACHE_LEN, d), z(layers, kv, CACHE_LEN, d), mask)
    dyn = {"inputs_embeds": {1: "q"}, "deepstack": {1: "q"}, "cos": {1: "q"}, "sin": {1: "q"},
           "mask": {2: "q", 3: "t"}, "new_k": {2: "q"}, "new_v": {2: "q"}}
    with torch.no_grad():
        torch.onnx.export(net, dummy, str(out / "text.onnx"),
                          input_names=["inputs_embeds", "deepstack", "cos", "sin", "cache_k",
                                       "cache_v", "mask"],
                          output_names=["logits", "new_k", "new_v"], dynamic_axes=dyn,
                          opset_version=17)
    torch.save(model.model.language_model.embed_tokens.weight.detach().cpu(),
               a.out / "embed_tokens.pt")


if __name__ == "__main__":
    main()
