"""Export a fine-tuned SmolVLM2-2.2B (LoRA merged) to two fp16 ONNX graphs.

vision.onnx  the 13 tiles of one 1920x1080 frame -> image tokens (SigLIP, pixel
             shuffle, connector)
text.onnx    Q new positions plus a KV cache of T positions -> last-position
             logits and the new K/V slice

RMSNorm divides by the absolute maximum before squaring (fp16 overflow).
"""

from __future__ import annotations

import argparse
from pathlib import Path

import torch
from PIL import Image
from torch import nn
from transformers import AutoModelForImageTextToText, AutoProcessor

import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from smol_common import MODEL_ID, PROMPT, _user_msg  # noqa: E402


class SafeRMSNorm(nn.Module):
    def __init__(self, norm: nn.Module) -> None:
        super().__init__()
        self.weight = norm.weight
        self.eps = norm.variance_epsilon

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        m = x.abs().amax(dim=-1, keepdim=True) + 1e-4
        y = x / m
        return self.weight * (y * torch.rsqrt(y.pow(2).mean(-1, keepdim=True) + 1e-6))


class Vision(nn.Module):
    def __init__(self, model: nn.Module) -> None:
        super().__init__()
        vt = model.model.vision_model
        self.vt, self.connector = vt, model.model.connector
        side = vt.embeddings.num_patches_per_side
        n = (vt.config.image_size // vt.patch_size) ** 2
        assert n == side * side, "unpadded square tiles expected"
        # The model buckets patch coordinates computed in the pixel dtype. In fp16 some
        # i/27 round down into the previous bucket, so this is not the identity grid;
        # reproduce it as the fp16 PyTorch model computes it (unpadded tiles).
        dev = vt.embeddings.position_embedding.weight.device
        bounds = torch.arange(1 / side, 1.0, 1 / side, device=dev)
        coords = torch.arange(side, device=dev, dtype=torch.float32) * (1.0 / side)
        coords = torch.clamp(coords, max=1.0 - 1e-6).to(torch.float16)
        bucket = torch.bucketize(coords, bounds, right=True)
        ids = (bucket[:, None] * side + bucket[None, :]).reshape(-1)
        self.register_buffer("pos", vt.embeddings.position_embedding.weight[ids][None].detach())

    def forward(self, pixel_values: torch.Tensor) -> torch.Tensor:
        x = self.vt.embeddings.patch_embedding(pixel_values).flatten(2).transpose(1, 2) + self.pos
        for layer in self.vt.encoder.layers:
            x = layer(x, None)
        x = self.connector(self.vt.post_layernorm(x))
        return x.reshape(-1, x.shape[-1])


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
        lm.norm = SafeRMSNorm(lm.norm)

    def forward(self, inputs_embeds: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor,
                cache_k: torch.Tensor, cache_v: torch.Tensor, mask: torch.Tensor):
        x = inputs_embeds
        c, s = cos[:, None], sin[:, None]
        new_k, new_v = [], []
        for i, layer in enumerate(self.lm.layers):
            a = layer.self_attn
            d = a.head_dim
            heads = cache_k.shape[1]
            h = layer.input_layernorm(x)
            q = a.q_proj(h).view(1, -1, heads, d).transpose(1, 2)
            k = a.k_proj(h).view(1, -1, heads, d).transpose(1, 2)
            v = a.v_proj(h).view(1, -1, heads, d).transpose(1, 2)
            q = q * c + rotate_half(q) * s
            k = (k * c + rotate_half(k) * s)[0]
            v = v[0]
            new_k.append(k)
            new_v.append(v)
            keys = torch.cat([cache_k[i], k], dim=1)
            vals = torch.cat([cache_v[i], v], dim=1)
            w = (q[0] * a.scaling) @ keys.transpose(1, 2) + mask[0]
            y = (w.softmax(dim=-1) @ vals).transpose(0, 1)
            x = x + a.o_proj(y.reshape(1, -1, heads * d))
            x = x + layer.mlp(layer.post_attention_layernorm(x))
        logits = self.head(self.lm.norm(x[:, -1:]))[:, 0]
        return logits, torch.stack(new_k), torch.stack(new_v)


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--base", default=MODEL_ID)
    p.add_argument("--adapter", required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--part", choices=["vision", "text"], required=True)
    a = p.parse_args()
    from peft import PeftModel

    out = a.out / a.part
    out.mkdir(parents=True, exist_ok=True)
    proc = AutoProcessor.from_pretrained(a.base)
    base = AutoModelForImageTextToText.from_pretrained(a.base, dtype=torch.float16,
                                                       _attn_implementation="sdpa")
    model = PeftModel.from_pretrained(base, a.adapter).merge_and_unload().half().cuda().eval()
    prompt = proc.apply_chat_template([_user_msg(PROMPT)], add_generation_prompt=True,
                                      tokenize=False)
    im = Image.effect_noise((1920, 1080), 64).convert("RGB")
    enc = proc(text=[prompt], images=[[im]], return_tensors="pt")
    pv = enc["pixel_values"][0].cuda().half()
    print("pixel_values", tuple(pv.shape), "tokens", enc["input_ids"].shape[1],  # noqa: T201
          "mask all ones", bool(enc["pixel_attention_mask"].all()), flush=True)
    with torch.no_grad():
        if a.part == "vision":
            net = Vision(model).eval()
            ref = model.model.get_image_features(
                enc["pixel_values"].cuda().half(),
                enc["pixel_attention_mask"].cuda()).pooler_output
            ref = ref.reshape(-1, ref.shape[-1])
            diff = (net(pv) - ref).abs()
            print("vision vs HF max", float(diff.max()), "mean", float(diff.mean()),  # noqa: T201
                  "ref abs mean", float(ref.abs().mean()), flush=True)
            torch.onnx.export(net, (pv,), str(out / "vision.onnx"), input_names=["pixel_values"],
                              output_names=["image_embeds"], opset_version=17)
            return
        lm = model.model.text_model
        cfg = model.config.text_config
        torch.save(lm.embed_tokens.weight.detach().cpu(), a.out / "embed_tokens.pt")
        layers, heads, d = cfg.num_hidden_layers, cfg.num_key_value_heads, cfg.head_dim
        net = Text(lm, model.lm_head).eval()
        q, t = 4, 8
        z = lambda *s: torch.zeros(s, dtype=torch.float16, device="cuda")  # noqa: E731
        dummy = (z(1, q, cfg.hidden_size), z(1, q, d), z(1, q, d), z(layers, heads, t, d),
                 z(layers, heads, t, d), z(1, 1, q, t + q))
        dyn = {"inputs_embeds": {1: "q"}, "cos": {1: "q"}, "sin": {1: "q"},
               "cache_k": {2: "t"}, "cache_v": {2: "t"}, "mask": {2: "q", 3: "n"},
               "new_k": {2: "q"}, "new_v": {2: "q"}}
        torch.onnx.export(net, dummy, str(out / "text.onnx"),
                          input_names=["inputs_embeds", "cos", "sin", "cache_k", "cache_v", "mask"],
                          output_names=["logits", "new_k", "new_v"], dynamic_axes=dyn,
                          opset_version=17)


if __name__ == "__main__":
    main()
