"""Export a fine-tuned PaliGemma 2 (LoRA merged) to two fp16 ONNX graphs.

vision.onnx  pixel_values -> projected image tokens, already in the decoder's
             input scale
text.onnx    Q new positions (the whole prefix, or one generated token) plus a KV
             cache of T positions -> last-position logits and the new K/V slice

Gemma 2 in fp16: the residual stream is carried divided by RESIDUAL_SCALE. Every
sub-layer starts with an RMSNorm (scale invariant) and ends with one whose output
is divided by the same factor, so the maths is unchanged and large residuals stay
inside the fp16 range. RMSNorm divides by the absolute maximum before squaring.
Even layers use Gemma 2's sliding window, expressed in the second mask.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import torch
from torch import nn
from transformers import PaliGemmaForConditionalGeneration, PaliGemmaProcessor

RESIDUAL_SCALE = 8.0


class SafeRMSNorm(nn.Module):
    def __init__(self, norm: nn.Module) -> None:
        super().__init__()
        self.weight = norm.weight
        self.eps = norm.eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        m = x.abs().amax(dim=-1, keepdim=True) + 1e-4
        y = x / m
        # eps / m^2 keeps the epsilon's meaning after the division.
        return (1.0 + self.weight) * (y * torch.rsqrt(y.pow(2).mean(-1, keepdim=True) + 1e-6 / (m * m + 1.0)))


class Vision(nn.Module):
    def __init__(self, model: nn.Module) -> None:
        super().__init__()
        self.tower = model.vision_tower
        self.projector = model.multi_modal_projector

    def forward(self, pixel_values: torch.Tensor) -> torch.Tensor:
        x = self.projector(self.tower(pixel_values).last_hidden_state)
        # PaliGemma divides by sqrt(hidden) and Gemma 2 multiplies it back.
        return x / RESIDUAL_SCALE


def rotate_half(x: torch.Tensor) -> torch.Tensor:
    a, b = x.chunk(2, dim=-1)
    return torch.cat((-b, a), dim=-1)


class Text(nn.Module):
    def __init__(self, lm: nn.Module, head: nn.Module, cfg) -> None:
        super().__init__()
        self.lm = lm
        self.head = head
        self.softcap = cfg.attn_logit_softcapping
        self.final_softcap = cfg.final_logit_softcapping
        for layer in lm.layers:
            for name in ("input_layernorm", "post_attention_layernorm",
                         "pre_feedforward_layernorm", "post_feedforward_layernorm"):
                setattr(layer, name, SafeRMSNorm(getattr(layer, name)))
        lm.norm = SafeRMSNorm(lm.norm)

    def forward(self, inputs_embeds: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor,
                cache_k: torch.Tensor, cache_v: torch.Tensor, mask: torch.Tensor,
                mask_sliding: torch.Tensor):
        """inputs_embeds [1,Q,H] (divided by RESIDUAL_SCALE), cos/sin [1,Q,D],
        cache [layers,kv,T,D], masks [1,1,Q,T+Q]."""
        x = inputs_embeds
        c, s = cos[:, None], sin[:, None]
        new_k, new_v = [], []
        for i, layer in enumerate(self.lm.layers):
            a = layer.self_attn
            d, groups = a.head_dim, a.num_key_value_groups
            kv = cache_k.shape[1]
            h = layer.input_layernorm(x)
            q = a.q_proj(h).view(1, -1, kv * groups, d).transpose(1, 2)
            k = a.k_proj(h).view(1, -1, kv, d).transpose(1, 2)
            v = a.v_proj(h).view(1, -1, kv, d).transpose(1, 2)
            q = q * c + rotate_half(q) * s
            k = (k * c + rotate_half(k) * s)[0]
            v = v[0]
            new_k.append(k)
            new_v.append(v)
            keys = torch.cat([cache_k[i], k], dim=1)
            vals = torch.cat([cache_v[i], v], dim=1)
            q = q[0].reshape(kv, -1, d) * a.scaling  # [kv, groups*Q, d]
            w = q @ keys.transpose(1, 2)
            w = torch.tanh(w * (1.0 / self.softcap)) * self.softcap
            w = w.reshape(kv, groups, -1, keys.shape[1]) + (mask_sliding if i % 2 == 0 else mask)
            w = w.softmax(dim=-1).reshape(kv, -1, keys.shape[1])
            y = (w @ vals).reshape(kv * groups, -1, d).transpose(0, 1)
            y = a.o_proj(y.reshape(1, -1, kv * groups * d))
            x = x + layer.post_attention_layernorm(y) * (1.0 / RESIDUAL_SCALE)
            y = layer.mlp(layer.pre_feedforward_layernorm(x))
            x = x + layer.post_feedforward_layernorm(y) * (1.0 / RESIDUAL_SCALE)
        logits = self.head(self.lm.norm(x[:, -1:]))[:, 0]
        logits = torch.tanh(logits * (1.0 / self.final_softcap)) * self.final_softcap
        return logits, torch.stack(new_k), torch.stack(new_v)


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--base", required=True)
    p.add_argument("--adapter", required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--part", choices=["vision", "text"], required=True)
    a = p.parse_args()
    from peft import PeftModel
    from PIL import Image

    out = a.out / a.part
    out.mkdir(parents=True, exist_ok=True)
    proc = PaliGemmaProcessor.from_pretrained(a.adapter)
    base = PaliGemmaForConditionalGeneration.from_pretrained(a.base, torch_dtype=torch.float16,
                                                             attn_implementation="sdpa")
    model = PeftModel.from_pretrained(base, a.adapter).merge_and_unload().half().cuda().eval()
    enc = proc(text=["<image>detect player"], images=[Image.new("RGB", (1920, 1080))],
               return_tensors="pt")
    pv = enc["pixel_values"].cuda().half()
    print("pixel_values", tuple(pv.shape), flush=True)  # noqa: T201
    with torch.no_grad():
        if a.part == "vision":
            net = Vision(model).eval()
            ref = model.get_image_features(pv) * model.config.text_config.hidden_size**0.5
            diff = (net(pv) * RESIDUAL_SCALE - ref).abs()
            print("vision vs HF max", float(diff.max()), "ref abs mean",  # noqa: T201
                  float(ref.abs().mean()), flush=True)
            torch.onnx.export(net, (pv,), str(out / "vision.onnx"), input_names=["pixel_values"],
                              output_names=["image_embeds"], opset_version=17)
            return
        cfg = model.config.text_config
        lm = model.language_model.model
        layers, kv, d = cfg.num_hidden_layers, cfg.num_key_value_heads, cfg.head_dim
        torch.save(lm.embed_tokens.weight.detach().cpu(), a.out / "embed_tokens.pt")
        net = Text(lm, model.language_model.lm_head, cfg).eval()
        q, t = 4, 8
        z = lambda *s: torch.zeros(s, dtype=torch.float16, device="cuda")  # noqa: E731
        dummy = (z(1, q, cfg.hidden_size), z(1, q, d), z(1, q, d), z(layers, kv, t, d),
                 z(layers, kv, t, d), z(1, 1, q, t + q), z(1, 1, q, t + q))
        dyn = {"inputs_embeds": {1: "q"}, "cos": {1: "q"}, "sin": {1: "q"},
               "cache_k": {2: "t"}, "cache_v": {2: "t"}, "mask": {2: "q", 3: "n"},
               "mask_sliding": {2: "q", 3: "n"}, "new_k": {2: "q"}, "new_v": {2: "q"}}
        torch.onnx.export(net, dummy, str(out / "text.onnx"),
                          input_names=["inputs_embeds", "cos", "sin", "cache_k", "cache_v",
                                       "mask", "mask_sliding"],
                          output_names=["logits", "new_k", "new_v"], dynamic_axes=dyn,
                          opset_version=17, do_constant_folding=False)


if __name__ == "__main__":
    main()
