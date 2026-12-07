"""Export a fine-tuned Florence-2 to two ONNX graphs for TensorRT.

encoder.onnx  pixel_values, input_ids -> cross-attention K and V of every decoder
              layer (DaViT, projector, prompt merge, BART encoder, k/v projections)
decoder.onnx  one token + position + self-attention KV cache -> logits and the
              new K/V slice (the caller writes it into the cache)
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import torch
from torch import nn

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import ff2  # noqa: E402

MAX_LEN = 401  # decoder_start + max_new_tokens=400


class Encoder(nn.Module):
    def __init__(self, model: nn.Module) -> None:
        super().__init__()
        self.model = model

    def forward(self, pixel_values: torch.Tensor, input_ids: torch.Tensor):
        m = self.model
        text = m.get_input_embeddings()(input_ids)
        embeds, mask = m._merge_input_ids_with_image_features(m._encode_image(pixel_values), text)
        hidden = m.language_model.model.encoder(
            inputs_embeds=embeds, attention_mask=mask, return_dict=True).last_hidden_state
        ks, vs = [], []
        for layer in m.language_model.model.decoder.layers:
            a = layer.encoder_attn
            ks.append(a.k_proj(hidden)[0].view(-1, a.num_heads, a.head_dim).transpose(0, 1))
            vs.append(a.v_proj(hidden)[0].view(-1, a.num_heads, a.head_dim).transpose(0, 1))
        return torch.stack(ks), torch.stack(vs)  # [layers, heads, src, dim]


def _attend(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, mask: torch.Tensor | None):
    """q [heads, 1, dim] (already scaled), k/v [heads, src, dim] -> [1, 1, embed]."""
    w = q @ k.transpose(-1, -2)
    if mask is not None:
        w = w + mask
    out = w.softmax(dim=-1) @ v
    return out.transpose(0, 1).reshape(1, 1, -1)


class DecoderStep(nn.Module):
    def __init__(self, model: nn.Module) -> None:
        super().__init__()
        lm = model.language_model
        self.dec = lm.model.decoder
        self.lm_head = lm.lm_head
        self.register_buffer("bias", lm.final_logits_bias)

    def forward(self, token: torch.Tensor, position: torch.Tensor, cache_k: torch.Tensor,
                cache_v: torch.Tensor, mask: torch.Tensor, cross_k: torch.Tensor,
                cross_v: torch.Tensor):
        d = self.dec
        pos = d.embed_positions.weight[position + d.embed_positions.offset]  # [1, embed]
        x = d.layernorm_embedding(d.embed_tokens(token) + pos[None])
        new_k, new_v = [], []
        full_mask = torch.cat([mask, torch.zeros_like(mask[:, :1])], dim=1)[None]  # [1, 1, L+1]
        for i, layer in enumerate(d.layers):
            a = layer.self_attn
            h, dim = a.num_heads, a.head_dim
            q = (a.q_proj(x) * a.scaling).view(1, h, dim).transpose(0, 1)
            k = a.k_proj(x).view(1, h, dim).transpose(0, 1)
            v = a.v_proj(x).view(1, h, dim).transpose(0, 1)
            new_k.append(k)
            new_v.append(v)
            y = _attend(q, torch.cat([cache_k[i], k], dim=1), torch.cat([cache_v[i], v], dim=1),
                        full_mask)
            x = layer.self_attn_layer_norm(x + a.out_proj(y))
            c = layer.encoder_attn
            q = (c.q_proj(x) * c.scaling).view(1, h, dim).transpose(0, 1)
            y = _attend(q, cross_k[i], cross_v[i], None)
            x = layer.encoder_attn_layer_norm(x + c.out_proj(y))
            x = layer.final_layer_norm(x + layer.fc2(layer.activation_fn(layer.fc1(x))))
        logits = self.lm_head(x)[0] + self.bias
        return logits, torch.stack(new_k), torch.stack(new_v)


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--ckpt", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    model, processor = ff2.load_ckpt(a.ckpt, dtype=torch.float32)
    model.eval()
    from PIL import Image

    enc_in = processor(text=[ff2.TASK], images=[Image.new("RGB", (1920, 1080))],
                       return_tensors="pt")
    pv, ids = enc_in["pixel_values"], enc_in["input_ids"]
    print("pixel_values", tuple(pv.shape), "prompt ids", ids.tolist(), flush=True)  # noqa: T201
    enc = Encoder(model).eval()
    with torch.no_grad():
        ck, cv = enc(pv, ids)
        torch.onnx.export(enc, (pv, ids), str(a.out / "encoder.onnx"),
                          input_names=["pixel_values", "input_ids"],
                          output_names=["cross_k", "cross_v"], opset_version=17)
    layers, heads, _, dim = ck.shape
    step = DecoderStep(model).eval()
    cache = torch.zeros(layers, heads, MAX_LEN, dim)
    mask = torch.full((1, MAX_LEN), -1e4)
    dummy = (torch.tensor([[2]]), torch.tensor([0]), cache, cache.clone(), mask, ck, cv)
    with torch.no_grad():
        # Parity of the hand-written step with the HF decoder on the first token.
        logits = step(*dummy)[0]
        ref = model.language_model(
            attention_mask=torch.ones(1, ck.shape[2]), decoder_input_ids=torch.tensor([[2]]),
            inputs_embeds=model._merge_input_ids_with_image_features(
                model._encode_image(pv), model.get_input_embeddings()(ids))[0]).logits[:, -1]
        print("decoder step vs HF max |diff|", float((logits - ref).abs().max()), flush=True)  # noqa: T201
        torch.onnx.export(step, dummy, str(a.out / "decoder.onnx"),
                          input_names=["token", "position", "cache_k", "cache_v", "mask",
                                       "cross_k", "cross_v"],
                          output_names=["logits", "new_k", "new_v"], opset_version=17)


if __name__ == "__main__":
    main()
