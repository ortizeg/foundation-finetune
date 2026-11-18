"""Export the fine-tuned SAM 3 box detector to a static batch-1 ONNX graph for TensorRT.

    python models/sam3/trt/export_onnx.py --ckpt best.pt --out sam3_full.onnx [--check-dir valid/]

Graph: ``images`` [1, 3, 1008, 1008] float32 (already resized to 1008x1008 and normalised with
mean/std 0.5, i.e. the output of ``ffm_sam3.infer.Sam3BoxPredictor.transform``) ->
``scores`` [300], ``labels`` [300] int32, ``boxes`` [300, 4] (xyxy, normalised to 0-1, clamped).

Inside the graph: ViT-L trunk + neck, geometry encoder (CLS token only: no box/point prompts),
fusion encoder, DETR decoder + presence token, dot-product scoring, box head, score =
sigmoid(logit) x sigmoid(presence), cxcywh -> xyxy, top-300 over the 5 x 200 (class, query)
pairs. Baked in as constants: the five class-text features (player, ball, referee, rim,
number) from the fine-tuned text encoder, which is dropped from the graph.

Outside the graph (host): PIL -> resize/normalise, score >= 0.01 filter, x (W, H, W, H).

Export-only rewrites (same function, checked numerically against the PyTorch predictor
with ``--check-dir``):

1. ``vitdet.addmm_act`` -> plain ``act(fc1(x))`` (the fused bf16/fp16 kernel does not trace).
2. ViT RoPE: complex ``view_as_complex``/``polar`` -> upstream's own real-valued path
   (``use_rope_real``; ONNX has no complex dtype).
3. Geometry encoder with no geometric prompts: the zero-size point/box branches (empty
   ``roi_align``, zero-length concats) are dropped, leaving the CLS token through the 3
   cross-attention layers, which is what they reduce to.
"""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

import torch
from torch import nn

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from ffm_sam3.build import load_finetuned  # noqa: E402
from ffm_sam3.infer import CLASSES, RESOLUTION, Sam3BoxPredictor  # noqa: E402

TOPK = 300


def unfuse_mlp() -> None:
    import sam3.model.vitdet as vitdet

    vitdet.addmm_act = lambda activation, linear, x: activation()(linear(x))


def explicit_sdpa() -> None:
    """Replace F.scaled_dot_product_attention with its plain matmul/softmax form.

    The TorchScript exporter decomposes SDPA with sqrt(scale) applied to q and k separately; this
    writes it as (q @ k^T) * scale (+ mask) -> softmax -> @ v instead, which TensorRT's MHA
    pattern matching sees in its canonical form.
    """
    import math

    import torch.nn.functional as F  # noqa: N812

    def sdpa(q, k, v, attn_mask=None, dropout_p=0.0, is_causal=False, scale=None, enable_gqa=False):
        assert not is_causal and dropout_p == 0.0
        s = scale if scale is not None else 1.0 / math.sqrt(q.shape[-1])
        a = torch.matmul(q, k.transpose(-2, -1)) * s
        if attn_mask is not None:
            if attn_mask.dtype == torch.bool:
                a = a.masked_fill(~attn_mask, float("-inf"))
            else:
                a = a + attn_mask
        return torch.matmul(a.softmax(-1), v)

    F.scaled_dot_product_attention = sdpa


def rope_matmul() -> None:
    """RoPE without strided slices: x * cos + (x @ R) * sin, R a fixed signed pair-swap matrix.

    Upstream's real path splits the interleaved (re, im) pairs with ``reshape(..., -1, 2)[..., 0]``
    (strided slices). Same function: out[2i] = a*c - b*s, out[2i+1] = b*c + a*s.
    """
    import sam3.model.vitdet as vitdet

    cache = {}

    def consts(fr, fi, d, dev):
        key = (fr.data_ptr(), d)
        if key not in cache:
            r = torch.zeros(d, d, device=dev)
            idx = torch.arange(0, d, 2, device=dev)
            r[idx + 1, idx] = -1.0
            r[idx, idx + 1] = 1.0
            cache[key] = (fr.repeat_interleave(2, -1)[None, None], fi.repeat_interleave(2, -1)[None, None], r)
        return cache[key]

    def apply(xq, xk, freqs_cis_real, freqs_cis_imag, repeat_freqs_k=False):
        assert not repeat_freqs_k
        c, s, r = consts(freqs_cis_real, freqs_cis_imag, xq.shape[-1], xq.device)
        q, k = xq.float(), xk.float()
        return (q * c + (q @ r) * s).type_as(xq), (k * c + (k @ r) * s).type_as(xk)

    vitdet.apply_rotary_enc_real = apply
    vitdet._ffm_rope_cache = cache


def rope_gather() -> None:
    """RoPE without strided slices or a matmul: x * cos + x[..., swap] * sin_signed.

    ``swap`` exchanges each interleaved (re, im) pair (a constant-index Gather on the last
    axis) and ``sin_signed`` carries the sign: out[2i] = a*c - b*s, out[2i+1] = b*c + a*s.
    """
    import sam3.model.vitdet as vitdet

    def apply(xq, xk, freqs_cis_real, freqs_cis_imag, repeat_freqs_k=False):
        assert not repeat_freqs_k
        d = xq.shape[-1]
        c = freqs_cis_real.repeat_interleave(2, -1)[None, None]
        sign = torch.tensor([-1.0, 1.0], device=xq.device).repeat(d // 2)
        s = (freqs_cis_imag.repeat_interleave(2, -1) * sign)[None, None]
        idx = torch.arange(d, device=xq.device).view(-1, 2).flip(-1).reshape(-1)
        q, k = xq.float(), xk.float()
        return (q * c + q.index_select(-1, idx) * s).type_as(xq), \
            (k * c + k.index_select(-1, idx) * s).type_as(xk)

    vitdet.apply_rotary_enc_real = apply


def attn_out_3d() -> None:
    """ViT attention output as [B, L, C] (4-D transpose) before proj, instead of upstream's
    5-D view(B, nH, H, W, d).permute(0, 2, 3, 1, 4): TensorRT 10.3 fp16 on sm75 mis-computes
    that 5-D shuffle when it is fused into the proj GEMM. Same function."""
    import sam3.model.vitdet as vitdet

    def forward(self, x):
        assert not self.cls_token and not self.use_rel_pos and not self.use_fa3
        four = x.ndim == 4
        if four:
            B, H, W, _ = x.shape
            L = H * W
        else:
            B, L, _ = x.shape
        qkv = self.qkv(x).reshape(B, L, 3, self.num_heads, -1)
        q, k, v = qkv.permute(2, 0, 3, 1, 4).unbind(0)
        q, k = self._apply_rope(q, k)
        o = torch.nn.functional.scaled_dot_product_attention(q, k, v)  # [B, nH, L, d]
        o = self.proj(o.transpose(1, 2).reshape(B, L, -1))
        return o.view(B, H, W, -1) if four else o

    vitdet.Attention.forward = forward


def rope_to_real(model: nn.Module) -> int:
    n = 0
    for mod in model.modules():
        if getattr(mod, "use_rope", False) and getattr(mod, "freqs_cis", None) is not None \
                and not getattr(mod, "use_ve_rope", False) and not mod.use_rope_real:
            fc = mod.freqs_cis
            mod.register_buffer("freqs_cis_real", fc.real.contiguous())
            mod.register_buffer("freqs_cis_imag", fc.imag.contiguous())
            mod.use_rope_real = True
            n += 1
    return n


def geo_cls_only(geo: nn.Module):
    """SequenceGeometryEncoder.forward with zero points and zero boxes."""

    def forward(img_feats, img_pos_embeds):
        mem = img_feats[-1]
        pos = img_pos_embeds[-1]
        bs = mem.shape[1]
        emb = geo.cls_embed.weight.view(1, 1, geo.d_model).expand(1, bs, geo.d_model)
        mask = torch.zeros(bs, 1, dtype=torch.bool, device=mem.device)
        if geo.final_proj is not None:
            emb = geo.norm(geo.final_proj(emb))
        if geo.encode is not None:
            for lay in geo.encode:
                emb = lay(tgt=emb, memory=mem, tgt_key_padding_mask=mask, pos=pos)
            emb = geo.encode_norm(emb)
        return emb, mask

    return forward


class Sam3Boxes(nn.Module):
    def __init__(self, model: nn.Module, text_out: dict[str, torch.Tensor]):
        super().__init__()
        self.m = model
        n = len(CLASSES)
        self.n = n
        self.register_buffer("img_ids", torch.zeros(n, dtype=torch.long))
        self.text_keys = []
        for k, v in text_out.items():
            if torch.is_tensor(v):
                self.register_buffer(f"txt_{k}", v.detach().clone())
                self.text_keys.append(k)
        # text ids are arange(n): features indexed in order, i.e. as stored
        self.geo = geo_cls_only(model.geometry_encoder)

    def forward(self, images: torch.Tensor, raw: bool = False):
        from sam3.model.data_misc import FindStage

        m = self.m
        bo = m.backbone.forward_image(images)
        for k in self.text_keys:
            bo[k] = getattr(self, f"txt_{k}")
        find = FindStage(img_ids=self.img_ids, text_ids=None, input_boxes=None,
                         input_boxes_mask=None, input_boxes_label=None,
                         input_points=None, input_points_mask=None)
        bo, img_feats, img_pos, _ = m._get_img_feats(bo, self.img_ids)
        geo_feats, geo_masks = self.geo(img_feats, img_pos)
        prompt = torch.cat([bo["language_features"], geo_feats], dim=0)
        prompt_mask = torch.cat([bo["language_mask"], geo_masks], dim=1)
        bo, enc, _ = m._run_encoder(bo, find, prompt, prompt_mask)
        out = {"encoder_hidden_states": enc["encoder_hidden_states"]}
        out, _ = m._run_decoder(memory=enc["encoder_hidden_states"], pos_embed=enc["pos_embed"],
                                src_mask=enc["padding_mask"], out=out, prompt=prompt,
                                prompt_mask=prompt_mask, encoder_out=enc)
        probs = out["pred_logits"].sigmoid()  # [n, Q, 1]
        presence = out["presence_logit_dec"].sigmoid().view(-1, 1, 1)
        scores = (probs * presence).reshape(-1)  # [n*Q]
        cx, cy, w, h = out["pred_boxes"].unbind(-1)
        boxes = torch.stack([cx - 0.5 * w, cy - 0.5 * h, cx + 0.5 * w, cy + 0.5 * h], -1)
        boxes = boxes.clamp(0, 1).reshape(-1, 4)
        q = out["pred_boxes"].shape[1]
        if raw:  # check path: every (class, query) pair, before top-k
            return scores, boxes
        top, idx = scores.topk(TOPK)
        labels = torch.div(idx, q, rounding_mode="floor").to(torch.int32)
        return top, labels, boxes[idx]


def build(ckpt: str, device: str = "cuda") -> tuple[Sam3Boxes, nn.Module]:
    model = load_finetuned(ckpt, device=device).float()
    for mod in model.modules():  # PositionEmbeddingSine precomputes its cache on "cuda"
        if isinstance(getattr(mod, "cache", None), dict):
            mod.cache = {k: v.to(device) for k, v in mod.cache.items()}
        if getattr(mod, "compilable_cord_cache", None) is not None:  # decoder box-RPB coords
            mod.compilable_cord_cache = tuple(t.to(device) for t in mod.compilable_cord_cache)
    with torch.inference_mode():
        text_out = model.backbone.forward_text(CLASSES, device=device)
    text_out = {k: v.float() if torch.is_floating_point(v) else v
                for k, v in text_out.items() if torch.is_tensor(v)}
    logging.info("text consts: " + ", ".join(f"{k}{tuple(v.shape)}:{v.dtype}" for k, v in text_out.items()))
    return Sam3Boxes(model, text_out).eval(), model


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--check-dir", default=None, help="images to compare vs the PyTorch predictor")
    ap.add_argument("--opset", type=int, default=17)
    ap.add_argument("--explicit-sdpa", action="store_true")
    ap.add_argument("--rope-matmul", action="store_true")
    ap.add_argument("--rope-gather", action="store_true")
    ap.add_argument("--attn-out-3d", action="store_true")
    ap.add_argument("--device", default="cuda", help="cpu: trace on CPU (explicit SDPA OOMs a T4)")
    a = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")

    wrapper, model = build(a.ckpt, a.device)
    if a.explicit_sdpa:
        explicit_sdpa()
    unfuse_mlp()  # reference and export both use the plain fp32 MLP
    imgs = sorted(Path(a.check_dir).glob("*.jpg"))[:3] if a.check_dir else []
    pred = Sam3BoxPredictor(model, CLASSES, dtype=torch.float32) if imgs else None
    refs = []
    for p in imgs:  # reference: upstream forward_grounding (complex RoPE, full geometry encoder)
        from PIL import Image
        from torchvision.transforms import v2
        x = pred.transform(v2.functional.to_image(Image.open(p).convert("RGB")).cuda()).unsqueeze(0)
        with torch.inference_mode():
            bo = model.backbone.forward_image(x)
            bo.update(pred.text_out)
            out = model.forward_grounding(backbone_out=bo, find_input=pred.find_stage,
                                          geometric_prompt=model._get_dummy_prompt(num_prompts=len(CLASSES)),
                                          find_target=None)
        sc = (out["pred_logits"].sigmoid() * out["presence_logit_dec"].sigmoid().view(-1, 1, 1)).reshape(-1)
        refs.append((x, sc, out["pred_boxes"].reshape(-1, 4)))
    if a.rope_matmul:
        rope_matmul()
    if a.rope_gather:
        rope_gather()
    if a.attn_out_3d:
        attn_out_3d()
    logging.info(f"rope -> real in {rope_to_real(model)} attention blocks")
    if hasattr(model.backbone, "language_backbone"):
        model.backbone.language_backbone = None  # not in the graph
    if a.device == "cuda":
        torch.cuda.empty_cache()
    for x, sc, bx in refs:
        with torch.inference_mode():
            s, b = wrapper(x, raw=True)
        cx, cy, w, h = bx.unbind(-1)
        rb = torch.stack([cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2], -1).clamp(0, 1)
        logging.info(f"check (rewritten vs upstream, fp32): max|dscore| {(s - sc).abs().max():.2e} "
                     f"max|dbox| (x1008 px) {(b - rb).abs().max() * RESOLUTION:.4f}")
    x = torch.zeros(1, 3, RESOLUTION, RESOLUTION, device=a.device)
    with torch.inference_mode():
        wrapper(x)
    import sam3.model.vitdet as vitdet
    getattr(vitdet, "_ffm_rope_cache", {}).clear()  # built under inference_mode: rebuild in the trace
    with torch.no_grad():
        torch.onnx.export(wrapper, (x,), a.out, input_names=["images"],
                          output_names=["scores", "labels", "boxes"], opset_version=a.opset,
                          do_constant_folding=True, dynamo=False)
    logging.info(f"wrote {a.out}")


if __name__ == "__main__":
    main()
