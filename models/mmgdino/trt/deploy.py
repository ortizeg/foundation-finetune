"""Deployable MM-Grounding-DINO graph for ONNX/TensorRT: pixels in -> boxes/scores/labels out.

What goes inside the graph (static batch 1, static 1x3x800x1422):
  Swin-B backbone -> input projections -> feature enhancer (deformable self-attn, text
  self-attn, bi-directional image-text fusion) -> two-stage query selection -> 6-layer
  decoder -> contrastive class head + box head -> decode (mean sigmoid over each phrase's
  tokens, top-300 over 900 queries x 5 classes, cxcywh -> normalised xyxy, clamp to [0,1]).

Baked in as constants (the vocabulary is fixed at deployment):
  * BERT-base output for the fixed 5-phrase prompt (the BERT text encoder is NOT in the
    graph; its last_hidden_state is precomputed once and stored as a constant; the
    trainable text_projection is applied to it and constant-folded at export);
  * the phrase-token attention mask / position ids (generate_masks_...);
  * the phrase -> token map used by the decode;
  * pixel_mask = all ones (no padding: the input is exactly the resized image).

Outside the graph: PIL resize (short side 800, 1920x1080 -> 1422x800) + /255 + ImageNet
normalise (pre), and x(W,H) scaling + conf threshold (post), like the published detectors.

Export-only patches (inference semantics unchanged):
  * MultiScaleDeformableAttention uses the HF port's pure-PyTorch grid_sample path (the
    default when the `kernels` hub package is absent), which exports as ONNX GridSample;
    with msda="plugin" it exports instead as one custom node per call,
    trt::MultiscaleDeformableAttnPlugin_TRT (TensorRT's fused kernel, libnvinfer_plugin).
  * get_reference_points / generate_encoder_output_proposals get python-int spatial shapes
    (static input; avoids a torch 2.5 ONNX Slice shape-inference segfault).
  * torch.special.logit(x, eps) -> log(x/(1-x)) on clamp(x, eps, 1-eps) (same math; avoids
    an op without an ONNX symbolic).
The grounding-loss patch in mmgd.py is training-only and is not used here.
"""

from __future__ import annotations

import os
import sys
from pathlib import Path
from types import SimpleNamespace

import torch
from torch import nn

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from mmgd import PHRASES, TEXT, class_token_map, resize_hw  # noqa: E402

# Engine input resize (mmgd.resize_hw). Round 1: short 800, max 1600 -> 1920x1080 at 1422x800.
# E5 (round2.md): MMGD_MAX_SIZE=640 -> long side 640 -> 640x360.
SHORT = int(os.environ.get("MMGD_SHORT", "800"))
MAX_SIZE = int(os.environ.get("MMGD_MAX_SIZE", "1600"))
W, H = resize_hw(1920, 1080, SHORT, MAX_SIZE)


def _logit(x: torch.Tensor, eps: float | None = None) -> torch.Tensor:
    if eps is not None:
        x = x.clamp(eps, 1 - eps)
    return torch.log(x / (1 - x))


def msda_gather(self_, value, value_spatial_shapes, value_spatial_shapes_list, level_start_index,  # noqa: ARG001
                sampling_locations, attention_weights, im2col_step):  # noqa: ARG001
    """Multi-scale deformable attention, bilinear sampling written as row gathers (index_select on a
    [B*heads*S, C] value table, 4 corners x levels) instead of GridSample. Same math as
    grid_sample(mode=bilinear, padding_mode=zeros, align_corners=False); exports as plain ONNX
    Gather, which TensorRT runs as contiguous 32-channel row copies."""
    B, S, nH, C = value.shape
    _, Q, _, _, P, _ = sampling_locations.shape
    v = value.permute(0, 2, 1, 3).reshape(B * nH * S, C)
    loc = sampling_locations.permute(0, 2, 1, 3, 4, 5).float()  # B,nH,Q,L,P,2
    aw = attention_weights.permute(0, 2, 1, 3, 4)  # B,nH,Q,L,P
    base = (torch.arange(B * nH, device=value.device) * S).view(B, nH, 1, 1)
    out = None
    start = 0
    for lvl, (h, w) in enumerate(value_spatial_shapes_list):
        h, w = int(h), int(w)
        x = loc[:, :, :, lvl, :, 0] * w - 0.5  # B,nH,Q,P
        y = loc[:, :, :, lvl, :, 1] * h - 0.5
        x0, y0 = torch.floor(x), torch.floor(y)
        fx, fy = x - x0, y - y0
        a = aw[:, :, :, lvl, :]
        for dx, dy, wt in ((0, 0, (1 - fx) * (1 - fy)), (1, 0, fx * (1 - fy)),
                           (0, 1, (1 - fx) * fy), (1, 1, fx * fy)):
            xi, yi = x0 + dx, y0 + dy
            valid = ((xi >= 0) & (xi <= w - 1) & (yi >= 0) & (yi <= h - 1)).to(wt.dtype)
            idx = (yi.clamp(0, h - 1) * w + xi.clamp(0, w - 1)).long() + start + base
            g = v.index_select(0, idx.flatten()).view(B, nH, Q, P, C)
            term = (g * (wt * valid * a).to(g.dtype).unsqueeze(-1)).sum(3)  # B,nH,Q,C
            out = term if out is None else out + term
        start += h * w
    return out.permute(0, 2, 1, 3).reshape(B, Q, nH * C)


def _msda_eager(value, spatial_shapes, level_start_index, sampling_locations, attention_weights):  # noqa: ARG001
    """Reference multi-scale deformable attention (grid_sample, the HF/Deformable-DETR pure-PyTorch
    path). Returns [B, Q, nH, C], the plugin's output layout."""
    import torch.nn.functional as F  # noqa: N812

    shapes = [(int(h), int(w)) for h, w in spatial_shapes.tolist()]
    B, _, nH, C = value.shape
    _, Q, _, L, P, _ = sampling_locations.shape
    vals = value.split([h * w for h, w in shapes], dim=1)
    grids = 2 * sampling_locations - 1
    outs = []
    for lvl, (h, w) in enumerate(shapes):
        v = vals[lvl].flatten(2).transpose(1, 2).reshape(B * nH, C, h, w)
        g = grids[:, :, :, lvl].transpose(1, 2).flatten(0, 1)  # B*nH, Q, P, 2
        outs.append(F.grid_sample(v, g, mode="bilinear", padding_mode="zeros", align_corners=False))
    aw = attention_weights.transpose(1, 2).reshape(B * nH, 1, Q, L * P)
    o = (torch.stack(outs, dim=-2).flatten(-2) * aw).sum(-1).view(B, nH * C, Q).transpose(1, 2)
    return o.reshape(B, Q, nH, C).contiguous()


# Opaque torch op so the TorchScript ONNX exporter emits ONE node per call (an autograd.Function
# with a symbolic hit "RuntimeError: _Map_base::at" in torch 2.5's tracer).
_LIB = torch.library.Library("ffm_trt", "DEF")
_LIB.define("msda(Tensor value, Tensor spatial_shapes, Tensor level_start_index, "
            "Tensor sampling_locations, Tensor attention_weights) -> Tensor")
_LIB.impl("msda", _msda_eager, "CompositeExplicitAutograd")


def _msda_symbolic(g, value, spatial_shapes, level_start_index, sampling_locations, attention_weights):
    """ffm_trt::msda -> trt::MultiscaleDeformableAttnPlugin_TRT. TensorRT's ONNX parser maps the
    unknown op onto the libnvinfer_plugin creator of that name (fallback plugin importer, version
    "1"). Plugin input layout (TRT OSS plugin/multiscaleDeformableAttnPlugin): value [B,S,nH,C]
    float/half, spatial_shapes [L,2] int32, level_start_index [L] int32, sampling_locations
    [B,Q,nH,L,P,2], attention_weights [B,Q,nH,L,P]; output [B,Q,nH,C]. This is the HF module's own
    argument layout, so no transposes are needed."""
    out = g.op("trt::MultiscaleDeformableAttnPlugin_TRT", value, spatial_shapes, level_start_index,
               sampling_locations, attention_weights)
    # The traced values carry no static sizes here; keep only the dtype. TensorRT takes the output
    # dims from the plugin (getOutputDimensions), and the Reshape after it uses constant ints.
    out.setType(value.type())
    return out


torch.onnx.register_custom_op_symbolic("ffm_trt::msda", _msda_symbolic, 17)


def msda_plugin(self_, value, value_spatial_shapes, value_spatial_shapes_list, level_start_index,  # noqa: ARG001
                sampling_locations, attention_weights, im2col_step):  # noqa: ARG001
    shapes = [(int(h), int(w)) for h, w in value_spatial_shapes_list]
    ss = torch.tensor(shapes, dtype=torch.int32, device=value.device)
    starts = [0]
    for h, w in shapes[:-1]:
        starts.append(starts[-1] + h * w)
    lsi = torch.tensor(starts, dtype=torch.int32, device=value.device)
    out = torch.ops.ffm_trt.msda(value, ss, lsi, sampling_locations, attention_weights)
    B, _, nH, C = value.shape
    return out.reshape(B, sampling_locations.shape[1], nH * C)

class _ConstText(nn.Module):
    """Stands in for the frozen BERT: returns the precomputed last_hidden_state."""

    def __init__(self, hidden: torch.Tensor) -> None:
        super().__init__()
        self.register_buffer("hidden", hidden)

    def forward(self, *args, **kwargs):  # noqa: ARG002
        return SimpleNamespace(last_hidden_state=self.hidden)


class Deploy(nn.Module):
    """pixel_values [1,3,800,1422] (normalised) -> boxes [1,300,4] xyxy in [0,1], scores [1,300], labels [1,300]."""

    def __init__(self, model, tokenizer, topk: int = 300, msda: str = "grid_sample") -> None:
        super().__init__()
        from transformers.models.mm_grounding_dino import modeling_mm_grounding_dino as M

        dev = next(model.parameters()).device
        enc = tokenizer([TEXT], return_tensors="pt")
        ids = enc["input_ids"].to(dev)
        am = enc["attention_mask"].to(dev)
        tt = enc["token_type_ids"].to(dev)
        self.L = ids.shape[1]
        assert self.L <= model.config.max_text_len
        tmask, pos = M.generate_masks_with_special_tokens_and_transfer_map(ids)
        with torch.no_grad():
            hidden = model.model.text_backbone(ids, tmask, tt, pos, return_dict=True).last_hidden_state
        model.model.text_backbone = _ConstText(hidden.float())
        # The model calls this module-level helper on input_ids each forward; return the constants.
        M.generate_masks_with_special_tokens_and_transfer_map = lambda _ids: (self.tmask, self.pos)
        torch.special.logit = _logit  # export-safe, same math
        # Two helpers iterate the spatial_shapes TENSOR, so the trace builds Slice nodes with
        # 0-d tensor bounds, which segfaults torch 2.5's ONNX shape inference
        # (ConstantValueMap::GetValueInto1DInt64Vector in ProcessSliceNode). The input shape is
        # static, so hand them python ints instead (same values, constant in the graph).
        _ints = lambda ss: [(int(h), int(w)) for h, w in ss.tolist()]  # noqa: E731
        _ref = M.MMGroundingDinoEncoder.get_reference_points
        M.MMGroundingDinoEncoder.get_reference_points = staticmethod(
            lambda ss, vr, device: _ref(_ints(ss), vr, device))
        _prop = M.MMGroundingDinoModel.generate_encoder_output_proposals
        M.MMGroundingDinoModel.generate_encoder_output_proposals = (
            lambda self_, eo, pm, ss: _prop(self_, eo, pm, _ints(ss)))
        if msda == "gather":
            M.MultiScaleDeformableAttention.forward = msda_gather
        elif msda == "plugin":
            M.MultiScaleDeformableAttention.forward = msda_plugin
        self.model = model
        self.register_buffer("ids", ids)
        self.register_buffer("tmask", tmask)
        self.register_buffer("pos", pos)
        self.register_buffer("am", am)
        self.register_buffer("tt", tt)
        cmap = class_token_map(ids, model.config.max_text_len)[:, : self.L]  # [C, L], row-normalised
        self.register_buffer("cmap_t", cmap.t().contiguous().float())
        self.C = len(PHRASES)
        self.topk = topk

    def forward(self, pixel_values: torch.Tensor):
        out = self.model(pixel_values=pixel_values, input_ids=self.ids, attention_mask=self.am,
                         token_type_ids=self.tt, return_dict=True)
        logits = out.logits[..., : self.L].float()  # drop the -inf padding to max_text_len
        probs = logits.sigmoid() @ self.cmap_t  # [1, Q, C]
        scores, idx = probs.flatten(1).topk(self.topk, dim=1)  # [1, K]
        labels = idx % self.C
        q = torch.div(idx, self.C, rounding_mode="floor")
        bx = torch.gather(out.pred_boxes.float(), 1, q.unsqueeze(-1).expand(-1, -1, 4))  # cxcywh, [0,1]
        cx, cy, w, h = bx.unbind(-1)
        xyxy = torch.stack([cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2], -1).clamp(0, 1)
        return xyxy, scores, labels


def load(ckpt: str, device: str = "cuda") -> tuple[Deploy, object]:
    from transformers import AutoTokenizer, MMGroundingDinoForObjectDetection

    tok = AutoTokenizer.from_pretrained(ckpt)
    model = MMGroundingDinoForObjectDetection.from_pretrained(ckpt).to(device).eval()
    return Deploy(model, tok).eval(), tok
