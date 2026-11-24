"""Shared pieces for LLMDet fine-tuning: model loading, preprocessing, decoding.

LLMDet-large (iSEE-Laboratory/llmdet_large) through the HF transformers port
(MMGroundingDinoForObjectDetection). Same checkpoint and the same bare class-name
prompt as object-detection-eval's zero-shot row ("player . ball . referee . rim .
number ."), so the report can show zero-shot -> fine-tuned for one model.

Preprocessing is done in torch on the GPU (resize + ImageNet normalise), so train,
predict and latency share one path. Decoding is the closed-set Grounding-DINO
recipe (mmdet's ``convert_grounding_to_cls_scores``): per-class score = mean
sigmoid over that phrase's tokens, then top-k over (query, class) pairs. The
confidence is the model's own score, no NMS (DETR-style set prediction).
"""

from __future__ import annotations

import torch
import torch.nn.functional as F
from PIL import Image

MODEL_ID = "iSEE-Laboratory/llmdet_large"
CLASSES = ["player", "ball", "referee", "rim", "number"]
PROMPT = " . ".join(CLASSES) + " ."
# BERT ids for [CLS], [SEP], ".", "?" -- the phrase separators HF uses too.
_SPECIAL = {101, 102, 1012, 1029}
MEAN = torch.tensor([0.485, 0.456, 0.406]).view(3, 1, 1)
STD = torch.tensor([0.229, 0.224, 0.225]).view(3, 1, 1)


def label_map(input_ids: torch.Tensor) -> torch.Tensor:
    """(C, T) bool: which text tokens belong to class c (phrase order == class id)."""
    ids = input_ids.tolist()
    maps = torch.zeros(len(CLASSES), len(ids), dtype=torch.bool)
    c, inside = 0, False
    for t, tok in enumerate(ids):
        if tok in _SPECIAL:
            if inside:
                c += 1
            inside = False
            continue
        if c < len(CLASSES):
            maps[c, t] = True
            inside = True
    assert c == len(CLASSES), f"prompt split into {c} phrases, expected {len(CLASSES)}"
    return maps


def tokenize(processor, batch: int, device: str) -> dict[str, torch.Tensor]:
    tok = processor.tokenizer([PROMPT] * batch, padding="longest", return_tensors="pt")
    return {k: v.to(device) for k, v in tok.items()}


def to_pixels(img_u8: torch.Tensor, short: int, long_cap: int) -> torch.Tensor:
    """(3,H,W) uint8 on device -> (3,h,w) normalised float, shortest side = short."""
    _, h, w = img_u8.shape
    s = min(short / min(h, w), long_cap / max(h, w))
    nh, nw = round(h * s), round(w * s)
    x = img_u8.float().div_(255.0)
    if (nh, nw) != (h, w):
        x = F.interpolate(x[None], size=(nh, nw), mode="bilinear", align_corners=False,
                          antialias=True)[0]
    return (x - MEAN.to(x.device)) / STD.to(x.device)


def pil_to_u8(im: Image.Image) -> torch.Tensor:
    import numpy as np

    return torch.from_numpy(np.asarray(im.convert("RGB")).copy()).permute(2, 0, 1)


@torch.no_grad()
def decode(logits: torch.Tensor, boxes: torch.Tensor, lmap: torch.Tensor, w: int, h: int,
           thr: float = 0.01, topk: int = 300) -> list[dict]:
    """One image: logits (Q,T), boxes (Q,4) cxcywh normalised -> dump records."""
    prob = logits[:, : lmap.shape[1]].float().sigmoid()  # (Q, T); logits are padded to 256
    lm = lmap.to(prob.device).float()  # (C, T)
    cls = (prob @ lm.T) / lm.sum(1).clamp(min=1)  # (Q, C) mean over phrase tokens
    q, c = cls.shape
    scores, idx = cls.flatten().topk(min(topk, q * c))
    keep = scores >= thr
    scores, idx = scores[keep], idx[keep]
    qi, ci = idx // c, idx % c
    b = boxes[qi].float()
    cx, cy, bw, bh = b.unbind(-1)
    xyxy = torch.stack([(cx - bw / 2) * w, (cy - bh / 2) * h, (cx + bw / 2) * w,
                        (cy + bh / 2) * h], -1)
    xyxy[:, 0::2] = xyxy[:, 0::2].clamp(0, w)
    xyxy[:, 1::2] = xyxy[:, 1::2].clamp(0, h)
    return [{"bbox_xyxy": [round(v, 2) for v in bb], "class_id": int(k),
             "confidence": round(float(s), 5)}
            for bb, k, s in zip(xyxy.tolist(), ci.tolist(), scores.tolist(), strict=True)]


def load(path_or_id: str = MODEL_ID, device: str = "cuda", use_kernels: bool = True):
    """Load model + processor. ``use_kernels`` swaps HF's pure-PyTorch multi-scale
    deformable attention for the compiled CUDA kernel (kernels-community/deformable-detr),
    which is what makes batch-4 training at 800x1333 fit in memory."""
    from transformers import AutoModelForZeroShotObjectDetection, AutoProcessor

    processor = AutoProcessor.from_pretrained(MODEL_ID)
    model = AutoModelForZeroShotObjectDetection.from_pretrained(path_or_id)
    if use_kernels and device == "cuda":
        from kernels import Mode, kernelize

        model = kernelize(model.to(device), mode=Mode.TRAINING, device="cuda")
        _fp32_deform_attn(model)
    return model.to(device), processor


def _fp32_deform_attn(model) -> None:
    """The CUDA kernel needs one dtype for all inputs; under autocast ``value`` is
    bf16/fp16 while the sampling locations are fp32. Run the op in fp32."""
    for m in model.modules():
        if type(m).__name__ != "MultiScaleDeformableAttention":
            continue
        orig = m.forward

        def fwd(value, value_spatial_shapes, value_spatial_shapes_list, level_start_index,
                sampling_locations, attention_weights, im2col_step, _orig=orig):
            with torch.autocast("cuda", enabled=False):
                return _orig(value.float(), value_spatial_shapes, value_spatial_shapes_list,
                             level_start_index, sampling_locations.float(),
                             attention_weights.float(), im2col_step)

        m.forward = fwd
