"""OWLv2 fine-tuning helpers: model split, DETR/OWL-ViT loss, decode.

The zero-shot row (object-detection-eval, vlm_zeroshot.yaml) uses
google/owlv2-large-patch14-ensemble with these five prompts; class index ==
merged5 eval id. Boxes come out cxcywh normalised to the PADDED square image
(the processor pads bottom/right to a square, then resizes to 960), so pixel
boxes are ``normalised * max(W, H)`` -- exactly what transformers'
``_scale_boxes`` does for the zero-shot adapter.
"""

from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from scipy.optimize import linear_sum_assignment
from torchvision.ops import batched_nms, generalized_box_iou, sigmoid_focal_loss

MODEL_ID = "google/owlv2-large-patch14-ensemble"
PROMPTS = ["basketball player", "basketball", "referee", "basketball hoop", "jersey number"]
HEAD_MODULES = ("layer_norm", "class_head", "box_head", "objectness_head")
W_CLS, W_L1, W_GIOU, W_OBJ = 2.0, 5.0, 2.0, 1.0


def load(model_id: str = MODEL_ID, device: str = "cuda"):
    from transformers import Owlv2ForObjectDetection, Owlv2Processor

    proc = Owlv2Processor.from_pretrained(MODEL_ID)
    model = Owlv2ForObjectDetection.from_pretrained(model_id, torch_dtype=torch.float32).to(device)
    return proc, model


@torch.no_grad()
def text_queries(proc, model) -> torch.Tensor:
    """(5, D) projected text embeddings of the fixed prompts (computed once)."""
    dev = next(model.parameters()).device
    t = proc(text=[PROMPTS], return_tensors="pt").to(dev)
    return model.owlv2.get_text_features(input_ids=t.input_ids, attention_mask=t.attention_mask)


def backbone_tokens(model, pixel_values: torch.Tensor) -> torch.Tensor:
    """ViT tokens merged with the class token, BEFORE the detector's final layer_norm."""
    vm = model.owlv2.vision_model
    x = vm(pixel_values=pixel_values, return_dict=True)[0]
    x = vm.post_layernorm(x)
    return x[:, 1:, :] * x[:, :1, :]


def vision_prefix(model, pixel_values: torch.Tensor, n_frozen: int) -> torch.Tensor:
    """Round 2 ``mid``: hidden states after embeddings, pre-LN and the first ``n_frozen``
    encoder layers (the frozen part, so it can be cached). Same ops as the HF forward."""
    vm = model.owlv2.vision_model
    x = vm.embeddings(pixel_values)
    x = (vm.pre_layernorm if hasattr(vm, "pre_layernorm") else vm.pre_layrnorm)(x)
    for layer in vm.encoder.layers[:n_frozen]:
        x = layer(x, None, None)[0]
    return x


def vision_suffix(model, hidden: torch.Tensor, n_frozen: int, checkpoint: bool = False) -> torch.Tensor:
    """Round 2 ``mid``: the remaining encoder layers + post-LN + class-token merge; the
    output equals ``backbone_tokens`` when fed ``vision_prefix``."""
    from torch.utils.checkpoint import checkpoint as ckpt

    vm = model.owlv2.vision_model
    x = hidden
    for layer in vm.encoder.layers[n_frozen:]:
        if checkpoint:
            x = ckpt(lambda h, lay=layer: lay(h, None, None)[0], x, use_reentrant=False)
        else:
            x = layer(x, None, None)[0]
    x = vm.post_layernorm(x)
    return x[:, 1:, :] * x[:, :1, :]


def heads(model, tokens: torch.Tensor, qemb: torch.Tensor):
    """Run final layer_norm + class/box/objectness heads in fp32."""
    feats = model.layer_norm(tokens.float())
    b, n, d = feats.shape
    hw = int(math.isqrt(n))
    q = qemb.float().unsqueeze(0).expand(b, -1, -1)
    logits, _ = model.class_predictor(feats, q, None)
    boxes = model.box_predictor(feats, feats.reshape(b, hw, hw, d))
    obj = model.objectness_predictor(feats)
    return logits.float(), boxes.float(), obj.float()


def cxcywh_to_xyxy(b: torch.Tensor) -> torch.Tensor:
    cx, cy, w, h = b.unbind(-1)
    return torch.stack([cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2], -1)


@torch.no_grad()
def hungarian(logits, boxes, labels, tboxes):
    p = logits.sigmoid()
    a, g = 0.25, 2.0
    neg = (1 - a) * p**g * (-(1 - p + 1e-8).log())
    pos = a * (1 - p) ** g * (-(p + 1e-8).log())
    cc = pos[:, labels] - neg[:, labels]
    cb = torch.cdist(boxes, tboxes, p=1)
    cg = -generalized_box_iou(cxcywh_to_xyxy(boxes), cxcywh_to_xyxy(tboxes))
    c = (W_CLS * cc + W_L1 * cb + W_GIOU * cg).cpu().numpy()
    r, k = linear_sum_assignment(c)
    dev = logits.device
    return torch.as_tensor(r, device=dev), torch.as_tensor(k, device=dev)


def criterion(logits, boxes, obj, targets):
    """OWL-ViT / DETR set loss. targets: list of (labels LongTensor, boxes cxcywh norm)."""
    tcls = torch.zeros_like(logits)
    tobj = torch.zeros_like(obj)
    l1 = logits.new_zeros(())
    gl = logits.new_zeros(())
    nb = max(sum(len(t[0]) for t in targets), 1)
    for i, (lab, tb) in enumerate(targets):
        if len(lab) == 0:
            continue
        r, k = hungarian(logits[i], boxes[i], lab, tb)
        tcls[i, r, lab[k]] = 1.0
        tobj[i, r] = 1.0
        pb = boxes[i, r]
        l1 = l1 + F.l1_loss(pb, tb[k], reduction="sum")
        gl = gl + (1 - torch.diag(generalized_box_iou(cxcywh_to_xyxy(pb), cxcywh_to_xyxy(tb[k])))).sum()
    lcls = sigmoid_focal_loss(logits, tcls, alpha=0.25, gamma=2.0, reduction="sum") / nb
    lobj = sigmoid_focal_loss(obj, tobj, alpha=0.25, gamma=2.0, reduction="sum") / nb
    parts = {"cls": lcls, "l1": l1 / nb, "giou": gl / nb, "obj": lobj}
    total = W_CLS * parts["cls"] + W_L1 * parts["l1"] + W_GIOU * parts["giou"] + W_OBJ * parts["obj"]
    return total, {k: float(v) for k, v in parts.items()}


def decode(logits, boxes, width: int, height: int, thr: float = 0.01, topk: int = 300,
           nms_iou: float | None = None) -> list[dict]:
    """Per (token, class) scoring, top-k, optional class-wise NMS; original pixels."""
    p = logits.sigmoid()  # (N, C)
    c = p.shape[1]
    pre = topk if nms_iou is None else min(p.numel(), topk * 4)
    s, idx = p.flatten().topk(pre)
    tok, cls = idx // c, idx % c
    keep = s >= thr
    s, tok, cls = s[keep], tok[keep], cls[keep]
    xyxy = cxcywh_to_xyxy(boxes[tok]) * float(max(width, height))
    xyxy[:, 0::2] = xyxy[:, 0::2].clamp(0, width)
    xyxy[:, 1::2] = xyxy[:, 1::2].clamp(0, height)
    if nms_iou is not None and len(s):
        k = batched_nms(xyxy, s, cls, nms_iou)[:topk]
        xyxy, s, cls = xyxy[k], s[k], cls[k]
    return [{"bbox_xyxy": [round(float(v), 2) for v in b], "class_id": int(k_), "confidence": float(sc)}
            for b, k_, sc in zip(xyxy.tolist(), cls.tolist(), s.tolist())]


def load_split(coco_path: Path):
    """Return [(file_name, W, H, labels ndarray, boxes cxcywh normalised by max side)]."""
    d = json.loads(Path(coco_path).read_text())
    anns: dict[int, list] = {}
    for a in d["annotations"]:
        anns.setdefault(a["image_id"], []).append(a)
    out = []
    for im in sorted(d["images"], key=lambda x: x["file_name"]):
        w, h = im["width"], im["height"]
        s = float(max(w, h))
        lab, bx = [], []
        for a in anns.get(im["id"], []):
            x, y, bw, bh = a["bbox"]
            if bw < 1 or bh < 1:
                continue
            lab.append(a["category_id"])
            bx.append([(x + bw / 2) / s, (y + bh / 2) / s, bw / s, bh / s])
        out.append((im["file_name"], w, h, np.array(lab, dtype=np.int64),
                    np.array(bx, dtype=np.float32).reshape(-1, 4)))
    return out


def flip_targets(boxes: np.ndarray, width: int, height: int) -> np.ndarray:
    b = boxes.copy()
    b[:, 0] = width / float(max(width, height)) - b[:, 0]
    return b


def coco_map(dump: dict, coco_path: Path) -> float:
    """Monitoring-only mAP@50:95 via pycocotools (reporting uses common/score.sh)."""
    import contextlib
    import io

    from pycocotools.coco import COCO
    from pycocotools.cocoeval import COCOeval

    with contextlib.redirect_stdout(io.StringIO()):
        gt = COCO(str(coco_path))
        fid = {im["file_name"]: im["id"] for im in gt.dataset["images"]}
        res = [{"image_id": fid[f], "category_id": d["class_id"],
                "bbox": [d["bbox_xyxy"][0], d["bbox_xyxy"][1], d["bbox_xyxy"][2] - d["bbox_xyxy"][0],
                         d["bbox_xyxy"][3] - d["bbox_xyxy"][1]], "score": d["confidence"]}
               for f, ds in dump.items() for d in ds]
        if not res:
            return 0.0
        dt = gt.loadRes(res)
        e = COCOeval(gt, dt, "bbox")
        e.params.maxDets = [1, 10, 300]
        e.evaluate()
        e.accumulate()
    prec = e.eval["precision"][:, :, :, 0, -1]  # all areas, maxDets=300
    prec = prec[prec > -1]
    return float(prec.mean()) if prec.size else 0.0
