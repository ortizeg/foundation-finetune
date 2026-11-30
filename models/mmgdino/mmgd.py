"""Shared pieces for MM-Grounding-DINO fine-tuning (HF transformers port).

Data loading/augmentation, the fixed text prompt, the class-score decode used by
validation, prediction and latency, and a fix for the HF grounding loss when the
batch holds more than two images.
"""

from __future__ import annotations

import json
import math
import random
from pathlib import Path

import torch
from PIL import Image

MODEL_ID = "openmmlab-community/mm_grounding_dino_base_all"
MODEL_REVISION = "b32293f50a56f7218d9f73ff940ffb9eba84d63c"  # the weights every run here started from
# Same phrasing as object-detection-eval's zero-shot Grounding-DINO row, in merged5 id order.
PHRASES = ["basketball player", "basketball", "referee", "basketball hoop", "jersey number"]
TEXT = ". ".join(PHRASES) + "."
MEAN = torch.tensor([0.485, 0.456, 0.406]).view(3, 1, 1)
STD = torch.tensor([0.229, 0.224, 0.225]).view(3, 1, 1)


def resize_hw(w: int, h: int, short: int, max_size: int) -> tuple[int, int]:
    """Shortest side -> ``short``, capped so the long side <= ``max_size``."""
    scale = short / min(w, h)
    if max(w, h) * scale > max_size:
        scale = max_size / max(w, h)
    return round(w * scale), round(h * scale)


def to_tensor(img: Image.Image, short: int, max_size: int) -> torch.Tensor:
    """PIL RGB -> normalised float tensor at the target scale."""
    nw, nh = resize_hw(img.width, img.height, short, max_size)
    img = img.resize((nw, nh), Image.BILINEAR)
    t = torch.frombuffer(bytearray(img.tobytes()), dtype=torch.uint8).view(nh, nw, 3)
    t = t.permute(2, 0, 1).float().div_(255.0)
    return (t - MEAN) / STD


class CocoDet(torch.utils.data.Dataset):
    """merged5 COCO split. Targets are normalised cxcywh, class ids 0..4."""

    def __init__(self, split_dir: Path, train: bool, scales: list[int], max_size: int) -> None:
        coco = json.loads((split_dir / "_annotations.coco.json").read_text())
        self.dir = split_dir
        self.images = coco["images"]
        self.anns: dict[int, list] = {}
        for a in coco["annotations"]:
            self.anns.setdefault(a["image_id"], []).append(a)
        self.train, self.scales, self.max_size = train, scales, max_size

    def __len__(self) -> int:
        return len(self.images)

    def __getitem__(self, i: int):
        im = self.images[i]
        img = Image.open(self.dir / im["file_name"]).convert("RGB")
        w, h = img.size
        boxes, cls = [], []
        for a in self.anns.get(im["id"], []):
            x, y, bw, bh = a["bbox"]
            x1, y1, x2, y2 = max(0, x), max(0, y), min(w, x + bw), min(h, y + bh)
            if x2 - x1 < 1 or y2 - y1 < 1:
                continue
            boxes.append([x1, y1, x2, y2])
            cls.append(a["category_id"])
        boxes_t = torch.tensor(boxes, dtype=torch.float32).view(-1, 4)
        short = self.scales[0]
        if self.train:
            short = random.choice(self.scales)
            if random.random() < 0.5:
                img = img.transpose(Image.FLIP_LEFT_RIGHT)
                boxes_t = torch.stack([w - boxes_t[:, 2], boxes_t[:, 1], w - boxes_t[:, 0], boxes_t[:, 3]], 1)
        px = to_tensor(img, short, self.max_size)
        cxcywh = torch.stack(
            [(boxes_t[:, 0] + boxes_t[:, 2]) / 2 / w, (boxes_t[:, 1] + boxes_t[:, 3]) / 2 / h,
             (boxes_t[:, 2] - boxes_t[:, 0]) / w, (boxes_t[:, 3] - boxes_t[:, 1]) / h], 1)
        target = {"class_labels": torch.tensor(cls, dtype=torch.long), "boxes": cxcywh}
        return px, target, im["file_name"], (w, h)


def collate(batch):
    """Pad to a common size; pixel_mask is 1 on real pixels."""
    hs = [b[0].shape[1] for b in batch]
    ws = [b[0].shape[2] for b in batch]
    H, W = math.ceil(max(hs) / 32) * 32, math.ceil(max(ws) / 32) * 32
    px = torch.zeros(len(batch), 3, H, W)
    mask = torch.zeros(len(batch), H, W, dtype=torch.long)
    for i, b in enumerate(batch):
        px[i, :, : hs[i], : ws[i]] = b[0]
        mask[i, : hs[i], : ws[i]] = 1
    return px, mask, [b[1] for b in batch], [b[2] for b in batch], [b[3] for b in batch]


def text_inputs(tokenizer, batch_size: int, device) -> dict[str, torch.Tensor]:
    enc = tokenizer([TEXT] * batch_size, return_tensors="pt", padding="longest")
    return {k: v.to(device) for k, v in enc.items()}


def class_token_map(input_ids: torch.Tensor, seq_len: int) -> torch.Tensor:
    """[C, seq_len] 0/1 map of which tokens belong to which phrase (row-normalised)."""
    from transformers.models.mm_grounding_dino.modeling_mm_grounding_dino import build_label_maps

    lm = build_label_maps(torch.zeros(1, 1, seq_len, device=input_ids.device), input_ids[:1])[0].float()
    assert lm.shape[0] == len(PHRASES), lm.shape
    return lm / lm.sum(1, keepdim=True)


@torch.no_grad()
def decode(logits: torch.Tensor, boxes: torch.Tensor, cmap: torch.Tensor, sizes, thr: float,
           topk: int = 300) -> list[list[dict]]:
    """mmdet-style: class score = mean sigmoid over the phrase's tokens; top-k over query x class."""
    probs = logits.float().sigmoid() @ cmap.t()  # [B, Q, C]
    out = []
    for b in range(probs.shape[0]):
        p = probs[b].flatten()
        k = min(topk, p.numel())
        sc, idx = p.topk(k)
        keep = sc >= thr
        sc, idx = sc[keep], idx[keep]
        q, c = idx // probs.shape[2], idx % probs.shape[2]
        bx = boxes[b, q].float()
        w, h = sizes[b]
        xyxy = torch.stack([(bx[:, 0] - bx[:, 2] / 2) * w, (bx[:, 1] - bx[:, 3] / 2) * h,
                            (bx[:, 0] + bx[:, 2] / 2) * w, (bx[:, 1] + bx[:, 3] / 2) * h], 1)
        xyxy[:, 0::2] = xyxy[:, 0::2].clamp(0, w)
        xyxy[:, 1::2] = xyxy[:, 1::2].clamp(0, h)
        out.append([{"bbox_xyxy": [round(v, 2) for v in xyxy[i].tolist()], "class_id": int(c[i]),
                     "confidence": round(float(sc[i]), 5)} for i in range(len(sc))])
    return out


def patch_hf_loss() -> None:
    """HF's GroundingDinoImageLoss offsets each image's class ids by len(label_maps[i])
    instead of the cumulative count, which is wrong for batch > 2. Replace it."""
    from transformers.loss import loss_grounding_dino as L

    def _onehot(self, outputs, targets, indices):
        logits = outputs["logits"]
        offs, acc = [], 0
        for lm in outputs["label_maps"]:
            offs.append(acc)
            acc += len(lm)
        class_labels = torch.cat([t["class_labels"][J] + offs[i] for i, (t, (_, J)) in enumerate(zip(targets, indices))])
        label_maps = torch.cat(outputs["label_maps"], dim=0)
        idx = self._get_source_permutation_idx(indices)
        onehot = torch.zeros_like(logits, device=logits.device, dtype=torch.long)
        onehot[idx] = label_maps[class_labels].to(torch.long)
        return onehot

    L.GroundingDinoImageLoss._get_target_classes_one_hot = _onehot


@torch.no_grad()
def predict_split(model, tokenizer, split_dir: Path, short: int, max_size: int, thr: float,
                  device, bs: int = 4) -> dict[str, list[dict]]:
    """Dump ``{file_name: [boxes]}`` for every image in the split."""
    model.eval()
    ds = CocoDet(split_dir, train=False, scales=[short], max_size=max_size)
    dl = torch.utils.data.DataLoader(ds, batch_size=bs, shuffle=False, num_workers=4, collate_fn=collate)
    dump: dict[str, list[dict]] = {}
    cmap = None
    for px, mask, _, names, sizes in dl:
        txt = text_inputs(tokenizer, px.shape[0], device)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            out = model(pixel_values=px.to(device), pixel_mask=mask.to(device), **txt)
        if cmap is None:
            cmap = class_token_map(txt["input_ids"], out.logits.shape[-1])
        for n, dets in zip(names, decode(out.logits, out.pred_boxes, cmap, sizes, thr)):
            dump[n] = dets
    return dump


def coco_map(dump: dict[str, list[dict]], split_dir: Path) -> dict[str, float]:
    """Monitoring-only mAP via pycocotools (reporting uses object-detection-eval's scorer)."""
    import contextlib
    import io

    from pycocotools.coco import COCO
    from pycocotools.cocoeval import COCOeval

    with contextlib.redirect_stdout(io.StringIO()):
        gt = COCO(str(split_dir / "_annotations.coco.json"))
        fid = {im["file_name"]: im["id"] for im in gt.dataset["images"]}
        res = [{"image_id": fid[f], "category_id": d["class_id"],
                "bbox": [d["bbox_xyxy"][0], d["bbox_xyxy"][1], d["bbox_xyxy"][2] - d["bbox_xyxy"][0],
                         d["bbox_xyxy"][3] - d["bbox_xyxy"][1]], "score": d["confidence"]}
               for f, ds in dump.items() for d in ds]
        if not res:
            return {"map": 0.0, "map50": 0.0}
        dt = gt.loadRes(res)
        ev = COCOeval(gt, dt, "bbox")
        ev.params.maxDets = [1, 10, 300]
        ev.evaluate()
        ev.accumulate()
    prec = ev.eval["precision"][:, :, :, 0, -1]  # [iou, recall, class] at area=all, maxDets=300

    def _m(x):
        return float(x[x > -1].mean()) if (x > -1).any() else 0.0

    return {"map": _m(prec), "map50": _m(prec[0])}

