"""Write a merged5 prediction dump for one split from a YOLOX-M best_ckpt.pth.

    python predict.py --ckpt best_ckpt.pth --split valid --size 640 --out valid.json \
        [--data /workspace/data/raw] [--exp yolox_m_basketball_merged5_adamw.py]

Reproduces object-detection-eval's YOLOXDetector (inference/detectors/yolox.py +
YOLOXPostProcessor), which scored the published YOLOX-M and the taxonomy-ablation seeds:
top-left letterbox to size x size (int() resize, cv2 bilinear, pad 114), BGR, raw 0-255,
decode in the head; score = obj * max class prob, keep score > 0.01, greedy per-class NMS
IoU 0.45 (strictly greater suppresses), no max-det cap; boxes divided by the letterbox ratio
and clipped to the image. Class index == merged5 eval id (0 player, 1 ball, 2 referee,
3 rim, 4 number). The checkpoint's "model" weights are the EMA weights YOLOX selected.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import cv2
import numpy as np
import torch

HERE = Path(__file__).resolve().parent


def letterbox(img: np.ndarray, size: int) -> tuple[np.ndarray, float]:
    h, w = img.shape[:2]
    r = min(size / h, size / w)
    nw, nh = int(w * r), int(h * r)
    out = np.full((size, size, 3), 114, dtype=np.uint8)
    out[:nh, :nw] = cv2.resize(img, (nw, nh))
    return out.transpose(2, 0, 1).astype(np.float32)[None], r


def nms_per_class(boxes: np.ndarray, scores: np.ndarray, cls: np.ndarray, thr: float) -> list[int]:
    """Greedy per-class NMS, identical to YOLOXPostProcessor._nms (IoU > thr suppresses)."""
    order = scores.argsort()[::-1]
    keep: list[int] = []
    x1, y1, x2, y2 = boxes.T
    area = (x2 - x1) * (y2 - y1)
    while len(order):
        i = int(order[0])
        keep.append(i)
        rest = order[1:]
        if not len(rest):
            break
        iw = np.maximum(0.0, np.minimum(x2[i], x2[rest]) - np.maximum(x1[i], x1[rest]))
        ih = np.maximum(0.0, np.minimum(y2[i], y2[rest]) - np.maximum(y1[i], y1[rest]))
        inter = iw * ih
        iou = inter / np.maximum(area[i] + area[rest] - inter, 1e-6)
        order = rest[~((cls[rest] == cls[i]) & (iou > thr))]
    return keep


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--ckpt", required=True)
    p.add_argument("--split", choices=["valid", "test"], required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--size", type=int, default=640)
    p.add_argument("--data", default="/workspace/data/raw")
    p.add_argument("--exp", default=str(HERE / "yolox_m_basketball_merged5_adamw.py"))
    p.add_argument("--conf", type=float, default=0.01)
    p.add_argument("--nms", type=float, default=0.45)
    p.add_argument("--opts", nargs="*", default=[], help="exp options of the arm, e.g. dual_head 1 infer_o2o 1 "
                   "(head options must match the checkpoint; score the NMS-free o2o branch with --nms 1.0)")
    p.add_argument("--raw", help="also save every pre-NMS candidate (score > 1e-3) as <raw>.npz: per image an array of "
                   "x1 y1 x2 y2 obj p_0..p_C-1 in original pixels (the ranking metrics in ablation_table.py)")
    a = p.parse_args()

    from yolox.exp import get_exp

    exp = get_exp(a.exp, None)
    exp.merge(a.opts)
    model = exp.get_model()
    if hasattr(exp, "configure_head"):
        exp.configure_head(model.head)
    sd = torch.load(a.ckpt, map_location="cpu", weights_only=False)
    print("ckpt start_epoch", sd.get("start_epoch"), "best_ap", sd.get("best_ap"), flush=True)  # noqa: T201
    model.load_state_dict(sd["model"])
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    model.to(dev).eval()
    model.head.decode_in_inference = True

    coco = json.loads((Path(a.data) / a.split / "_annotations.coco.json").read_text())
    dump, raw = {}, {}
    with torch.no_grad():
        for im in coco["images"]:
            img = cv2.imread(str(Path(a.data) / a.split / im["file_name"]))
            H, W = img.shape[:2]
            x, r = letterbox(img, a.size)
            pred = model(torch.from_numpy(x).to(dev))[0].float().cpu().numpy()
            obj, clsp = pred[:, 4], pred[:, 5:]
            cid = clsp.argmax(1)
            sc = obj * clsp[np.arange(len(clsp)), cid]
            if a.raw:
                keep_r = sc > 1e-3
                pr = pred[keep_r]
                bx = np.stack([pr[:, 0] - pr[:, 2] / 2, pr[:, 1] - pr[:, 3] / 2,
                               pr[:, 0] + pr[:, 2] / 2, pr[:, 1] + pr[:, 3] / 2], 1) / r
                raw[im["file_name"]] = np.concatenate([bx, pr[:, 4:]], 1).astype(np.float32)
            m = sc > a.conf
            pred, sc, cid = pred[m], sc[m], cid[m]
            cx, cy, bw, bh = pred[:, 0], pred[:, 1], pred[:, 2], pred[:, 3]
            b = np.stack([cx - bw / 2, cy - bh / 2, cx + bw / 2, cy + bh / 2], 1) / r
            keep = nms_per_class(b, sc, cid, a.nms) if len(sc) else []
            dets = []
            for i in keep:
                x1, y1 = np.clip(b[i, 0], 0, W), np.clip(b[i, 1], 0, H)
                ww = np.clip(b[i, 2] - b[i, 0], 0, W)
                hh = np.clip(b[i, 3] - b[i, 1], 0, H)
                dets.append({"bbox_xyxy": [float(x1), float(y1), float(x1 + ww), float(y1 + hh)],
                             "class_id": int(cid[i]), "confidence": float(sc[i])})
            dump[im["file_name"]] = dets
    Path(a.out).write_text(json.dumps(dump))
    if a.raw:
        names = sorted(raw)
        np.savez_compressed(a.raw, names=np.array(names), **{f"i{i}": raw[n] for i, n in enumerate(names)})
    print("wrote", a.out, len(dump), "images", sum(map(len, dump.values())), "boxes", flush=True)  # noqa: T201


if __name__ == "__main__":
    main()
