"""P1: dump YOLOX-M raw (pre-NMS) candidates from the arm's published ONNX, so every
post-processing variant (NMS IoU, Soft-NMS, conf floor, max-det, flip TTA, seed WBF) can be
swept offline with no GPU.

    python models/yolox/gap/raw_dump.py --onnx <arm>.onnx --size 640 --split valid --out raw.npz [--flip]

Preprocessing is predict.py's (and object-detection-eval's YOLOXDetector): top-left letterbox,
int() resize, cv2 bilinear, pad 114, BGR, raw 0-255. The ONNX decodes in graph (no NMS), so the
output is [1, A, 4 + 1 + 5] = cx, cy, w, h, obj, class probs. Kept: candidates with
obj * max class > 1e-3. Boxes go back to original pixels (divide by ratio); clipping is left to
the post-processor. --flip runs the horizontally flipped image too and un-flips its boxes.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import cv2
import numpy as np
import onnxruntime as ort

DATA = Path("/Users/ortizeg/1Projects/⛹️‍♂️ Next Play/data/basketball-player-detection-3")


def letterbox(img: np.ndarray, size: int) -> tuple[np.ndarray, float]:
    h, w = img.shape[:2]
    r = min(size / h, size / w)
    nw, nh = int(w * r), int(h * r)
    out = np.full((size, size, 3), 114, dtype=np.uint8)
    out[:nh, :nw] = cv2.resize(img, (nw, nh))
    return out.transpose(2, 0, 1).astype(np.float32)[None], r


def run(sess: ort.InferenceSession, img: np.ndarray, size: int, floor: float) -> np.ndarray:
    x, r = letterbox(img, size)
    out = sess.run(None, {sess.get_inputs()[0].name: x})[0][0]
    sc = out[:, 4] * out[:, 5:].max(1)
    out = out[sc > floor]
    cx, cy, w, h = out[:, 0], out[:, 1], out[:, 2], out[:, 3]
    b = np.stack([cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2], 1) / r
    return np.concatenate([b, out[:, 4:]], 1).astype(np.float32)  # x1 y1 x2 y2 obj p0..p4


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--onnx", required=True)
    p.add_argument("--size", type=int, required=True)
    p.add_argument("--split", required=True, choices=["valid", "test"])
    p.add_argument("--out", required=True)
    p.add_argument("--flip", action="store_true")
    p.add_argument("--floor", type=float, default=1e-3)
    a = p.parse_args()
    so = ort.SessionOptions()
    so.intra_op_num_threads = 4
    sess = ort.InferenceSession(a.onnx, so, providers=["CPUExecutionProvider"])
    coco = json.loads((DATA / a.split / "_annotations.coco.json").read_text())
    arrays: dict[str, np.ndarray] = {}
    names = []
    for i, im in enumerate(coco["images"]):
        img = cv2.imread(str(DATA / a.split / im["file_name"]))
        H, W = img.shape[:2]
        arrays[f"r{i}"] = run(sess, img, a.size, a.floor)
        if a.flip:
            f = run(sess, img[:, ::-1].copy(), a.size, a.floor)
            x1 = W - f[:, 2]
            x2 = W - f[:, 0]
            f[:, 0], f[:, 2] = x1, x2
            arrays[f"f{i}"] = f
        names.append([im["file_name"], W, H])
    np.savez_compressed(a.out, names=json.dumps(names), **arrays)
    print("wrote", a.out, len(names), "images")  # noqa: T201


if __name__ == "__main__":
    main()
