"""ONNX Runtime CUDA EP (fp32) vs the PyTorch valid dump, on a few valid images.

    python models/sam3/trt/ort_check.py model.onnx valid_dir pytorch_valid.json [n]

Separates export bugs from TensorRT bugs: if ORT-CUDA matches PyTorch, the ONNX is right.
Prints per image: top-10 scores (ORT vs PyTorch dump), #boxes >= 0.25 each, and the max
|d box| (px) between score-matched boxes >= 0.25.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import torch  # noqa: F401  (loads the CUDA/cuDNN libs ORT-GPU needs)
from PIL import Image
from torchvision.transforms import v2

import onnxruntime as ort

onnx_path, vdir, dump_path = sys.argv[1], Path(sys.argv[2]), sys.argv[3]
n = int(sys.argv[4]) if len(sys.argv) > 4 else 3
dump = json.loads(Path(dump_path).read_text())
tf = v2.Compose([v2.ToDtype(torch.uint8, scale=True), v2.Resize(size=(1008, 1008)),
                 v2.ToDtype(torch.float32, scale=True), v2.Normalize(mean=[0.5] * 3, std=[0.5] * 3)])
sess = ort.InferenceSession(onnx_path, providers=["CUDAExecutionProvider"])
print("providers", sess.get_providers())  # noqa: T201
for name in sorted(dump)[:n]:
    im = Image.open(vdir / name).convert("RGB")
    w, h = im.size
    x = tf(v2.functional.to_image(im)).unsqueeze(0).numpy()
    s, lab, b = sess.run(["scores", "labels", "boxes"], {"images": x})
    b = b * np.array([w, h, w, h])
    ref = sorted(dump[name], key=lambda d: -d["confidence"])
    rs = np.array([d["confidence"] for d in ref])
    keep = s >= 0.25
    rk = [d for d in ref if d["confidence"] >= 0.25]
    dmax = 0.0
    for d in rk:  # match each reference box to the ORT box with the same label and nearest score
        cand = [i for i in np.where(keep)[0] if lab[i] == d["class_id"]]
        if cand:
            i = min(cand, key=lambda i: abs(s[i] - d["confidence"]))
            dmax = max(dmax, float(np.abs(b[i] - np.array(d["bbox_xyxy"])).max()))
    print(f"{name[:40]}: ORT top10 {np.round(s[:10], 4).tolist()} | PT top10 {np.round(rs[:10], 4).tolist()} | "  # noqa: T201
          f">=0.25 ORT {int(keep.sum())} PT {len(rk)} | max|dbox| {dmax:.2f}px")
