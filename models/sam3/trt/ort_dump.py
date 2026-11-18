"""ONNX Runtime (CPU, fp32) valid dump of the exported graph, in the standard dump format.

    python models/sam3/trt/ort_dump.py model.onnx /workspace/data/merged5/valid out.json

The fp32 reference for the TensorRT engine: same graph, same pre-processing, no fp16.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import onnxruntime as ort
import torch
from PIL import Image
from torchvision.transforms import v2

onnx_path, split, out = sys.argv[1], Path(sys.argv[2]), Path(sys.argv[3])
tf = v2.Compose([v2.ToDtype(torch.uint8, scale=True), v2.Resize(size=(1008, 1008)),
                 v2.ToDtype(torch.float32, scale=True), v2.Normalize(mean=[0.5] * 3, std=[0.5] * 3)])
sess = ort.InferenceSession(onnx_path, providers=["CPUExecutionProvider"])
coco = json.loads((split / "_annotations.coco.json").read_text())
dump = {}
for im in sorted(coco["images"], key=lambda d: d["file_name"]):
    pil = Image.open(split / im["file_name"]).convert("RGB")
    w, h = pil.size
    s, lab, b = sess.run(["scores", "labels", "boxes"], {"images": tf(v2.functional.to_image(pil)).unsqueeze(0).numpy()})
    keep = s >= 0.01
    b = b[keep] * np.array([w, h, w, h])
    dump[im["file_name"]] = [{"bbox_xyxy": [round(float(v), 2) for v in bb], "class_id": int(c),
                              "confidence": round(float(sc), 5)} for bb, c, sc in zip(b, lab[keep], s[keep])]
out.write_text(json.dumps(dump))
print(f"{len(dump)} images, {sum(map(len, dump.values()))} boxes")  # noqa: T201
