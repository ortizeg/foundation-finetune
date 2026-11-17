"""Supplementary: split T4 latency into HF-processor (CPU numpy) time and GPU forward+decode.

  python latency_breakdown.py --model /workspace/peft/hf --test /workspace/data/merged5/test --out breakdown.json
"""

import argparse
import json
import statistics
import sys
import time
from pathlib import Path

import torch
from PIL import Image

sys.path.insert(0, str(Path(__file__).parent))
import owl  # noqa: E402
from predict import Predictor  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--model", required=True)
ap.add_argument("--test", type=Path, required=True)
ap.add_argument("--out", type=Path, required=True)
a = ap.parse_args()
p = Predictor(a.model, dtype=torch.float16)
paths = sorted(x for x in a.test.iterdir() if x.suffix.lower() in {".jpg", ".png"})
ims = [Image.open(x).convert("RGB") for x in paths]
pre, fwd = [], []
with torch.no_grad():
    for k, im in enumerate(ims[:10] + ims):
        t0 = time.perf_counter()
        pv = p.proc(images=im, return_tensors="pt")["pixel_values"].cuda().half()
        torch.cuda.synchronize()
        t1 = time.perf_counter()
        tok = owl.backbone_tokens(p.model, pv)
        lg, bx, _ = owl.heads(p.model, tok, p.qemb)
        owl.decode(lg[0], bx[0], im.size[0], im.size[1], thr=0.25, nms_iou=p.nms_iou)
        torch.cuda.synchronize()
        t2 = time.perf_counter()
        if k >= 10:
            pre.append((t1 - t0) * 1000)
            fwd.append((t2 - t1) * 1000)
res = {"images": len(pre), "processor_median_ms": statistics.median(pre),
       "forward_decode_median_ms": statistics.median(fwd),
       "note": "processor = transformers 4.51.3 Owlv2ImageProcessor (numpy/scipy, CPU, single process); "
               "forward = fp16 ViT-L/14 @1008 + fp32 heads + top-300 decode"}
a.out.write_text(json.dumps(res, indent=2))
print(json.dumps(res, indent=2))
