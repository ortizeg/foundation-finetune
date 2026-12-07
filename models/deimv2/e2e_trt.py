"""End-to-end DEIMv2 latency over a TensorRT fp16 engine (common/latency.py protocol).

Same preprocessing as predict.py (resize to 640, ImageNet normalise); the engine
holds the deploy model + postprocessor; conf filter and clipping on the host.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import torch
import torchvision.transforms as T
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from common.latency import time_predictor  # noqa: E402
from common.trt_gen import Engine, build  # noqa: E402


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--onnx", type=Path, required=True)
    p.add_argument("--name", required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--data", type=Path, default=Path("/workspace/data/merged5"))
    a = p.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    plan = a.out / f"{a.name}.plan"
    if not plan.exists():
        build(a.onnx, plan, static_profiles=[{"images": (1, 3, 640, 640),
                                              "orig_target_sizes": (1, 2)}])
    engine = Engine(plan)
    tf = T.Compose([T.Resize((640, 640)), T.ToTensor(),
                    T.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])])

    def predict(im: Image.Image, conf: float) -> list[dict]:
        w, h = im.size
        out = engine(images=tf(im).unsqueeze(0).cuda(),
                     orig_target_sizes=torch.tensor([[w, h]], device="cuda"))
        labels, boxes, scores = (out[k][0].cpu().tolist() for k in ("labels", "boxes", "scores"))
        dets = []
        for lab, b, s in zip(labels, boxes, scores, strict=True):
            if s >= conf:
                dets.append({"bbox_xyxy": [max(0.0, b[0]), max(0.0, b[1]), min(float(w), b[2]),
                                           min(float(h), b[3])],
                             "class_id": int(lab), "confidence": float(s)})
        return dets

    dump = {f.name: predict(Image.open(f).convert("RGB"), 0.01)
            for f in sorted((a.data / "valid").glob("*.jpg"))}
    (a.out / f"{a.name}_valid.json").write_text(json.dumps(dump))
    res = time_predictor(predict, a.data / "test", model_name=a.name, dtype="fp16",
                         notes="TensorRT fp16 engine; PIL resize + normalise on the host")
    res["protocol"]["runtime"] = "TensorRT 10.3 fp16 (Python runtime)"
    (a.out / f"{a.name}_e2e.json").write_text(json.dumps(res, indent=2))
    print(a.name, res["reported_median_ms"], res["stable_within_10pct"], flush=True)  # noqa: T201


if __name__ == "__main__":
    main()
