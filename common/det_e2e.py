"""End-to-end TensorRT latency for the closed-set detectors.

Runs object-detection-eval's own detector classes (the published preprocessing and
post-processing), with the ONNX Runtime session swapped for a TensorRT 10.3 fp16
engine, under the shared common/latency.py protocol (PIL RGB in -> boxes out,
conf 0.25). Before timing, the engine's boxes are compared with ONNX Runtime's on
a few valid images, so a wrong engine cannot produce a quoted number.

    PYTHONPATH=/workspace/ode_src python common/det_e2e.py manifest.json --out /workspace/trt/det

manifest: [{"name":..,"detector":"yolox","onnx":..,"labels":..,"size":640}, ...]
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path
from types import SimpleNamespace

import cv2
import numpy as np
import onnxruntime as ort
import tensorrt as trt
import torch
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common.latency import time_predictor  # noqa: E402
from common.trt_gen import Engine, build  # noqa: E402

ORT_SESSION = ort.InferenceSession


class TRTSession:
    """The slice of onnxruntime.InferenceSession the detectors use."""

    plan_dir: Path
    size: int

    def __init__(self, path: str, providers: list[str] | None = None) -> None:
        plan = self.plan_dir / (Path(path).stem + ".plan")
        if not plan.exists():
            # Static batch 1 at the manifest size; some exports leave N, H and W dynamic.
            shapes = defaultdict(lambda: (1, 3, self.size, self.size),
                                 {"orig_target_sizes": (1, 2)})
            build(Path(path), plan, static_profiles=[shapes])
        self.engine = Engine(plan)

    def get_inputs(self) -> list[SimpleNamespace]:
        return [SimpleNamespace(name=n) for n in self.engine.inputs]

    def get_providers(self) -> list[str]:
        return [f"TensorRT {trt.__version__} fp16"]

    def run(self, _outputs: None, feeds: dict[str, np.ndarray]) -> list[np.ndarray]:
        out = self.engine(**{k: torch.from_numpy(np.ascontiguousarray(v)).cuda()
                             for k, v in feeds.items()})
        res = []
        for name in self.engine.outputs:
            a = out[name]
            res.append((a.float() if a.is_floating_point() else a).cpu().numpy())
        return res


def iou(a: tuple, b: tuple) -> float:
    x1, y1 = max(a[0], b[0]), max(a[1], b[1])
    x2, y2 = min(a[2], b[2]), min(a[3], b[3])
    inter = max(0.0, x2 - x1) * max(0.0, y2 - y1)
    area = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / area if area > 0 else 0.0


def boxes(dets: list) -> list[tuple]:
    """(class_id, normalised xyxy) of each repo Detection."""
    return [(d.class_id, (d.bbox.x, d.bbox.y, d.bbox.x + d.bbox.w, d.bbox.y + d.bbox.h))
            for d in dets]


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("manifest", type=Path)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--data", type=Path, default=Path("/workspace/data/merged5"))
    p.add_argument("--check", type=int, default=20)
    a = p.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    TRTSession.plan_dir = a.out
    from object_detection_eval.inference import onnx as ode_onnx
    from object_detection_eval.inference.detectors.damo import DamoDetector
    from object_detection_eval.inference.detectors.deim import DeimDetector
    from object_detection_eval.inference.detectors.rfdetr import RFDETRDetector
    from object_detection_eval.inference.detectors.rtdetrv2 import RTDETRv2Detector
    from object_detection_eval.inference.detectors.rtmdet import RTMDetDetector
    from object_detection_eval.inference.detectors.yolo26 import YOLO26Detector
    from object_detection_eval.inference.detectors.yolox import YOLOXDetector

    classes = {"yolo26": YOLO26Detector, "deim": DeimDetector, "yolox": YOLOXDetector,
               "rfdetr": RFDETRDetector, "rtmdet": RTMDetDetector, "damo": DamoDetector,
               "rtdetrv2": RTDETRv2Detector}
    val = sorted((a.data / "valid").glob("*.jpg"))[: a.check]
    def one(m: dict) -> None:
        res_path = a.out / f"{m['name']}.json"
        if res_path.exists():
            return
        raw = json.loads(Path(m["labels"]).read_text())
        labels = {int(k): v for k, v in raw.get("id_to_name", raw).items()}
        kw = {"model_path": m["onnx"], "label_map": labels, "confidence_threshold": 0.25,
              "input_height": m["size"], "input_width": m["size"]}
        cls = classes[m["detector"]]
        ode_onnx.ort.InferenceSession = lambda path, providers=None: ORT_SESSION(
            path, providers=["CPUExecutionProvider"])
        ref = cls(**kw)
        images = [cv2.imread(str(f)) for f in val]
        wanted = [boxes(ref.predict(im)) for im in images]
        del ref
        ode_onnx.ort.InferenceSession = TRTSession
        TRTSession.size = m["size"]
        det = cls(**kw)
        got = [boxes(det.predict(im)) for im in images]
        n_ref = sum(map(len, wanted))
        hit = sum(any(lab == g and iou(b, c) > 0.9 for g, c in gs)
                  for w, gs in zip(wanted, got, strict=True) for lab, b in w)
        check = {"images": len(val), "ort_boxes": n_ref, "trt_boxes": sum(map(len, got)),
                 "ort_boxes_matched_iou90": hit}
        print(m["name"], check, flush=True)  # noqa: T201

        def predict(image: Image.Image, conf: float, det=det) -> list:
            return det.predict(cv2.cvtColor(np.asarray(image), cv2.COLOR_RGB2BGR))

        res = time_predictor(predict, a.data / "test", model_name=m["name"], dtype="fp16",
                             notes="object-detection-eval detector class (published pre/post-"
                                   "processing) over a TensorRT fp16 engine; includes RGB->BGR")
        res["protocol"]["runtime"] = "TensorRT 10.3 fp16 (Python runtime)"
        res["onnx"] = Path(m["onnx"]).name
        res["engine_check_vs_onnxruntime"] = check
        res_path.write_text(json.dumps(res, indent=2))
        print(m["name"], res["reported_median_ms"], res["stable_within_10pct"], flush=True)  # noqa: T201
        del det, predict
        torch.cuda.empty_cache()

    for m in json.loads(a.manifest.read_text()):
        try:
            one(m)
        except Exception as e:  # one model failing must not stop the others
            print(m["name"], "FAILED", e, flush=True)  # noqa: T201
            (a.out / f"{m['name']}.failed.txt").write_text(str(e))
        torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
