"""End-to-end TensorRT latency for the closed-set detectors.

Runs object-detection-eval's own detector classes (the published preprocessing and
post-processing), with the ONNX Runtime session swapped for a TensorRT 10.3 fp16
engine, under the shared common/latency.py protocol (PIL RGB in -> boxes out,
conf 0.25). Before timing, the engine's boxes are compared with ONNX Runtime's on
a few valid images, so a wrong engine cannot produce a quoted number.

    PYTHONPATH=/workspace/ode_src python common/det_e2e.py manifest.json --out /workspace/trt/det

manifest: [{"name":..,"detector":"yolox","onnx":..,"labels":..,"size":640}, ...]
  optional per entry: "nms_graft": true (the ONNX ends in an EfficientNMS_TRT node, see
  scripts/graft_efficientnms.py in object-detection-eval; NMS then runs on the GPU),
  "pre": "cv2" (swap the PIL antialiased square resize for cv2.resize; timing only).

Each result also carries ``stages``: per-image pre-processing, engine (host-to-device copy,
execution, copy back) and post-processing times, taken from the same calls as the total.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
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
STAGES: dict[str, list[float]] = {"pre": [], "engine": [], "post": []}


class Timed:
    """Call-through wrapper that appends each call's wall time (ms) to ``STAGES[stage]``."""

    def __init__(self, fn, stage: str, owner=None) -> None:
        self._fn, self._stage, self._owner = fn, stage, owner

    def __call__(self, *a, **k):
        t0 = time.perf_counter()
        out = self._fn(*a, **k)
        STAGES[self._stage].append((time.perf_counter() - t0) * 1000.0)
        return out

    def __getattr__(self, name):  # the post-processor's helpers (_normalize_boxes, ...)
        return getattr(self._fn, name)


class NmsOutputs:
    """Post-processor for EfficientNMS_TRT outputs: num_dets, boxes, scores, classes."""

    def __init__(self, base, conf: float) -> None:
        self.base, self.conf = base, conf

    def __call__(self, outputs, w, h, transform=None):
        num, boxes, scores, classes = outputs[:4]
        n = int(np.asarray(num).reshape(-1)[0])
        boxes, scores = np.asarray(boxes)[0][:n], np.asarray(scores)[0][:n]
        classes = np.asarray(classes)[0][:n]
        keep = scores > self.conf
        boxes, scores, classes = boxes[keep], scores[keep], classes[keep]
        if not len(scores):
            return []
        if transform is None and hasattr(self.base, "model_input_size"):
            # DAMO: square resize, boxes divided by the model input size.
            s = float(self.base.model_input_size)
            x1, y1, x2, y2 = (boxes / s).T
            nb = np.stack([x1, y1, x2 - x1, y2 - y1], axis=1)
        else:
            nb = self.base._normalize_boxes(boxes, w, h, transform)
        return [self.base._make_detection(nb[i, 0], nb[i, 1], nb[i, 2], nb[i, 3],
                                          scores[i], int(classes[i])) for i in range(len(scores))]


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
        t0 = time.perf_counter()
        res = self._run(feeds)
        STAGES["engine"].append((time.perf_counter() - t0) * 1000.0)
        return res

    def _run(self, feeds: dict[str, np.ndarray]) -> list[np.ndarray]:
        out = self.engine(**{k: torch.from_numpy(np.ascontiguousarray(v)).cuda()
                             for k, v in feeds.items()})
        res = []
        for name in self.engine.outputs:
            a = out[name]
            res.append((a.float() if a.is_floating_point() else a).cpu().numpy())
        return res


def stage_summary(res: dict) -> dict:
    """Mean and median of each stage over the images of the reported (last) run."""
    n = res["runs"][-1]["n"]
    out = {}
    for k, v in STAGES.items():
        tail = v[-n:]
        out[k] = {"mean_ms": float(np.mean(tail)), "median_ms": float(np.median(tail)),
                  "calls": len(v)}
    parts = sum(out[k]["mean_ms"] for k in STAGES)
    out["other_mean_ms"] = res["runs"][-1]["mean_ms"] - parts  # RGB->BGR, glue, Python
    out["total_mean_ms"] = res["runs"][-1]["mean_ms"]
    return out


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
    trt.init_libnvinfer_plugins(None, "")  # EfficientNMS_TRT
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
        ref_kw = dict(kw, model_path=m.get("ref_onnx", m["onnx"]))
        ref = cls(**ref_kw)
        images = [cv2.imread(str(f)) for f in val]
        wanted = [boxes(ref.predict(im)) for im in images]
        del ref
        ode_onnx.ort.InferenceSession = TRTSession
        TRTSession.size = m["size"]
        det = cls(**kw)
        if m.get("pre") == "cv2" and hasattr(det, "_letterbox"):
            from object_detection_eval.inference.preprocess import Letterbox
            cfg = det._letterbox.config.model_copy(update={"antialias": False})
            det._letterbox = Letterbox(cfg)
        if m.get("nms_graft"):
            det.post_processor = NmsOutputs(det.post_processor, 0.25)
        got = [boxes(det.predict(im)) for im in images]
        n_ref = sum(map(len, wanted))
        hit = sum(any(lab == g and iou(b, c) > 0.9 for g, c in gs)
                  for w, gs in zip(wanted, got, strict=True) for lab, b in w)
        check = {"images": len(val), "ort_boxes": n_ref, "trt_boxes": sum(map(len, got)),
                 "ort_boxes_matched_iou90": hit}
        print(m["name"], check, flush=True)  # noqa: T201

        for name in ("_letterbox", "preprocess"):
            if hasattr(det, name):
                setattr(det, name, Timed(getattr(det, name), "pre"))
                break
        det.post_processor = Timed(det.post_processor, "post")

        def predict(image: Image.Image, conf: float, det=det) -> list:
            return det.predict(cv2.cvtColor(np.asarray(image), cv2.COLOR_RGB2BGR))

        for v in STAGES.values():
            v.clear()

        res = time_predictor(predict, a.data / "test", model_name=m["name"], dtype="fp16",
                             notes="object-detection-eval detector class (published pre/post-"
                                   "processing) over a TensorRT fp16 engine; includes RGB->BGR")
        res["stages"] = stage_summary(res)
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
            import traceback
            traceback.print_exc()
            print(m["name"], "FAILED", e, flush=True)  # noqa: T201
            (a.out / f"{m['name']}.failed.txt").write_text(str(e))
        torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
