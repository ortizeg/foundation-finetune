"""Build an fp16 TensorRT engine for one exported arm, time it, and dump valid predictions.

    python trt_eval.py --onnx yoloe_full_640.onnx --imgsz 640 --kind topk --out-dir /workspace/trt

The engine is built with ``common/trt_time.build`` (TRT 10.3, fp16, fixed 1x3xHxW
profile) and GPU compute is timed with ``common/trt_time.time_engine`` (warmup 200,
1000 iters, two same-config runs, device-resident random inputs): the same code and
settings as the ``trt_time.py`` CLI that reproduced the published table. Also:

- gpu compute with a REAL preprocessed test image resident on the device (matters for
  the NMS engines, whose plugin cost depends on how many candidates pass the threshold);
- end to end via ``common/latency.time_predictor`` (94 test images, conf 0.25, PIL RGB
  in -> letterbox/normalise on CPU -> H2D -> engine -> D2H -> boxes in original pixels);
- the mandatory accuracy check: a valid-split dump at conf 0.001 in the standard format.

``--kind topk``: YOLOE-26 end2end output ``[1,300,6]``. ``--kind nms``: EfficientNMS
outputs (num_detections, detection_boxes xyxy, detection_scores, detection_classes).
``--kind raw``: YOLO-World model_only engine, GPU compute only (no boxes).
"""

from __future__ import annotations

import argparse
import json
import statistics
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402
import tensorrt as trt  # noqa: E402
import torch  # noqa: E402
from PIL import Image  # noqa: E402

from common.latency import time_predictor  # noqa: E402
from common.trt_time import build, time_engine  # noqa: E402

MERGED5 = Path("/workspace/data/merged5")


def letterbox(img: Image.Image, size: int) -> tuple[np.ndarray, float, tuple[int, int]]:
    """Ultralytics LetterBox(auto=False, center=True, pad 114), cv2 INTER_LINEAR resize."""
    import cv2

    a = np.asarray(img)  # RGB HWC uint8
    h, w = a.shape[:2]
    r = min(size / h, size / w)
    nw, nh = round(w * r), round(h * r)
    if (nw, nh) != (w, h):
        a = cv2.resize(a, (nw, nh), interpolation=cv2.INTER_LINEAR)
    dw, dh = (size - nw) / 2, (size - nh) / 2
    top, bottom = round(dh - 0.1), round(dh + 0.1)
    left, right = round(dw - 0.1), round(dw + 0.1)
    a = cv2.copyMakeBorder(a, top, bottom, left, right, cv2.BORDER_CONSTANT, value=(114, 114, 114))
    return a, r, (left, top)


class Runner:
    def __init__(self, engine: trt.ICudaEngine, imgsz: int, kind: str) -> None:
        self.ctx = engine.create_execution_context()
        self.kind, self.imgsz = kind, imgsz
        self.bufs: dict[str, torch.Tensor] = {}
        for i in range(engine.num_io_tensors):
            name = engine.get_tensor_name(i)
            shp = tuple(engine.get_tensor_shape(name))
            dt = torch.from_numpy(np.zeros(1, dtype=trt.nptype(engine.get_tensor_dtype(name)))).dtype
            self.bufs[name] = torch.empty(shp, dtype=dt, device="cuda")
            self.ctx.set_tensor_address(name, self.bufs[name].data_ptr())
        self.inp = next(n for n in self.bufs
                        if engine.get_tensor_mode(n) == trt.TensorIOMode.INPUT)
        self.stream = torch.cuda.Stream()

    def load(self, img: Image.Image) -> tuple[float, tuple[int, int], tuple[int, int]]:
        a, r, pad = letterbox(img, self.imgsz)
        x = torch.from_numpy(np.ascontiguousarray(a.transpose(2, 0, 1)))[None].float().div_(255)
        with torch.cuda.stream(self.stream):
            self.bufs[self.inp].copy_(x, non_blocking=False)
        return r, pad, img.size

    def run(self) -> None:
        self.ctx.execute_async_v3(self.stream.cuda_stream)

    def boxes(self, r: float, pad: tuple[int, int], wh: tuple[int, int], conf: float) -> list[dict]:
        self.stream.synchronize()
        if self.kind == "topk":
            d = self.bufs[next(k for k in self.bufs if k != self.inp)][0].float().cpu().numpy()
            xyxy, sc, cl = d[:, :4], d[:, 4], d[:, 5].astype(int)
        else:
            n = int(self.bufs["num_detections"].cpu()[0, 0])
            xyxy = self.bufs["detection_boxes"][0, :n].float().cpu().numpy()
            sc = self.bufs["detection_scores"][0, :n].float().cpu().numpy()
            cl = self.bufs["detection_classes"][0, :n].cpu().numpy().astype(int)
        keep = sc >= conf
        xyxy, sc, cl = xyxy[keep].copy(), sc[keep], cl[keep]
        xyxy[:, [0, 2]] = ((xyxy[:, [0, 2]] - pad[0]) / r).clip(0, wh[0])
        xyxy[:, [1, 3]] = ((xyxy[:, [1, 3]] - pad[1]) / r).clip(0, wh[1])
        return [{"bbox_xyxy": [float(v) for v in b], "class_id": int(c), "confidence": float(s)}
                for b, c, s in zip(xyxy, cl, sc, strict=True)]

    def predict(self, img: Image.Image, conf: float) -> list[dict]:
        r, pad, wh = self.load(img)
        self.run()
        return self.boxes(r, pad, wh, conf)


def time_real_input(runner: Runner, img: Image.Image, warmup: int, iters: int) -> dict:
    runner.load(img)
    for _ in range(warmup):
        runner.run()
    runner.stream.synchronize()
    ts = []
    for _ in range(iters):
        s, e = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        s.record(runner.stream)
        runner.run()
        e.record(runner.stream)
        e.synchronize()
        ts.append(s.elapsed_time(e))
    ts.sort()
    return {"median_ms": statistics.median(ts), "p99_ms": ts[int(0.99 * (len(ts) - 1))], "iters": iters}


def build_fp32(onnx_path: Path, shapes: dict) -> trt.ICudaEngine:
    """Same as common.trt_time.build but without the FP16 flag (diagnostic only)."""
    logger = trt.Logger(trt.Logger.WARNING)
    builder = trt.Builder(logger)
    network = builder.create_network(0)
    parser = trt.OnnxParser(network, logger)
    if not parser.parse(onnx_path.read_bytes()):
        raise RuntimeError("ONNX parse failed")
    config = builder.create_builder_config()
    profile = builder.create_optimization_profile()
    for i in range(network.num_inputs):
        inp = network.get_input(i)
        shp = shapes.get(inp.name, tuple(inp.shape))
        profile.set_shape(inp.name, shp, shp, shp)
    config.add_optimization_profile(profile)
    return trt.Runtime(logger).deserialize_cuda_engine(builder.build_serialized_network(network, config))


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--onnx", type=Path, required=True)
    p.add_argument("--imgsz", type=int, required=True)
    p.add_argument("--kind", choices=["topk", "nms", "raw"], required=True)
    p.add_argument("--out-dir", type=Path, required=True)
    p.add_argument("--precision", choices=["fp16", "fp32"], default="fp16",
                   help="fp32: accuracy-only diagnostic (valid dump, no timing)")
    a = p.parse_args()
    trt.init_libnvinfer_plugins(None, "")  # EfficientNMS_TRT (trtexec loads it implicitly)
    shapes = {"images": (1, 3, a.imgsz, a.imgsz)}
    if a.precision == "fp32":
        engine = build_fp32(a.onnx, shapes)
        runner = Runner(engine, a.imgsz, a.kind)
        coco = json.loads((MERGED5 / "valid" / "_annotations.coco.json").read_text())
        dump = {im["file_name"]: runner.predict(
            Image.open(MERGED5 / "valid" / im["file_name"]).convert("RGB"), 0.001) for im in coco["images"]}
        (a.out_dir / f"{a.onnx.stem}_trt_fp32_valid.json").write_text(json.dumps(dump))
        print("fp32 dump written")  # noqa: T201
        return
    engine = build(a.onnx, shapes)
    stem = a.onnx.stem
    runs = [time_engine(engine, shapes, {}, 200, 1000) for _ in range(2)]
    res = {"onnx": a.onnx.name, "trt_version": trt.__version__, "precision": "fp16",
           "gpu": torch.cuda.get_device_name(0), "input": f"images:1x3x{a.imgsz}x{a.imgsz}",
           "gpu_compute_random_input": {
               "scope": "GPU compute, device-resident IO (trtexec --noDataTransfers equivalent; "
                        "common/trt_time.time_engine, warmup 200, 1000 iters)",
               "runs": runs, "reported_median_ms": runs[-1]["median_ms"],
               "reported_p99_ms": runs[-1]["p99_ms"]}}
    if a.kind != "raw":
        runner = Runner(engine, a.imgsz, a.kind)
        test_imgs = sorted(p for p in (MERGED5 / "test").iterdir() if p.suffix.lower() in {".jpg", ".png"})
        img0 = Image.open(test_imgs[0]).convert("RGB")
        real = [time_real_input(runner, img0, 200, 1000) for _ in range(2)]
        res["gpu_compute_real_input"] = {"image": test_imgs[0].name, "runs": real,
                                         "reported_median_ms": real[-1]["median_ms"]}

        def predict_fn(image, conf):
            return runner.predict(image, conf)

        e2e = time_predictor(predict_fn, MERGED5 / "test", model_name=stem, dtype="fp16",
                             notes="TensorRT 10.3 fp16 engine via TRT Python runtime; CPU letterbox "
                                   "(cv2) + /255, H2D, execute_async_v3, D2H, conf filter, unletterbox")
        e2e["protocol"]["runtime"] = "TensorRT 10.3 fp16 (Python runtime)"
        res["e2e"] = e2e
        coco = json.loads((MERGED5 / "valid" / "_annotations.coco.json").read_text())
        dump = {im["file_name"]: predict_fn(Image.open(MERGED5 / "valid" / im["file_name"]).convert("RGB"), 0.001)
                for im in coco["images"]}
        (a.out_dir / f"{stem}_trt_valid.json").write_text(json.dumps(dump))
        res["valid_dump"] = f"{stem}_trt_valid.json ({len(dump)} images, conf 0.001)"
    (a.out_dir / f"{stem}_trt.json").write_text(json.dumps(res, indent=2))
    print(json.dumps({k: v for k, v in res.items() if k != "e2e"}))  # noqa: T201
    if "e2e" in res:
        print("e2e", res["e2e"]["reported_median_ms"], res["e2e"]["runs"])  # noqa: T201


if __name__ == "__main__":
    main()
