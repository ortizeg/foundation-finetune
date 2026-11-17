"""On a T4: build the fp16 engine, time it (common/trt_time.py), dump val, time e2e.

  python run_trt.py --onnx owlv2.onnx --work /workspace/t4 [--fp32-norm] [--tag fp16]

Writes in --work: engine_<tag>.plan, trt_time_<tag>.json (GPU compute, 2 runs),
valid_<tag>_cv2pre.json / valid_<tag>_hfpre.json (val dumps, conf 0.01),
e2e_<tag>.json (common/latency.py protocol, PIL in -> boxes out, cv2 pre-processing;
plus one run with the HF processor and a per-stage breakdown).
"""

from __future__ import annotations

import argparse
import json
import statistics
import sys
import time
from pathlib import Path

import numpy as np
import tensorrt as trt
import torch
from PIL import Image

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(HERE))
import owl  # noqa: E402
from common.latency import time_predictor  # noqa: E402
from common.trt_time import build, time_engine  # noqa: E402
from fast_pre import preprocess  # noqa: E402

SHAPES = {"pixel_values": (1, 3, 1008, 1008), "orig_target_sizes": (1, 2)}
DTYPES = {"orig_target_sizes": "int64"}


def build_fp32_norm(onnx_path: Path) -> trt.ICudaEngine:
    """fp16 engine with normalisation / softmax / reduce / pow layers pinned to fp32."""
    logger = trt.Logger(trt.Logger.WARNING)
    builder = trt.Builder(logger)
    network = builder.create_network(0)
    parser = trt.OnnxParser(network, logger)
    if not parser.parse(onnx_path.read_bytes()):
        raise RuntimeError("parse failed")
    config = builder.create_builder_config()
    config.set_flag(trt.BuilderFlag.FP16)
    config.set_flag(trt.BuilderFlag.OBEY_PRECISION_CONSTRAINTS)
    pinned = {trt.LayerType.NORMALIZATION, trt.LayerType.SOFTMAX, trt.LayerType.REDUCE}
    n = 0
    for i in range(network.num_layers):
        ly = network.get_layer(i)
        if ly.type in pinned or (ly.type == trt.LayerType.ELEMENTWISE and "Pow" in ly.name):
            ly.precision = trt.float32
            for j in range(ly.num_outputs):
                if ly.get_output(j).dtype in (trt.float32, trt.float16):
                    ly.set_output_type(j, trt.float32)
            n += 1
    print(f"pinned {n} layers to fp32", flush=True)
    profile = builder.create_optimization_profile()
    for i in range(network.num_inputs):
        inp = network.get_input(i)
        shp = SHAPES[inp.name]
        profile.set_shape(inp.name, shp, shp, shp)
    config.add_optimization_profile(profile)
    blob = builder.build_serialized_network(network, config)
    return trt.Runtime(logger).deserialize_cuda_engine(blob)


class Runner:
    """Device-resident IO buffers; host numpy in -> host numpy out."""

    def __init__(self, engine: trt.ICudaEngine):
        self.ctx = engine.create_execution_context()
        self.buf = {}
        for i in range(engine.num_io_tensors):
            name = engine.get_tensor_name(i)
            if engine.get_tensor_mode(name) == trt.TensorIOMode.INPUT:
                self.ctx.set_input_shape(name, SHAPES[name])
        for i in range(engine.num_io_tensors):
            name = engine.get_tensor_name(i)
            np_dt = trt.nptype(engine.get_tensor_dtype(name))
            t = torch.from_numpy(np.zeros(tuple(self.ctx.get_tensor_shape(name)), dtype=np_dt)).cuda()
            self.buf[name] = t
            self.ctx.set_tensor_address(name, t.data_ptr())
        self.stream = torch.cuda.Stream()

    def __call__(self, pv: np.ndarray, w: int, h: int):
        with torch.cuda.stream(self.stream):
            self.buf["pixel_values"].copy_(torch.from_numpy(pv), non_blocking=False)
            self.buf["orig_target_sizes"].copy_(torch.tensor([[w, h]], dtype=torch.int64))
        self.ctx.execute_async_v3(self.stream.cuda_stream)
        self.stream.synchronize()
        return (self.buf["boxes"][0].cpu().numpy(), self.buf["scores"][0].cpu().numpy(),
                self.buf["labels"][0].cpu().numpy())


def to_dets(out, conf: float) -> list[dict]:
    b, s, lab = out
    k = s >= conf
    return [{"bbox_xyxy": [round(float(v), 2) for v in bb], "class_id": int(c), "confidence": float(sc)}
            for bb, c, sc in zip(b[k], lab[k], s[k])]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--onnx", type=Path, required=True)
    ap.add_argument("--work", type=Path, required=True)
    ap.add_argument("--data", type=Path, default=Path("/workspace/data/merged5"))
    ap.add_argument("--tag", default="fp16")
    ap.add_argument("--fp32-norm", action="store_true")
    ap.add_argument("--skip-hf-e2e", action="store_true")
    a = ap.parse_args()
    w = a.work
    plan = w / f"engine_{a.tag}.plan"
    t0 = time.time()
    if plan.exists():
        engine = trt.Runtime(trt.Logger(trt.Logger.WARNING)).deserialize_cuda_engine(plan.read_bytes())
    else:
        engine = build_fp32_norm(a.onnx) if a.fp32_norm else build(a.onnx, SHAPES)
        plan.write_bytes(engine.serialize())
    print(f"engine ready in {time.time() - t0:.0f}s ({plan.stat().st_size / 1e6:.0f} MB)", flush=True)

    # 1) GPU compute, trtexec --noDataTransfers equivalent (common/trt_time.py), 2 runs
    runs = [time_engine(engine, SHAPES, DTYPES, 200, 1000) for _ in range(2)]
    tt = {"onnx": a.onnx.name, "trt_version": trt.__version__, "precision": "fp16" + ("+fp32-norm" if a.fp32_norm else ""),
          "scope": "GPU compute, device-resident IO (trtexec --noDataTransfers equivalent)",
          "gpu": torch.cuda.get_device_name(0), "runs": runs, "reported_median_ms": runs[-1]["median_ms"]}
    (w / f"trt_time_{a.tag}.json").write_text(json.dumps(tt, indent=2))
    print(json.dumps(tt), flush=True)

    run = Runner(engine)
    # 2) sanity vs the PyTorch fp32 wrapper on the reference image
    ref = np.load(a.onnx.with_suffix(".ref.npz"))
    o = run(ref["pixel_values"], *map(int, ref["size"]))
    print("ref check: max|score diff| %.4f, top-50 box max diff %.2f px, label agree top-50 %.2f" % (
        np.abs(o[1] - ref["scores"][0]).max(), np.abs(o[0][:50] - ref["boxes"][0][:50]).max(),
        (o[2][:50] == ref["labels"][0][:50]).mean()), flush=True)

    # 3) val dumps: cv2 pre-processing and the HF processor
    from transformers import Owlv2ImageProcessor

    hf = Owlv2ImageProcessor.from_pretrained(owl.MODEL_ID)
    items = owl.load_split(a.data / "valid" / "_annotations.coco.json")
    dumps = {"cv2pre": {}, "hfpre": {}}
    maxdiff = 0.0
    for f, W, H, *_ in items:
        im = Image.open(a.data / "valid" / f).convert("RGB")
        pv_cv = preprocess(np.asarray(im))
        pv_hf = hf(images=im, return_tensors="np")["pixel_values"].astype(np.float32)
        maxdiff = max(maxdiff, float(np.abs(pv_cv - pv_hf).max()))
        dumps["cv2pre"][f] = to_dets(run(pv_cv, W, H), 0.01)
        dumps["hfpre"][f] = to_dets(run(pv_hf, W, H), 0.01)
    for k, d in dumps.items():
        p = w / f"valid_{a.tag}_{k}.json"
        p.write_text(json.dumps(d))
        print(f"{p.name}: monitor mAP {owl.coco_map(d, a.data / 'valid' / '_annotations.coco.json'):.4f}", flush=True)
    print(f"val pixel_values max |cv2 - HF| = {maxdiff:.2e}", flush=True)

    # 4) end-to-end (common/latency.py protocol on the 94 test images; timing only)
    def pred_cv(im: Image.Image, conf: float) -> list[dict]:
        W, H = im.size
        return to_dets(run(preprocess(np.asarray(im)), W, H), conf)

    def pred_hf(im: Image.Image, conf: float) -> list[dict]:
        W, H = im.size
        return to_dets(run(hf(images=im, return_tensors="np")["pixel_values"].astype(np.float32), W, H), conf)

    test = a.data / "test"
    e2e = {"cv2pre": time_predictor(pred_cv, test, model_name="OWLv2-L/14 fine-tuned (full), TensorRT fp16",
                                    dtype="fp16", notes="TensorRT 10.3 fp16 engine; cv2 pre-processing (fast_pre.py)")}
    if not a.skip_hf_e2e:
        e2e["hfpre"] = time_predictor(pred_hf, test, model_name="OWLv2-L/14 fine-tuned (full), TensorRT fp16",
                                      dtype="fp16", runs=1, notes="TensorRT 10.3 fp16 engine; HF Owlv2ImageProcessor")
    for v in e2e.values():
        v["protocol"]["runtime"] = f"TensorRT {trt.__version__} Python runtime"
    # per-stage breakdown over the 94 test images (1 pass after the e2e warmup)
    paths = sorted(p for p in test.iterdir() if p.suffix.lower() in {".jpg", ".png"})
    st = {"pre_cv2": [], "pre_hf": [], "engine_incl_h2d_d2h": [], "decode_filter": []}
    for p in paths:
        im = Image.open(p).convert("RGB")
        W, H = im.size
        t = time.perf_counter(); pv = preprocess(np.asarray(im)); st["pre_cv2"].append(time.perf_counter() - t)
        t = time.perf_counter(); hf(images=im, return_tensors="np"); st["pre_hf"].append(time.perf_counter() - t)
        t = time.perf_counter(); o = run(pv, W, H); st["engine_incl_h2d_d2h"].append(time.perf_counter() - t)
        t = time.perf_counter(); to_dets(o, 0.25); st["decode_filter"].append(time.perf_counter() - t)
    e2e["stage_median_ms"] = {k: 1000 * statistics.median(v) for k, v in st.items()}
    (w / f"e2e_{a.tag}.json").write_text(json.dumps(e2e, indent=2))
    print(json.dumps(e2e["stage_median_ms"]), flush=True)
    print("RUNDONE", flush=True)


if __name__ == "__main__":
    main()
