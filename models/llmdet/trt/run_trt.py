"""Build the fp16 TensorRT engine for LLMDet on a T4, time it, dump valid, time end-to-end.

  python models/llmdet/trt/run_trt.py --onnx /workspace/t4/llmdet.onnx --tag fp16 \
      --outdir /workspace/t4 [--fp32-layers norm,softmax] [--steps build,time,valid,e2e]

build : common/trt_time.build() (fp16, static profile), serialised to <outdir>/<tag>.engine.
        With --fp32-layers, layers whose name contains any of the given substrings are pinned
        to fp32 (OBEY_PRECISION_CONSTRAINTS), the `--layerPrecisions` equivalent.
time  : common/trt_time.time_engine(), 200 warmup + 1000 iters, two same-config runs
        (trtexec --noDataTransfers equivalent GPU compute).
valid : TRT over merged5 valid, score >= 0.01, top 300 -> <outdir>/<tag>_valid.json
        (standard dump: {file_name: [{bbox_xyxy, class_id, confidence}]}).
e2e   : common/latency.time_predictor over the 94 test images: PIL -> uint8 tensor -> GPU
        resize/normalise (same torch code as PyTorch) -> engine -> conf 0.25 filter -> boxes.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import tensorrt as trt
import torch

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "models" / "llmdet"))

from common import trt_time  # noqa: E402
from common.latency import time_predictor  # noqa: E402
from llmdet_common import pil_to_u8, to_pixels  # noqa: E402

trt.init_libnvinfer_plugins(trt.Logger(trt.Logger.WARNING), "")  # MSDA plugin
import os  # noqa: E402

# Input size: round 1 = 750x1333 (short 800 / cap 1333). E5 sets LLMDET_HW=360,640 (long side 640).
_H, _W = (int(v) for v in os.environ.get("LLMDET_HW", "750,1333").split(","))
LONG_CAP = max(_H, _W)
SHAPES = {"pixel_values": (1, 3, _H, _W), "orig_target_sizes": (1, 2)}
DTYPES = {"orig_target_sizes": "int64"}
DATA = Path("/workspace/data/merged5")


def build(onnx: Path, fp32_layers: list[str], fp16: bool = True) -> bytes:
    logger = trt.Logger(trt.Logger.WARNING)
    builder = trt.Builder(logger)
    network = builder.create_network(0)
    parser = trt.OnnxParser(network, logger)
    if not parser.parse_from_file(str(onnx)):
        raise RuntimeError("; ".join(str(parser.get_error(i)) for i in range(parser.num_errors)))
    config = builder.create_builder_config()
    if fp16:
        config.set_flag(trt.BuilderFlag.FP16)
    if fp32_layers:
        config.set_flag(trt.BuilderFlag.OBEY_PRECISION_CONSTRAINTS)
        n = 0
        for i in range(network.num_layers):
            ly = network.get_layer(i)
            if any(s in ly.name.lower() for s in fp32_layers) and ly.type not in (
                    trt.LayerType.CONSTANT, trt.LayerType.SHAPE, trt.LayerType.IDENTITY,
                    trt.LayerType.SLICE) and all(
                    ly.get_output(j).dtype in (trt.float16, trt.float32)
                    for j in range(ly.num_outputs)):
                if ly.type not in (trt.LayerType.PLUGIN_V2, trt.LayerType.PLUGIN_V3):
                    ly.precision = trt.float32  # plugin has int32 shape inputs: pin output only
                for j in range(ly.num_outputs):
                    if ly.get_output(j).dtype in (trt.float16, trt.float32):
                        ly.set_output_type(j, trt.float32)
                n += 1
        print(f"pinned {n} layers to fp32 ({fp32_layers})")
    profile = builder.create_optimization_profile()
    for i in range(network.num_inputs):
        inp = network.get_input(i)
        shp = SHAPES[inp.name]
        profile.set_shape(inp.name, shp, shp, shp)
    config.add_optimization_profile(profile)
    blob = builder.build_serialized_network(network, config)
    if blob is None:
        raise RuntimeError("engine build failed")
    return bytes(blob)


class Runner:
    def __init__(self, engine: trt.ICudaEngine) -> None:
        self.ctx = engine.create_execution_context()
        self.bufs: dict[str, torch.Tensor] = {}
        for i in range(engine.num_io_tensors):
            name = engine.get_tensor_name(i)
            shp = tuple(engine.get_tensor_shape(name))
            dt = {trt.float32: torch.float32, trt.float16: torch.float16,
                  trt.int64: torch.int64, trt.int32: torch.int32}[engine.get_tensor_dtype(name)]
            self.bufs[name] = torch.zeros(shp, dtype=dt, device="cuda")
            self.ctx.set_tensor_address(name, self.bufs[name].data_ptr())
        self.stream = torch.cuda.Stream()

    @torch.no_grad()
    def __call__(self, im, conf: float) -> list[dict]:
        w, h = im.size
        px = to_pixels(pil_to_u8(im).to("cuda", non_blocking=True), 800, LONG_CAP)
        assert tuple(px.shape) == SHAPES["pixel_values"][1:], px.shape
        self.bufs["pixel_values"].copy_(px[None])
        self.bufs["orig_target_sizes"].copy_(torch.tensor([[w, h]], device="cuda"))
        torch.cuda.current_stream().synchronize()
        self.ctx.execute_async_v3(self.stream.cuda_stream)
        self.stream.synchronize()
        s = self.bufs["scores"][0]
        keep = s >= conf
        b = self.bufs["boxes"][0][keep].tolist()
        c = self.bufs["labels"][0][keep].tolist()
        sc = s[keep].tolist()
        return [{"bbox_xyxy": [round(v, 2) for v in bb], "class_id": int(k),
                 "confidence": round(float(x), 5)} for bb, k, x in zip(b, c, sc, strict=True)]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--onnx", type=Path, required=True)
    ap.add_argument("--tag", default="fp16")
    ap.add_argument("--outdir", type=Path, required=True)
    ap.add_argument("--fp32-layers", default="")
    ap.add_argument("--steps", default="build,time,valid,e2e")
    ap.add_argument("--fp32", action="store_true", help="no FP16 flag (diagnostic)")
    ap.add_argument("--warmup", type=int, default=200)
    ap.add_argument("--iters", type=int, default=1000)
    a = ap.parse_args()
    steps = a.steps.split(",")
    eng_path = a.outdir / f"{a.tag}.engine"
    fp32 = [s for s in a.fp32_layers.lower().split(",") if s]
    if "build" in steps:
        import time

        t0 = time.time()
        eng_path.write_bytes(build(a.onnx, fp32, not a.fp32))
        print(f"built {eng_path} in {time.time() - t0:.0f}s")
    engine = trt.Runtime(trt.Logger(trt.Logger.WARNING)).deserialize_cuda_engine(
        eng_path.read_bytes())
    if "time" in steps:
        runs = [trt_time.time_engine(engine, SHAPES, DTYPES, a.warmup, a.iters) for _ in range(2)]
        res = {"onnx": a.onnx.name, "trt_version": trt.__version__, "precision": a.tag,
               "fp32_layers": fp32, "warmup": a.warmup, "scope": "GPU compute, device-resident IO "
               "(trtexec --noDataTransfers equivalent)",
               "gpu": torch.cuda.get_device_name(0), "runs": runs,
               "reported_median_ms": runs[-1]["median_ms"]}
        (a.outdir / f"{a.tag}_gpu.json").write_text(json.dumps(res, indent=2))
        print(json.dumps(res))
    run = Runner(engine)
    if "valid" in steps:
        from PIL import Image

        d = json.loads((DATA / "valid" / "_annotations.coco.json").read_text())
        dump = {im["file_name"]: run(Image.open(DATA / "valid" / im["file_name"]).convert("RGB"),
                                     0.01) for im in d["images"]}
        (a.outdir / f"{a.tag}_valid.json").write_text(json.dumps(dump))
        print(f"valid: {len(dump)} images, {sum(map(len, dump.values()))} boxes")
    if "e2e" in steps:
        res = time_predictor(run, DATA / "test", model_name=f"LLMDet-L (peft) TensorRT {a.tag}",
                             dtype=f"trt-{a.tag}",
                             notes="TensorRT engine; PIL -> GPU resize/normalise (torch) -> "
                                   "engine (to-boxes, top-300) -> conf filter on host")
        res["protocol"]["runtime"] = f"TensorRT {trt.__version__} Python runtime"
        (a.outdir / f"{a.tag}_e2e.json").write_text(json.dumps(res, indent=2))
        print(json.dumps({k: res[k] for k in ("runs", "reported_median_ms", "reported_p90_ms")}))


if __name__ == "__main__":
    main()
