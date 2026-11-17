"""Build an fp16 TensorRT engine from ONNX and time GPU compute, trtexec-style.

The published detector table times engines with ``trtexec --fp16
--noDataTransfers`` and reports its "GPU Compute Time" median / p99. The
TensorRT container images are too large for vast T4 hosts to pull in time, so
this reproduces that measurement with the ``tensorrt`` pip wheel (pin the same
10.3.0): static input shapes, device-resident inputs (no H2D/D2H in the timed
region), CUDA-event timing of ``execute_async_v3`` per iteration.

Usage::

    pip install tensorrt-cu12==10.3.0 torch
    python common/trt_time.py model.onnx --shape images:1x3x640x640 \
        [--shape orig_target_sizes:1x2:int64] --out timing.json
"""

from __future__ import annotations

import argparse
import json
import statistics
from pathlib import Path

import tensorrt as trt
import torch

_DTYPES = {"float32": torch.float32, "float16": torch.float16, "int64": torch.int64,
           "int32": torch.int32}


def build(onnx_path: Path, shapes: dict[str, tuple[int, ...]]) -> trt.ICudaEngine:
    """Parse ONNX and build an fp16 engine with a fixed-shape profile."""
    logger = trt.Logger(trt.Logger.WARNING)
    builder = trt.Builder(logger)
    network = builder.create_network(0)
    parser = trt.OnnxParser(network, logger)
    if not parser.parse(onnx_path.read_bytes()):
        errs = [str(parser.get_error(i)) for i in range(parser.num_errors)]
        raise RuntimeError("ONNX parse failed: " + "; ".join(errs))
    config = builder.create_builder_config()
    config.set_flag(trt.BuilderFlag.FP16)
    profile = builder.create_optimization_profile()
    for i in range(network.num_inputs):
        inp = network.get_input(i)
        shp = shapes.get(inp.name, tuple(inp.shape))
        profile.set_shape(inp.name, shp, shp, shp)
    config.add_optimization_profile(profile)
    blob = builder.build_serialized_network(network, config)
    if blob is None:
        raise RuntimeError("engine build failed")
    return trt.Runtime(logger).deserialize_cuda_engine(blob)


def time_engine(engine: trt.ICudaEngine, shapes: dict[str, tuple[int, ...]],
                dtypes: dict[str, str], warmup: int, iters: int) -> dict[str, float]:
    """Median / p99 GPU compute ms over ``iters`` timed runs."""
    ctx = engine.create_execution_context()
    bufs = []
    for i in range(engine.num_io_tensors):
        name = engine.get_tensor_name(i)
        if engine.get_tensor_mode(name) == trt.TensorIOMode.INPUT:
            ctx.set_input_shape(name, shapes.get(name, tuple(engine.get_tensor_shape(name))))
    for i in range(engine.num_io_tensors):
        name = engine.get_tensor_name(i)
        shp = tuple(ctx.get_tensor_shape(name))
        tdt = trt.nptype(engine.get_tensor_dtype(name))
        torch_dt = _DTYPES.get(dtypes.get(name, ""), torch.from_numpy(
            __import__("numpy").zeros(1, dtype=tdt)).dtype)
        t = (torch.rand(shp, device="cuda") * 640).to(torch_dt) if torch_dt.is_floating_point \
            else torch.full(shp, 640, dtype=torch_dt, device="cuda")
        bufs.append(t)
        ctx.set_tensor_address(name, t.data_ptr())
    stream = torch.cuda.Stream()
    for _ in range(warmup):
        ctx.execute_async_v3(stream.cuda_stream)
    stream.synchronize()
    times = []
    for _ in range(iters):
        s, e = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        s.record(stream)
        ctx.execute_async_v3(stream.cuda_stream)
        e.record(stream)
        e.synchronize()
        times.append(s.elapsed_time(e))
    times.sort()
    return {"median_ms": statistics.median(times), "p99_ms": times[int(0.99 * (len(times) - 1))],
            "iters": iters}


def main() -> None:
    """CLI."""
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("onnx", type=Path)
    p.add_argument("--shape", action="append", default=[],
                   help="name:1x3x640x640[:dtype]")
    p.add_argument("--warmup", type=int, default=200)
    p.add_argument("--iters", type=int, default=1000)
    p.add_argument("--runs", type=int, default=2, help="same-config reruns")
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args()
    shapes, dtypes = {}, {}
    for s in a.shape:
        parts = s.split(":")
        shapes[parts[0]] = tuple(int(x) for x in parts[1].split("x"))
        if len(parts) > 2:  # noqa: PLR2004
            dtypes[parts[0]] = parts[2]
    engine = build(a.onnx, shapes)
    runs = [time_engine(engine, shapes, dtypes, a.warmup, a.iters) for _ in range(a.runs)]
    res = {"onnx": a.onnx.name, "trt_version": trt.__version__, "precision": "fp16",
           "scope": "GPU compute, device-resident IO (trtexec --noDataTransfers equivalent)",
           "gpu": torch.cuda.get_device_name(0), "runs": runs,
           "reported_median_ms": runs[-1]["median_ms"]}
    a.out.write_text(json.dumps(res, indent=2))
    print(json.dumps(res))  # noqa: T201


if __name__ == "__main__":
    main()
