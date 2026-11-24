"""Per-layer TensorRT profile of a built engine (where do the milliseconds go?).

  python models/llmdet/trt/profile_layers.py --engine /workspace/t4/fp16.engine --out prof.json
"""

from __future__ import annotations

import argparse
import collections
import json
import re
import sys
from pathlib import Path

import tensorrt as trt
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
from common import trt_time  # noqa: E402

trt.init_libnvinfer_plugins(trt.Logger(trt.Logger.WARNING), "")
SHAPES = {"pixel_values": (1, 3, 750, 1333), "orig_target_sizes": (1, 2)}


class Prof(trt.IProfiler):
    def __init__(self) -> None:
        super().__init__()
        self.t: dict[str, float] = collections.defaultdict(float)
        self.n = 0

    def report_layer_time(self, name: str, ms: float) -> None:
        self.t[name] += ms


def bucket(name: str) -> str:
    n = name.lower()
    for key in ("gridsample", "grid_sample", "backbone", "text_enhancer", "fusion",
                "deformable", "encoder", "decoder", "topk"):
        if key in n:
            return key
    return re.sub(r"_\d+", "", name.split("/")[1] if "/" in name else name)[:40]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--engine", type=Path, required=True)
    ap.add_argument("--iters", type=int, default=5)
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    engine = trt.Runtime(trt.Logger(trt.Logger.WARNING)).deserialize_cuda_engine(
        a.engine.read_bytes())
    trt_time.time_engine(engine, SHAPES, {"orig_target_sizes": "int64"}, 3, 3)  # warm
    ctx = engine.create_execution_context()
    bufs = []
    for i in range(engine.num_io_tensors):
        name = engine.get_tensor_name(i)
        shp = tuple(engine.get_tensor_shape(name))
        dt = torch.int64 if engine.get_tensor_dtype(name) == trt.int64 else torch.float32
        t = torch.zeros(shp, dtype=dt, device="cuda")
        if name == "pixel_values":
            t.normal_()
        if name == "orig_target_sizes":
            t[:] = torch.tensor([[1920, 1080]])
        bufs.append(t)
        ctx.set_tensor_address(name, t.data_ptr())
    p = Prof()
    ctx.profiler = p
    for _ in range(a.iters):
        ctx.execute_v2([b.data_ptr() for b in bufs])
    per = {k: v / a.iters for k, v in p.t.items()}
    total = sum(per.values())
    top = sorted(per.items(), key=lambda kv: -kv[1])[:40]
    buckets: dict[str, float] = collections.defaultdict(float)
    for k, v in per.items():
        buckets[bucket(k)] += v
    res = {"total_ms": total, "buckets": dict(sorted(buckets.items(), key=lambda kv: -kv[1])),
           "top_layers": top}
    a.out.write_text(json.dumps(res, indent=2))
    print(json.dumps({"total_ms": total, "buckets": res["buckets"]}, indent=1)[:3000])
    for k, v in top[:25]:
        print(f"{v:8.2f}  {k[:160]}")


if __name__ == "__main__":
    main()
