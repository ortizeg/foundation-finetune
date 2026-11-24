"""Per-layer time breakdown of a built engine (TensorRT IProfiler), grouped by ONNX scope.

    python profile_layers.py /workspace/trt/fp16.engine --out /workspace/trt/profile_fp16.json
"""

from __future__ import annotations

import argparse
import json
import re
from collections import defaultdict
from pathlib import Path

import tensorrt as trt
import torch

trt.init_libnvinfer_plugins(trt.Logger(trt.Logger.WARNING), "")  # MSDA plugin engines


class Prof(trt.IProfiler):
    def __init__(self) -> None:
        trt.IProfiler.__init__(self)
        self.t: dict[str, float] = defaultdict(float)

    def report_layer_time(self, name: str, ms: float) -> None:
        self.t[name] += ms


def group(name: str) -> str:
    n = name
    if "backbone" in n:
        return "swin_backbone"
    if "GridSample" in n or "grid_sample" in n.lower():
        return "grid_sample (deformable attn)"
    if "encoder" in n and "decoder" not in n:
        return "encoder_other"
    if "decoder" in n:
        return "decoder_other"
    if "input_proj" in n:
        return "input_proj"
    return "other"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("engine", type=Path)
    ap.add_argument("--iters", type=int, default=10)
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    eng = trt.Runtime(trt.Logger(trt.Logger.WARNING)).deserialize_cuda_engine(a.engine.read_bytes())
    ctx = eng.create_execution_context()
    keep = []
    for i in range(eng.num_io_tensors):
        n = eng.get_tensor_name(i)
        dt = {trt.float32: torch.float32, trt.float16: torch.float16, trt.int64: torch.int64,
              trt.int32: torch.int32}[eng.get_tensor_dtype(n)]
        t = torch.randn(tuple(eng.get_tensor_shape(n)), device="cuda").to(dt) if dt.is_floating_point else \
            torch.zeros(tuple(eng.get_tensor_shape(n)), dtype=dt, device="cuda")
        ctx.set_tensor_address(n, t.data_ptr())
        keep.append(t)
    s = torch.cuda.Stream()
    for _ in range(3):
        ctx.execute_async_v3(s.cuda_stream)
    s.synchronize()
    p = Prof()
    ctx.profiler = p
    for _ in range(a.iters):
        ctx.execute_async_v3(s.cuda_stream)
        s.synchronize()
    per = {k: v / a.iters for k, v in p.t.items()}
    total = sum(per.values())
    g = defaultdict(float)
    for k, v in per.items():
        g[group(k)] += v
    top = sorted(per.items(), key=lambda kv: -kv[1])[:40]
    res = {"total_ms_profiled": total, "groups_ms": dict(sorted(g.items(), key=lambda kv: -kv[1])),
           "n_layers": len(per), "top40": [[re.sub(r"\s+", " ", k)[:300], v] for k, v in top]}
    a.out.write_text(json.dumps(res, indent=2))
    print(json.dumps({"total": total, "groups": res["groups_ms"]}, indent=1))  # noqa: T201


if __name__ == "__main__":
    main()
