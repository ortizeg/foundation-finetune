"""TensorRT fp16 runtime for the generative VLMs (engines driven from Python).

Same toolchain as ``common/trt_time.py`` (TensorRT 10.3 pip wheel, fp16). The
detectors are one forward pass; the VLMs run an encoder engine once and a
decoder engine once per output token, with the KV cache held in device memory by
the caller. Tensors are torch CUDA tensors bound by address, so nothing but the
chosen token id crosses to the host inside the loop.

Build from the command line::

    python common/trt_gen.py model.onnx model.plan \
        [--dyn name:1x1x2048:1x2100x2048] [--fp32 LayerNormalization,Softmax]
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path

import tensorrt as trt
import torch

_TORCH = {
    trt.DataType.FLOAT: torch.float32,
    trt.DataType.HALF: torch.float16,
    trt.DataType.INT64: torch.int64,
    trt.DataType.INT32: torch.int32,
    trt.DataType.BOOL: torch.bool,
}


def build(
    onnx_path: Path,
    plan_path: Path,
    dynamic: dict[str, tuple[tuple[int, ...], tuple[int, ...]]] | None = None,
    fp32_ops: tuple[str, ...] = (),
    opt_min: bool = False,
    static_profiles: list[dict[str, tuple[int, ...]]] | None = None,
) -> None:
    """Parse ONNX (external data resolved next to the file) and serialize an fp16 plan.

    ``dynamic`` maps an input name to its (min, max) shape; every other input is
    static. ``fp32_ops`` pins layers whose name contains any of the substrings.
    """
    logger = trt.Logger(trt.Logger.WARNING)
    builder = trt.Builder(logger)
    network = builder.create_network(0)
    parser = trt.OnnxParser(network, logger)
    if not parser.parse_from_file(str(onnx_path)):
        errs = [str(parser.get_error(i)) for i in range(parser.num_errors)]
        raise RuntimeError("ONNX parse failed: " + "; ".join(errs))
    config = builder.create_builder_config()
    config.set_flag(trt.BuilderFlag.FP16)
    if fp32_ops:
        config.set_flag(trt.BuilderFlag.OBEY_PRECISION_CONSTRAINTS)
        n = 0
        for i in range(network.num_layers):
            layer = network.get_layer(i)
            floats = (trt.DataType.FLOAT, trt.DataType.HALF)
            # Integer layers (shapes, index constants) cannot take a float precision.
            if any(s in layer.name for s in fp32_ops) and all(
                    layer.get_output(j).dtype in floats for j in range(layer.num_outputs)):
                layer.precision = trt.DataType.FLOAT
                for j in range(layer.num_outputs):
                    layer.set_output_type(j, trt.DataType.FLOAT)
                n += 1
        print(f"pinned {n} layers to fp32", flush=True)  # noqa: T201
    # Several static profiles (e.g. whole prompt, single decode step) share one copy
    # of the weights and each gets fixed-shape kernels.
    for shapes in static_profiles or [None]:
        profile = builder.create_optimization_profile()
        for i in range(network.num_inputs):
            inp = network.get_input(i)
            if shapes is not None:
                lo = hi = shapes[inp.name]
            else:
                # Exports with a dynamic batch axis are built at batch 1.
                own = tuple(1 if k == 0 and d < 0 else d for k, d in enumerate(inp.shape))
                lo, hi = (dynamic or {}).get(inp.name, (own, own))
            # The optimisation shape must be self-consistent across inputs; the minima are.
            profile.set_shape(inp.name, lo, lo if opt_min else hi, hi)
        config.add_optimization_profile(profile)
    t0 = time.time()
    blob = builder.build_serialized_network(network, config)
    if blob is None:
        raise RuntimeError("engine build failed")
    Path(plan_path).write_bytes(blob)
    print(f"built {plan_path} ({Path(plan_path).stat().st_size / 1e9:.2f} GB) in {time.time() - t0:.0f}s",  # noqa: T201
          flush=True)


class Engine:
    """One deserialized plan plus an execution context."""

    def __init__(self, plan_path: Path) -> None:
        self.logger = trt.Logger(trt.Logger.ERROR)
        self.engine = trt.Runtime(self.logger).deserialize_cuda_engine(Path(plan_path).read_bytes())
        if self.engine is None:
            raise RuntimeError(f"cannot load {plan_path}")
        self.ctx = self.engine.create_execution_context()
        self.inputs, self.outputs = [], []
        for i in range(self.engine.num_io_tensors):
            name = self.engine.get_tensor_name(i)
            mode = self.engine.get_tensor_mode(name)
            (self.inputs if mode == trt.TensorIOMode.INPUT else self.outputs).append(name)
        self._profile = 0
        self._ranges = [
            {n: self.engine.get_tensor_profile_shape(n, i) for n in self.inputs}
            for i in range(self.engine.num_optimization_profiles)
        ] if self.engine.num_optimization_profiles > 1 else []
        self._shapes: dict[str, tuple[int, ...]] = {}
        self._out: dict[str, torch.Tensor] = {}

    def dtype(self, name: str) -> torch.dtype:
        return _TORCH[self.engine.get_tensor_dtype(name)]

    def __call__(self, **feeds: torch.Tensor) -> dict[str, torch.Tensor]:
        """Run on the current torch stream. Output buffers are reused across calls."""
        changed = False
        held = []
        if self._ranges:
            wanted = next(
                (i for i, r in enumerate(self._ranges)
                 if all(all(lo <= d <= hi for lo, d, hi in
                            zip(r[n][0], feeds[n].shape, r[n][2], strict=True))
                        for n in self.inputs)), None)
            if wanted is None:
                raise RuntimeError("no profile fits " +
                                   str({n: tuple(feeds[n].shape) for n in self.inputs}))
            if wanted != self._profile or not self._shapes:
                stream = torch.cuda.current_stream().cuda_stream
                if not self.ctx.set_optimization_profile_async(wanted, stream):
                    raise RuntimeError(f"cannot select profile {wanted}")
                self._profile = wanted
                self._shapes = {}
                self._out = {}
        for name in self.inputs:
            t = feeds[name]
            if t.dtype != self.dtype(name) or not t.is_contiguous():
                t = t.to(self.dtype(name)).contiguous()
            held.append(t)
            if self._shapes.get(name) != tuple(t.shape):
                if not self.ctx.set_input_shape(name, tuple(t.shape)):
                    raise RuntimeError(f"bad shape for {name}: {tuple(t.shape)}")
                self._shapes[name] = tuple(t.shape)
                changed = True
            self.ctx.set_tensor_address(name, t.data_ptr())
        if changed or not self._out:
            for name in self.outputs:
                shape = tuple(self.ctx.get_tensor_shape(name))
                if name not in self._out or tuple(self._out[name].shape) != shape:
                    self._out[name] = torch.empty(shape, dtype=self.dtype(name), device="cuda")
        for name in self.outputs:
            self.ctx.set_tensor_address(name, self._out[name].data_ptr())
        if not self.ctx.execute_async_v3(torch.cuda.current_stream().cuda_stream):
            raise RuntimeError("engine execution failed")
        return self._out


class NoRepeatNgram:
    """HF ``no_repeat_ngram_size``: ban tokens that would repeat an n-gram."""

    def __init__(self, n: int, prefix: list[int]) -> None:
        self.n = n
        self.seq: list[int] = []
        self.seen: dict[tuple[int, ...], list[int]] = {}
        for t in prefix:
            self.add(t)

    def add(self, token: int) -> None:
        self.seq.append(token)
        if len(self.seq) >= self.n:
            self.seen.setdefault(tuple(self.seq[-self.n:-1]), []).append(token)

    def banned(self) -> list[int]:
        if len(self.seq) + 1 < self.n:
            return []
        return self.seen.get(tuple(self.seq[len(self.seq) - self.n + 1:]), [])


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("onnx", type=Path)
    p.add_argument("plan", type=Path)
    p.add_argument("--dyn", action="append", default=[], help="name:MINxSHAPE:MAXxSHAPE")
    p.add_argument("--fp32", default="", help="comma-separated layer-name substrings")
    p.add_argument("--profile", action="append", default=[],
                   help="one static profile: name=1x2x3,name=4x5 (repeatable)")
    p.add_argument("--opt-min", action="store_true", help="optimise for the minimum shapes")
    a = p.parse_args()
    dyn = {}
    for s in a.dyn:
        name, lo, hi = s.split(":")
        dyn[name] = (tuple(map(int, lo.split("x"))), tuple(map(int, hi.split("x"))))
    build(a.onnx, a.plan, dyn, tuple(x for x in a.fp32.split(",") if x), a.opt_min,
          [{k: tuple(map(int, v.split("x"))) for k, v in (kv.split("=") for kv in s.split(","))}
           for s in a.profile] or None)


if __name__ == "__main__":
    main()
