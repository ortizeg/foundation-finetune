"""Measure TensorRT GPU execution time inside any timed call, without editing the model code.

``install()`` wraps ``IExecutionContext.execute_async_v3`` / ``execute_async_v2`` (CUDA events
on the caller's stream) and ``execute_v2`` (wall clock, it is synchronous). ``harvest()`` returns
and clears the summed milliseconds since the last call; call it after the stream has been
synchronised (``common.latency`` does, outside the timer). Everything that is not inside a
TensorRT execute (pre-/post-processing, tokenisation, torch or ORT ops, copies, Python) stays in
the remainder, so the split is two-way: ``engine_gpu`` against ``host``.
"""

from __future__ import annotations

import time

_pairs: list = []
_sync_ms = 0.0
_installed = False


def install() -> bool:
    global _installed
    if _installed:
        return True
    try:
        import tensorrt as trt
        import torch
    except ImportError:
        return False
    ctx = trt.IExecutionContext

    def wrap_async(orig, handle_index):
        def run(self, *a, **k):
            handle = a[handle_index] if len(a) > handle_index else k["stream_handle"]
            # handle 0 is torch's default stream: ExternalStream(0) does not bracket its kernels
            stream = torch.cuda.current_stream() if handle == 0 else torch.cuda.ExternalStream(handle)
            e0, e1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
            e0.record(stream)
            out = orig(self, *a, **k)
            e1.record(stream)
            _pairs.append((e0, e1))
            return out
        return run

    def wrap_sync(orig):
        def run(self, *a, **k):
            global _sync_ms
            t0 = time.perf_counter()
            out = orig(self, *a, **k)
            _sync_ms += (time.perf_counter() - t0) * 1000.0
            return out
        return run

    for name, make in (("execute_async_v3", lambda o: wrap_async(o, 0)),
                       ("execute_async_v2", lambda o: wrap_async(o, 1)),
                       ("execute_v2", wrap_sync)):
        orig = getattr(ctx, name, None)
        if orig is not None:
            setattr(ctx, name, make(orig))
    _installed = True
    return True


def harvest() -> float:
    """Milliseconds of TensorRT execution since the previous harvest (stream must be idle)."""
    global _sync_ms
    total = _sync_ms
    for e0, e1 in _pairs:
        total += e0.elapsed_time(e1)
    _pairs.clear()
    _sync_ms = 0.0
    return total
