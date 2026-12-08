"""T4 end-to-end latency protocol shared by every fine-tuned model.

Mirrors object-detection-eval's ``run_latency.py`` protocol so the numbers sit
next to the published detector table: batch 1, the 94 test images, a warmup
phase, several timed passes, a deployment-realistic conf=0.25, and the FULL
path from an RGB ``PIL.Image`` in to merged5 boxes in original pixels out
(preprocess -> forward -> decode/NMS/parse -> boxes). Generation for the VLMs
is part of that path.

Differences from the detector table, which the report must state: these run in
native PyTorch (fp16 unless the model needs otherwise), not ONNX/TensorRT.

The protocol does a same-config rerun (``runs=2``) by default, because a
noisy-neighbour cloud box contaminated a past latency sweep in this project;
both runs are recorded, and the report uses run 2 only if the two agree within
10%.

Usage from a model's ``latency.py``::

    from common.latency import time_predictor
    result = time_predictor(predict_fn, test_dir, model_name="Florence-2-large (LoRA)",
                            dtype="fp16", notes="...")
    Path("latency_t4.json").write_text(json.dumps(result, indent=2))

``predict_fn(image: PIL.Image.Image, conf: float) -> list[dict]`` must return
``[{"bbox_xyxy": [...], "class_id": int, "confidence": float}]`` and must
synchronise the GPU before returning (``torch.cuda.synchronize()``).
"""

from __future__ import annotations

import os
import platform
import statistics
import subprocess
import time
from collections.abc import Callable
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from PIL import Image

PredictFn = Callable[[Image.Image, float], list[dict[str, Any]]]


def _environment(dtype: str) -> dict[str, Any]:
    env: dict[str, Any] = {"python": platform.python_version(), "dtype": dtype}
    try:
        import torch

        env["torch"] = torch.__version__
        env["cuda"] = torch.version.cuda
        env["gpu"] = torch.cuda.get_device_name(0) if torch.cuda.is_available() else None
    except ImportError:
        pass
    try:
        env["nvidia_smi"] = subprocess.run(
            ["nvidia-smi", "--query-gpu=name,driver_version,memory.total,clocks.max.sm",
             "--format=csv,noheader"],
            capture_output=True, text=True, check=False,
        ).stdout.strip()
    except FileNotFoundError:
        env["nvidia_smi"] = None
    return env


def _stages_enabled() -> bool:
    """TensorRT GPU-time capture (common/trt_stages.py); FFM_STAGES=0 turns it off."""
    if os.environ.get("FFM_STAGES", "1") == "0":
        return False
    try:
        from common import trt_stages
    except ImportError:
        return False
    return trt_stages.install()


def _one_run(predict: PredictFn, images: list[Image.Image], conf: float,
             warmup: int, passes: int, stages: bool = False) -> dict[str, Any]:
    if stages:
        from common.trt_stages import harvest
    for im in images[:warmup]:
        predict(im, conf)
    if stages:
        harvest()
    times_ms: list[float] = []
    engine_ms: list[float] = []
    for _ in range(passes):
        for im in images:
            t0 = time.perf_counter()
            predict(im, conf)
            times_ms.append((time.perf_counter() - t0) * 1000.0)
            if stages:  # after the timer; the predict contract already synchronised the GPU
                engine_ms.append(harvest())
    out_stages = None
    if stages and engine_ms and any(engine_ms):
        host = [t - e for t, e in zip(times_ms, engine_ms, strict=True)]
        out_stages = {"engine_gpu_mean_ms": statistics.fmean(engine_ms),
                      "engine_gpu_median_ms": statistics.median(engine_ms),
                      "host_mean_ms": statistics.fmean(host),
                      "host_median_ms": statistics.median(host),
                      "definition": "engine_gpu = TensorRT execute only (CUDA events); host = "
                                    "total minus that: pre/post-processing, copies, tokenisation, "
                                    "torch/ORT ops outside TensorRT, Python"}
    times_ms.sort()
    return {
        "median_ms": statistics.median(times_ms),
        "p90_ms": times_ms[int(0.9 * (len(times_ms) - 1))],
        "mean_ms": statistics.fmean(times_ms),
        "n": len(times_ms),
        **({"stages": out_stages} if out_stages else {}),
    }


def time_predictor(predict: PredictFn, test_dir: Path, *, model_name: str, dtype: str,
                   conf: float = 0.25, warmup: int = 10, passes: int = 3, runs: int = 2,
                   notes: str = "") -> dict[str, Any]:
    """Time ``predict`` over the test split; return a JSON-ready result dict."""
    paths = sorted(p for p in Path(test_dir).iterdir() if p.suffix.lower() in {".jpg", ".png"})
    images = [Image.open(p).convert("RGB") for p in paths]  # decode outside the timer
    stages = _stages_enabled()
    run_results = [_one_run(predict, images, conf, warmup, passes, stages) for _ in range(runs)]
    medians = [r["median_ms"] for r in run_results]
    stable = (max(medians) - min(medians)) / min(medians) <= 0.10
    return {
        "model": model_name,
        "protocol": {"batch": 1, "conf": conf, "warmup_images": warmup, "passes": passes,
                     "images": len(images), "path": "PIL RGB in -> merged5 boxes out",
                     "runtime": "native PyTorch"},
        "runs": run_results,
        "stable_within_10pct": stable,
        "reported_median_ms": run_results[-1]["median_ms"],
        "reported_p90_ms": run_results[-1]["p90_ms"],
        "reported_stages": run_results[-1].get("stages"),
        "environment": _environment(dtype),
        "measured_at": datetime.now(UTC).isoformat(),
        "notes": notes,
    }
