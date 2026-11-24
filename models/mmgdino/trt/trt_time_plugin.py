"""common/trt_time.py with libnvinfer_plugin's creators registered first, so the ONNX parser can map
trt::MultiscaleDeformableAttnPlugin_TRT nodes (deploy.py msda="plugin") onto the fused kernel.
Same CLI, same build (fp16, static shapes) and timing as common/trt_time.py.

    python trt_time_plugin.py /workspace/trt/mmgdino_msda.onnx --shape pixel_values:1x3x800x1422 --out t.json
"""

from __future__ import annotations

import sys
from pathlib import Path

import tensorrt as trt

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
from common import trt_time  # noqa: E402

if __name__ == "__main__":
    assert trt.init_libnvinfer_plugins(trt.Logger(trt.Logger.WARNING), "")
    trt_time.main()
