"""Build a TensorRT engine from the deploy ONNX, dump `valid` predictions with it, and time the
end-to-end path (PIL in -> resize/normalise -> engine -> boxes out) on the 94 test images with
common/latency.py's protocol. GPU-compute timing is done separately by common/trt_time.py.

    python trt_eval.py /workspace/trt/mmgdino.onnx --engine /workspace/trt/fp16.engine \
        --valid-out /workspace/trt/trt_fp16_valid.json --e2e-out /workspace/trt/e2e_fp16.json \
        [--fp32-layers norm,softmax] [--fp32]
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import tensorrt as trt
import torch
from PIL import Image

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(HERE.parent.parent.parent))
from common.latency import time_predictor  # noqa: E402
from mmgd import to_tensor  # noqa: E402

sys.path.insert(0, str(HERE))
from deploy import MAX_SIZE, SHORT, H, W  # noqa: E402

DATA = Path("/workspace/data/merged5")
_FP32_KINDS = {
    "norm": {trt.LayerType.NORMALIZATION},
    "softmax": {trt.LayerType.SOFTMAX},
    "reduce": {trt.LayerType.REDUCE},
    "plugin": {trt.LayerType.PLUGIN_V2, *([trt.LayerType.PLUGIN_V3] if hasattr(trt.LayerType, "PLUGIN_V3") else [])},
}
# Register libnvinfer_plugin creators (MultiscaleDeformableAttnPlugin_TRT for --msda plugin exports).
trt.init_libnvinfer_plugins(trt.Logger(trt.Logger.WARNING), "")


def build(onnx_path: Path, fp16: bool, fp32_kinds: set) -> bytes:
    logger = trt.Logger(trt.Logger.WARNING)
    builder = trt.Builder(logger)
    network = builder.create_network(0)
    parser = trt.OnnxParser(network, logger)
    if not parser.parse_from_file(str(onnx_path)):
        raise RuntimeError("; ".join(str(parser.get_error(i)) for i in range(parser.num_errors)))
    config = builder.create_builder_config()
    if fp16:
        config.set_flag(trt.BuilderFlag.FP16)
    n_forced = 0
    if fp32_kinds:
        config.set_flag(trt.BuilderFlag.OBEY_PRECISION_CONSTRAINTS)
        for i in range(network.num_layers):
            ly = network.get_layer(i)
            if ly.type in fp32_kinds:
                ly.precision = trt.float32
                for j in range(ly.num_outputs):
                    ly.set_output_type(j, trt.float32)
                n_forced += 1
    print(f"layers={network.num_layers} forced_fp32={n_forced}")  # noqa: T201
    profile = builder.create_optimization_profile()
    for i in range(network.num_inputs):
        inp = network.get_input(i)
        profile.set_shape(inp.name, tuple(inp.shape), tuple(inp.shape), tuple(inp.shape))
    config.add_optimization_profile(profile)
    t0 = time.time()
    blob = builder.build_serialized_network(network, config)
    if blob is None:
        raise RuntimeError("engine build failed")
    print(f"built in {time.time() - t0:.0f}s")  # noqa: T201
    return bytes(blob)


class Engine:
    def __init__(self, blob: bytes) -> None:
        self.engine = trt.Runtime(trt.Logger(trt.Logger.WARNING)).deserialize_cuda_engine(blob)
        self.ctx = self.engine.create_execution_context()
        self.bufs = {}
        for i in range(self.engine.num_io_tensors):
            n = self.engine.get_tensor_name(i)
            dt = {trt.float32: torch.float32, trt.float16: torch.float16, trt.int64: torch.int64,
                  trt.int32: torch.int32}[self.engine.get_tensor_dtype(n)]
            t = torch.empty(tuple(self.engine.get_tensor_shape(n)), dtype=dt, device="cuda")
            self.bufs[n] = t
            self.ctx.set_tensor_address(n, t.data_ptr())
        self.stream = torch.cuda.Stream()

    def __call__(self, px: torch.Tensor):
        self.bufs["pixel_values"].copy_(px)
        torch.cuda.current_stream().synchronize()
        self.ctx.execute_async_v3(self.stream.cuda_stream)
        self.stream.synchronize()
        return self.bufs["boxes"], self.bufs["scores"], self.bufs["labels"]


def run(eng: Engine, img: Image.Image, thr: float) -> list[dict]:
    px = to_tensor(img, SHORT, MAX_SIZE).unsqueeze(0).to("cuda", non_blocking=False)
    boxes, scores, labels = eng(px)
    w, h = img.size
    keep = scores[0] >= thr
    b = boxes[0][keep].float() * torch.tensor([w, h, w, h], device="cuda")
    s, c = scores[0][keep].float(), labels[0][keep]
    torch.cuda.synchronize()
    return [{"bbox_xyxy": [round(v, 2) for v in bb], "class_id": int(cc), "confidence": round(float(ss), 5)}
            for bb, cc, ss in zip(b.tolist(), c.tolist(), s.tolist())]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("onnx", type=Path)
    ap.add_argument("--engine", type=Path, required=True)
    ap.add_argument("--fp32", action="store_true", help="no FP16 flag (fp32/tf32 engine)")
    ap.add_argument("--fp32-layers", default="", help="comma list of: norm,softmax,reduce,plugin")
    ap.add_argument("--valid-out", type=Path, required=True)
    ap.add_argument("--e2e-out", type=Path)
    ap.add_argument("--name", default="MM-Grounding-DINO Swin-B (peft), TensorRT fp16")
    a = ap.parse_args()

    if a.engine.exists():
        blob = a.engine.read_bytes()
    else:
        kinds = set().union(*[_FP32_KINDS[k] for k in a.fp32_layers.split(",") if k])
        blob = build(a.onnx, not a.fp32, kinds)
        a.engine.write_bytes(blob)
    eng = Engine(blob)

    coco = json.loads((DATA / "valid" / "_annotations.coco.json").read_text())
    dump = {}
    for im in coco["images"]:
        dump[im["file_name"]] = run(eng, Image.open(DATA / "valid" / im["file_name"]).convert("RGB"), 0.01)
    a.valid_out.write_text(json.dumps(dump))
    print(f"wrote {a.valid_out}: {sum(len(v) for v in dump.values())} boxes")  # noqa: T201

    if a.e2e_out:
        res = time_predictor(lambda img, conf: run(eng, img, conf), DATA / "test", model_name=a.name,
                             dtype="fp16" if not a.fp32 else "fp32",
                             notes=f"TensorRT 10.3 engine (pip tensorrt-cu12), static 1x3x{H}x{W}; "
                                   "PIL resize + normalise on CPU, H2D copy, engine (backbone..decode, "
                                   "top-300), x(W,H) + conf filter on GPU, D2H.")
        res["protocol"]["runtime"] = f"TensorRT {trt.__version__}"
        a.e2e_out.write_text(json.dumps(res, indent=2))
        print(json.dumps({k: res[k] for k in ("reported_median_ms", "reported_p90_ms", "stable_within_10pct")}))  # noqa: T201


if __name__ == "__main__":
    main()
