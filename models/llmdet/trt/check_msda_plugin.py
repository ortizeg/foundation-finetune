"""Check TensorRT's MultiscaleDeformableAttnPlugin_TRT against HF's grid_sample MSDA.

  python models/llmdet/trt/check_msda_plugin.py

Exports a one-op graph through export_onnx._MSDAPlugin (the same path the full export
uses), builds fp32 and fp16 engines, and compares with the PyTorch reference.
"""

from __future__ import annotations

import sys
from pathlib import Path

import tensorrt as trt
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import export_onnx as ex  # noqa: E402
from transformers.models.mm_grounding_dino import modeling_mm_grounding_dino as mod  # noqa: E402

SS = [(24, 40), (12, 20), (6, 10)]
B, H, D, Q, P = 1, 8, 32, 50, 4


class One(torch.nn.Module):
    def forward(self, value, loc, w):
        return mod.MultiScaleDeformableAttention()(value, None, SS, None, loc, w, 64)


def main() -> None:
    torch.manual_seed(0)
    ref_fwd = mod.MultiScaleDeformableAttention.forward
    s = sum(h * w for h, w in SS)
    value = torch.randn(B, s, H, D)
    loc = torch.rand(B, Q, H, len(SS), P, 2)
    w = torch.softmax(torch.randn(B, Q, H, len(SS) * P), -1).view(B, Q, H, len(SS), P)
    ref = ref_fwd(mod.MultiScaleDeformableAttention(), value, torch.tensor(SS), SS, None, loc,
                  w, 64)
    ex._use_msda_plugin(mod, SS)
    onnx = Path("/tmp/msda_one.onnx")
    torch.onnx.export(One(), (value, loc, w), str(onnx), opset_version=17,
                      input_names=["value", "loc", "w"], output_names=["out"])
    logger = trt.Logger(trt.Logger.WARNING)
    trt.init_libnvinfer_plugins(logger, "")
    for fp16 in (False, True):
        b = trt.Builder(logger)
        n = b.create_network(0)
        p = trt.OnnxParser(n, logger)
        assert p.parse(onnx.read_bytes()), [str(p.get_error(i)) for i in range(p.num_errors)]
        c = b.create_builder_config()
        if fp16:
            c.set_flag(trt.BuilderFlag.FP16)
        eng = trt.Runtime(logger).deserialize_cuda_engine(b.build_serialized_network(n, c))
        ctx = eng.create_execution_context()
        ins = {"value": value.cuda(), "loc": loc.cuda(), "w": w.cuda()}
        out = torch.zeros(tuple(eng.get_tensor_shape("out")), device="cuda")
        for k, t in ins.items():
            ctx.set_tensor_address(k, t.data_ptr())
        ctx.set_tensor_address("out", out.data_ptr())
        ctx.execute_async_v3(torch.cuda.current_stream().cuda_stream)
        torch.cuda.synchronize()
        print(f"fp16={fp16} out {tuple(out.shape)} max|d| "
              f"{float((out.cpu().reshape(ref.shape) - ref).abs().max()):.2e} "
              f"(ref max {float(ref.abs().max()):.2f})")


if __name__ == "__main__":
    main()
