"""Upstream tools/deployment/export_onnx.py, plus two changes for a TensorRT-parsable DEIMv2-L graph.

1. The dummy batch is 1, not 32. The batch-32 CPU trace was OOM-killed on the T4 host.
2. Each DINOv3 RopePositionEmbedding is frozen to its eval-mode (sin, cos) at the fixed 640x640
   input (a 40x40 patch grid). Traced as-is, the ViT-S rope's ``max(H, W)`` becomes an ONNX ``If``
   whose branches have different shapes. TRT 10.3 rejects it, and onnxsim cannot fold it. The values
   are identical in eval at 640x640, so the engine computes the same function.

    cd /workspace/DEIMv2 && python3 /workspace/ffm/models/deimv2/export_onnx_fixedrope.py -c <cfg> -r <pth> -o <onnx>
"""

from __future__ import annotations

import argparse
import sys

import torch
from torch import nn

sys.path.insert(0, "/workspace/DEIMv2")
from engine.core import YAMLConfig  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("-c", "--config", required=True)
    ap.add_argument("-r", "--resume", required=True)
    ap.add_argument("-o", "--out", required=True)
    a = ap.parse_args()
    cfg = YAMLConfig(a.config, resume=a.resume)
    ck = torch.load(a.resume, map_location="cpu")
    cfg.model.load_state_dict(ck["ema"]["module"] if "ema" in ck else ck["model"])

    class Model(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.model = cfg.model.deploy()
            self.postprocessor = cfg.postprocessor.deploy()

        def forward(self, images, orig_target_sizes):  # noqa: ANN001, ANN201
            return self.postprocessor(self.model(images), orig_target_sizes)

    model = Model().eval()
    h, w = cfg.yaml_cfg["eval_spatial_size"]
    n = 0
    for mod in model.modules():
        if type(mod).__name__ == "RopePositionEmbedding":
            with torch.no_grad():
                sin, cos = mod(H=h // 16, W=w // 16)
            mod.register_buffer("_fixed_sin", sin.clone(), persistent=False)
            mod.register_buffer("_fixed_cos", cos.clone(), persistent=False)
            mod.forward = (lambda m: (lambda *args, **kw: (m._fixed_sin, m._fixed_cos)))(mod)
            n += 1
    print(f"froze {n} rope modules at {h // 16}x{w // 16}")
    data, size = torch.rand(1, 3, h, w), torch.tensor([[w, h]])
    with torch.no_grad():
        _ = model(data, size)
    torch.onnx.export(model, (data, size), a.out, input_names=["images", "orig_target_sizes"],
                      output_names=["labels", "boxes", "scores"],
                      dynamic_axes={"images": {0: "N"}, "orig_target_sizes": {0: "N"}},
                      opset_version=17, do_constant_folding=True)
    import onnx  # noqa: PLC0415
    import onnxsim  # noqa: PLC0415

    m, ok = onnxsim.simplify(a.out, test_input_shapes={"images": data.shape, "orig_target_sizes": size.shape})
    onnx.save(m, a.out)
    print(f"exported {a.out}, simplify {ok}")


if __name__ == "__main__":
    main()
