"""Run an exported SAM 3 ONNX on one valid image with ONNX Runtime (CPU) and print the top scores.

    python models/sam3/trt/diag_ort.py model.onnx image.jpg [engine ...]

Separates graph errors from TensorRT precision errors: the ORT fp32 output should match the
PyTorch predictor; then each given TensorRT engine is run on the same input.
"""

from __future__ import annotations

import sys

import numpy as np
import torch
from PIL import Image
from torchvision.transforms import v2

RES = 1008
tf = v2.Compose([v2.ToDtype(torch.uint8, scale=True), v2.Resize(size=(RES, RES)),
                 v2.ToDtype(torch.float32, scale=True), v2.Normalize(mean=[0.5] * 3, std=[0.5] * 3)])
x = tf(v2.functional.to_image(Image.open(sys.argv[2]).convert("RGB"))).unsqueeze(0).numpy()

if sys.argv[1] != "-":
    import onnxruntime as ort
    so = ort.SessionOptions()
    s = ort.InferenceSession(sys.argv[1], so, providers=["CPUExecutionProvider"])
    sc, lab, bx = s.run(None, {"images": x})
    print("ORT  top10", np.round(sc[:10], 4), lab[:10], "n>=0.25", int((sc >= 0.25).sum()))  # noqa: T201
for eng in sys.argv[3:]:
    import tensorrt as trt
    e = trt.Runtime(trt.Logger(trt.Logger.WARNING)).deserialize_cuda_engine(open(eng, "rb").read())
    ctx = e.create_execution_context()
    bufs = {}
    for i in range(e.num_io_tensors):
        n = e.get_tensor_name(i)
        dt = {trt.float32: torch.float32, trt.float16: torch.float16, trt.int32: torch.int32}[e.get_tensor_dtype(n)]
        bufs[n] = torch.empty(tuple(e.get_tensor_shape(n)), dtype=dt, device="cuda")
        ctx.set_tensor_address(n, bufs[n].data_ptr())
    bufs["images"].copy_(torch.from_numpy(x))
    ctx.execute_async_v3(torch.cuda.current_stream().cuda_stream)
    torch.cuda.synchronize()
    sc = bufs["scores"].float().cpu().numpy()
    print(eng, "top10", np.round(sc[:10], 4), bufs["labels"][:10].tolist(),  # noqa: T201
          "n>=0.25", int((sc >= 0.25).sum()), "nan", int(np.isnan(sc).sum()))
