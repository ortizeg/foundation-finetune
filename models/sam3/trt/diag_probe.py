"""(PROBE_FP32=1 builds without the FP16 flag.) Find where the TensorRT fp16 engine diverges: expose intermediate tensors and compare to ORT fp32.

    python models/sam3/trt/diag_probe.py model.onnx image.jpg probes.onnx tensor_name [tensor_name ...]

Prints, per probe: max |x| in fp32 (fp16 overflows above 65504), and the TRT-fp16 relative error.
"""

from __future__ import annotations

import sys

import numpy as np
import onnx
import tensorrt as trt
import torch
from PIL import Image
from torchvision.transforms import v2

src, img, dst, names = sys.argv[1], sys.argv[2], sys.argv[3], sys.argv[4:]
m = onnx.load(src)
for n in names:
    m.graph.output.append(onnx.helper.make_tensor_value_info(n, onnx.TensorProto.FLOAT, None))
onnx.save(m, dst)
del m
tf = v2.Compose([v2.ToDtype(torch.uint8, scale=True), v2.Resize(size=(1008, 1008)),
                 v2.ToDtype(torch.float32, scale=True), v2.Normalize(mean=[0.5] * 3, std=[0.5] * 3)])
x = tf(v2.functional.to_image(Image.open(img).convert("RGB"))).unsqueeze(0).numpy()

import onnxruntime as ort  # noqa: E402

ref = dict(zip(names, ort.InferenceSession(dst, providers=["CPUExecutionProvider"]).run(names, {"images": x})))

log = trt.Logger(trt.Logger.WARNING)
b = trt.Builder(log)
net = b.create_network(0)
p = trt.OnnxParser(net, log)
assert p.parse_from_file(dst)
cfg = b.create_builder_config()
import os
if os.environ.get("PROBE_FP32") != "1":
    cfg.set_flag(trt.BuilderFlag.FP16)
cfg.set_memory_pool_limit(trt.MemoryPoolType.WORKSPACE, 8 << 30)
eng = trt.Runtime(log).deserialize_cuda_engine(b.build_serialized_network(net, cfg))
ctx = eng.create_execution_context()
bufs = {}
for i in range(eng.num_io_tensors):
    n = eng.get_tensor_name(i)
    dt = {trt.float32: torch.float32, trt.float16: torch.float16, trt.int32: torch.int32}[eng.get_tensor_dtype(n)]
    bufs[n] = torch.empty(tuple(ctx.get_tensor_shape(n)), dtype=dt, device="cuda")
    ctx.set_tensor_address(n, bufs[n].data_ptr())
bufs["images"].copy_(torch.from_numpy(x))
ctx.execute_async_v3(torch.cuda.current_stream().cuda_stream)
torch.cuda.synchronize()
for n in names:
    r, t = ref[n].astype(np.float64), bufs[n].float().cpu().numpy().astype(np.float64)
    rel = np.abs(t - r).max() / (np.abs(r).max() + 1e-9)
    print(f"{n}: fp32 max|x| {np.abs(r).max():.1f}  trt max|x| {np.abs(t).max():.1f}  "  # noqa: T201
          f"rel err {rel:.3e}  nan {int(np.isnan(t).sum())}")
