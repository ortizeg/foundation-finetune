"""Bisect where the SAM 3 TensorRT engine diverges, without perturbing its fusions.

    python models/sam3/trt/cut_compare.py model.onnx image.jpg --cut T [--cut T ...] [--fp32] [--ort-cuda]

Marking extra outputs on the full engine changes TensorRT/Myelin's fusion decisions (in the
first attempt it made block 0 correct), so this cuts instead: for each ``--cut`` tensor it
extracts the sub-graph ``images -> T`` (only T as output), builds a TensorRT engine of that
sub-graph alone and compares it with ONNX Runtime (CPU, fp32) on the same input.
``--list PREFIX`` prints the node outputs whose name starts with PREFIX, in graph order.
"""

from __future__ import annotations

import argparse
import time

import numpy as np
import onnx
import tensorrt as trt
import torch
from PIL import Image
from torchvision.transforms import v2


def extract(m: onnx.ModelProto, outs: list[str]) -> onnx.ModelProto:
    prod = {o: n for n in m.graph.node for o in n.output}
    seen, stack = set(), list(outs)
    while stack:
        n = prod.get(stack.pop())
        if n is None or id(n) in seen:
            continue
        seen.add(id(n))
        stack.extend(i for i in n.input if i)
    nodes = [n for n in m.graph.node if id(n) in seen]
    used = {i for n in nodes for i in n.input}
    g = onnx.helper.make_graph(
        nodes, "sub", [x for x in m.graph.input if x.name in used],
        [onnx.helper.make_tensor_value_info(o, onnx.TensorProto.FLOAT, None) for o in outs],
        [i for i in m.graph.initializer if i.name in used])
    sub = onnx.helper.make_model(g, opset_imports=m.opset_import)
    sub.ir_version = m.ir_version
    return sub


def trt_run(blob: bytes, x: np.ndarray, fp32: bool, builder_opt: int | None,
            fp32_match: str | None = None) -> dict[str, np.ndarray]:
    log = trt.Logger(trt.Logger.ERROR)
    b = trt.Builder(log)
    net = b.create_network(0)
    p = trt.OnnxParser(net, log)
    assert p.parse(blob), [str(p.get_error(i)) for i in range(p.num_errors)]
    cfg = b.create_builder_config()
    if not fp32:
        cfg.set_flag(trt.BuilderFlag.FP16)
    if builder_opt is not None:
        cfg.builder_optimization_level = builder_opt
    if fp32_match:  # pin matching layers (ONNX node names) to fp32
        import re
        cfg.set_flag(trt.BuilderFlag.OBEY_PRECISION_CONSTRAINTS)
        k = 0
        for i in range(net.num_layers):
            ly = net.get_layer(i)
            if re.search(fp32_match, ly.name) and ly.get_output(0).dtype in (trt.float32, trt.float16):
                ly.precision = trt.float32
                for j in range(ly.num_outputs):
                    ly.set_output_type(j, trt.float32)
                k += 1
        print(f"pinned {k} layers to fp32", flush=True)  # noqa: T201
    cfg.set_memory_pool_limit(trt.MemoryPoolType.WORKSPACE, 8 << 30)
    ser = b.build_serialized_network(net, cfg)
    assert ser is not None, "build failed"
    eng = trt.Runtime(log).deserialize_cuda_engine(ser)
    ctx = eng.create_execution_context()
    bufs = {}
    for i in range(eng.num_io_tensors):
        n = eng.get_tensor_name(i)
        dt = {trt.float32: torch.float32, trt.float16: torch.float16, trt.int32: torch.int32,
              trt.int64: torch.int64, trt.bool: torch.bool}[eng.get_tensor_dtype(n)]
        bufs[n] = torch.empty(tuple(ctx.get_tensor_shape(n)), dtype=dt, device="cuda")
        ctx.set_tensor_address(n, bufs[n].data_ptr())
    bufs["images"].copy_(torch.from_numpy(x))
    s = torch.cuda.Stream()
    ctx.execute_async_v3(s.cuda_stream)
    s.synchronize()
    return {k: v.float().cpu().numpy() for k, v in bufs.items() if k != "images"}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("onnx")
    ap.add_argument("image", nargs="?")
    ap.add_argument("--cut", action="append", default=[])
    ap.add_argument("--fp32", action="store_true")
    ap.add_argument("--opt", type=int, default=None, help="builder optimization level")
    ap.add_argument("--list", default=None)
    ap.add_argument("--fp32-match", default=None, help="regex of layer names pinned to fp32")
    ap.add_argument("--mark", action="append", default=[], help="extra outputs (break fusions)")
    ap.add_argument("--errmap", action="store_true", help="where the error is, per axis")
    ap.add_argument("--save", default=None, help="save the last sub-graph here")
    a = ap.parse_args()
    m = onnx.load(a.onnx)
    if a.list is not None:
        for n in m.graph.node:
            if n.name.startswith(a.list) or any(o.startswith(a.list) for o in n.output):
                print(n.op_type, n.name, list(n.output), [i for i in n.input][:3])  # noqa: T201
        return
    tf = v2.Compose([v2.ToDtype(torch.uint8, scale=True), v2.Resize(size=(1008, 1008)),
                     v2.ToDtype(torch.float32, scale=True), v2.Normalize(mean=[0.5] * 3, std=[0.5] * 3)])
    x = tf(v2.functional.to_image(Image.open(a.image).convert("RGB"))).unsqueeze(0).numpy()
    import onnxruntime as ort

    for cut in a.cut:
        sub = extract(m, [cut])
        for t in a.mark:
            sub.graph.output.append(onnx.helper.make_tensor_value_info(t, onnx.TensorProto.FLOAT, None))
        blob = sub.SerializeToString()
        if a.save:
            onnx.save(sub, a.save)
        ref = ort.InferenceSession(blob, providers=["CPUExecutionProvider"]).run([cut], {"images": x})[0]
        t0 = time.time()
        out = trt_run(blob, x, a.fp32, a.opt, a.fp32_match)[cut]
        r, t = ref.astype(np.float64), out.astype(np.float64)
        rel = np.abs(t - r).max() / (np.abs(r).max() + 1e-9)
        print(f"{'fp32' if a.fp32 else 'fp16'} opt={a.opt} pin={a.fp32_match} mark={len(a.mark)} nodes={len(sub.graph.node)} {cut}: "  # noqa: T201
              f"ref max|x| {np.abs(r).max():.2f} trt max|x| {np.abs(t).max():.2f} rel err {rel:.3e} "
              f"({time.time() - t0:.0f}s)", flush=True)
        if a.errmap:
            e = np.abs(t - r)
            print("  shape", r.shape, "frac elems err>0.1*max", float((e > 0.1 * np.abs(r).max()).mean()))  # noqa: T201
            for ax in range(r.ndim):
                red = tuple(i for i in range(r.ndim) if i != ax)
                m_ = e.max(axis=red)
                bad = np.where(m_ > 0.1 * np.abs(r).max())[0]
                print(f"  axis {ax} (n={r.shape[ax]}): bad idx {bad[:12].tolist()}{'...' if len(bad) > 12 else ''} "  # noqa: T201
                      f"n_bad {len(bad)}", flush=True)


if __name__ == "__main__":
    main()
