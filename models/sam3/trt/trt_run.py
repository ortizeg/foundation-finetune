"""Build, time and score the SAM 3 TensorRT fp16 engine on a T4.

    python models/sam3/trt/trt_run.py --onnx sam3_full.onnx --tag fp16 --outdir /workspace/t4 \
        [--fp32-norm] [--data-root /workspace/data/merged5]

1. Build an fp16 engine (TensorRT 10.3 pip wheel, static 1x3x1008x1008). ``--fp32-norm`` pins
   LayerNorm / Softmax (and their reductions) to fp32 with OBEY_PRECISION_CONSTRAINTS.
2. GPU compute: common/trt_time.py ``time_engine`` (device-resident IO, CUDA events,
   200 warm-up + 1000 iters, two same-config runs).
3. End to end: common/latency.py protocol (PIL in -> GPU resize/normalise -> engine ->
   conf filter, x (W, H, W, H) -> boxes out; 94 test images, 10 warm-up, 3 passes, 2 runs).
4. Valid dump (conf 0.01, top 300) in the standard format for common/score.sh. Test is
   only timed, never scored.
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path

import numpy as np
import tensorrt as trt
import torch
from PIL import Image
from torchvision.transforms import v2

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path.insert(0, str(ROOT))
from common.latency import time_predictor  # noqa: E402
from common.trt_time import time_engine  # noqa: E402

RES = 1008
LOGGER = trt.Logger(trt.Logger.WARNING)


def build(onnx: Path, fp32_norm: bool, mark: str | None = None) -> bytes:
    builder = trt.Builder(LOGGER)
    net = builder.create_network(0)
    parser = trt.OnnxParser(net, LOGGER)
    if not parser.parse_from_file(str(onnx)):  # external-data aware
        raise RuntimeError("; ".join(str(parser.get_error(i)) for i in range(parser.num_errors)))
    if mark:  # materialise these tensors as extra (fp16) engine outputs to break a bad fusion
        import re
        names = [net.get_layer(i).get_output(0) for i in range(net.num_layers)
                 if re.search(mark, net.get_layer(i).get_output(0).name)]
        for t in names:
            net.mark_output(t)
            t.dtype = trt.float16
        logging.info(f"marked {len(names)} tensors as outputs ({mark})")
    cfg = builder.create_builder_config()
    cfg.set_flag(trt.BuilderFlag.FP16)
    cfg.set_memory_pool_limit(trt.MemoryPoolType.WORKSPACE, 8 << 30)
    if fp32_norm:
        cfg.set_flag(trt.BuilderFlag.OBEY_PRECISION_CONSTRAINTS)
        n = 0
        for i in range(net.num_layers):
            ly = net.get_layer(i)
            if ly.type in (trt.LayerType.NORMALIZATION, trt.LayerType.SOFTMAX) or \
                    (ly.type == trt.LayerType.REDUCE and ("norm" in ly.name.lower() or "LayerNorm" in ly.name)):
                ly.precision = trt.float32
                for j in range(ly.num_outputs):
                    ly.set_output_type(j, trt.float32)
                n += 1
        logging.info(f"pinned {n} norm/softmax layers to fp32")
    prof = builder.create_optimization_profile()
    inp = net.get_input(0)
    prof.set_shape(inp.name, (1, 3, RES, RES), (1, 3, RES, RES), (1, 3, RES, RES))
    cfg.add_optimization_profile(prof)
    blob = builder.build_serialized_network(net, cfg)
    if blob is None:
        raise RuntimeError("engine build failed")
    return bytes(blob)


class TrtSam3:
    def __init__(self, engine: trt.ICudaEngine):
        self.ctx = engine.create_execution_context()
        self.bufs = {}
        for i in range(engine.num_io_tensors):
            name = engine.get_tensor_name(i)
            dt = {trt.float32: torch.float32, trt.float16: torch.float16,
                  trt.int32: torch.int32, trt.int64: torch.int64}[engine.get_tensor_dtype(name)]
            t = torch.empty(tuple(engine.get_tensor_shape(name)), dtype=dt, device="cuda")
            self.bufs[name] = t
            self.ctx.set_tensor_address(name, t.data_ptr())
        self.stream = torch.cuda.Stream()
        self.tf = v2.Compose([v2.ToDtype(torch.uint8, scale=True), v2.Resize(size=(RES, RES)),
                              v2.ToDtype(torch.float32, scale=True),
                              v2.Normalize(mean=[0.5] * 3, std=[0.5] * 3)])

    @torch.inference_mode()
    def __call__(self, image: Image.Image, conf: float = 0.01) -> list[dict]:
        w, h = image.size
        with torch.cuda.stream(self.stream):
            x = self.tf(v2.functional.to_image(image).to("cuda", non_blocking=True))
            self.bufs["images"].copy_(x.unsqueeze(0))
            self.ctx.execute_async_v3(self.stream.cuda_stream)
            s, lab, b = self.bufs["scores"].float(), self.bufs["labels"], self.bufs["boxes"].float()
            keep = s >= conf
            b = b[keep] * torch.tensor([w, h, w, h], device="cuda")
            s, lab = s[keep].cpu(), lab[keep].cpu()
            b = b.cpu()
        self.stream.synchronize()
        return [{"bbox_xyxy": [round(float(v), 2) for v in bb.tolist()], "class_id": int(c),
                 "confidence": round(float(sc), 5)} for bb, c, sc in zip(b, lab, s)]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--onnx", type=Path, required=True)
    ap.add_argument("--tag", required=True)
    ap.add_argument("--outdir", type=Path, required=True)
    ap.add_argument("--fp32-norm", action="store_true")
    ap.add_argument("--data-root", type=Path, default=Path("/workspace/data/merged5"))
    ap.add_argument("--skip-e2e", action="store_true")
    ap.add_argument("--mark", default=None, help="regex: mark matching tensors as extra outputs")
    ap.add_argument("--probe-only", action="store_true", help="build + top-10 on one valid image")
    ap.add_argument("--build-only", action="store_true")
    a = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    a.outdir.mkdir(parents=True, exist_ok=True)
    eng_path = a.outdir / f"sam3_{a.tag}.engine"
    if eng_path.exists():
        blob = eng_path.read_bytes()
    else:
        import time
        t0 = time.time()
        blob = build(a.onnx, a.fp32_norm, a.mark)
        eng_path.write_bytes(blob)
        logging.info(f"built {eng_path} in {time.time() - t0:.0f}s ({len(blob) / 2**20:.0f} MiB)")
    if a.build_only:
        return
    engine = trt.Runtime(LOGGER).deserialize_cuda_engine(blob)
    if a.probe_only:
        split = a.data_root / "valid"
        name = sorted(json.loads((split / "_annotations.coco.json").read_text())["images"],
                      key=lambda d: d["file_name"])[0]["file_name"]
        dets = TrtSam3(engine)(Image.open(split / name).convert("RGB"), conf=0.0)
        top = sorted(dets, key=lambda d: -d["confidence"])[:10]
        logging.info(f"probe {name[:30]} top10 {[d['confidence'] for d in top]} "
                     f"labels {[d['class_id'] for d in top]} n>=0.25 {sum(d['confidence'] >= 0.25 for d in dets)}")
        return

    shapes = {"images": (1, 3, RES, RES)}
    gpu = [time_engine(engine, shapes, {}, warmup=50, iters=300) for _ in range(2)]
    logging.info(f"gpu compute: {gpu}")
    res = {"tag": a.tag, "trt_version": trt.__version__, "fp32_norm": a.fp32_norm,
           "gpu": torch.cuda.get_device_name(0), "gpu_compute_runs": gpu}
    (a.outdir / f"trt_{a.tag}.json").write_text(json.dumps(res, indent=2))

    model = TrtSam3(engine)
    split = a.data_root / "valid"
    coco = json.loads((split / "_annotations.coco.json").read_text())
    dump = {}
    for im in sorted(coco["images"], key=lambda d: d["file_name"]):
        dump[im["file_name"]] = model(Image.open(split / im["file_name"]).convert("RGB"), conf=0.01)
    (a.outdir / f"valid_{a.tag}.json").write_text(json.dumps(dump))
    logging.info(f"valid dump: {len(dump)} images, {sum(map(len, dump.values()))} boxes")

    if not a.skip_e2e:
        res["e2e"] = time_predictor(lambda im, conf: model(im, conf), a.data_root / "test",
                                    model_name=f"SAM 3 (full) TensorRT {a.tag}", dtype=f"TRT {a.tag}",
                                    notes="TensorRT engine; PIL -> GPU resize/normalise -> engine -> filter")
        res["e2e"]["protocol"]["runtime"] = f"TensorRT {trt.__version__} {a.tag}"
    (a.outdir / f"trt_{a.tag}.json").write_text(json.dumps(res, indent=2))
    print(json.dumps(res)[:2000])  # noqa: T201


if __name__ == "__main__":
    main()
