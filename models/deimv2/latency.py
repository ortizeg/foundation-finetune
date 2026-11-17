"""T4 latency of a DEIMv2 checkpoint under common/latency.py (native PyTorch fp16).

    python latency.py --cfg <cfg.yml> --ckpt <best.pth> --name "DEIMv2-M (peft)" --out latency_t4.json
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))  # repo root for common/

from common.latency import time_predictor  # noqa: E402
from predict import build, make_predict_fn  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--upstream", default="/workspace/DEIMv2")
    ap.add_argument("--cfg", required=True)
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--test-dir", default="/workspace/data/merged5/test")
    ap.add_argument("--name", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--fp32", action="store_true")
    args = ap.parse_args()
    model, tf = build(args.upstream, args.cfg, args.ckpt, "cuda")
    # model.half() breaks upstream's DINOv3 RoPE (sin/cos stay fp32 -> SDPA dtype mismatch),
    # so fp16 here is CUDA autocast over the fp32 module (matmuls/convs/attention in fp16).
    import torch  # noqa: PLC0415
    base = make_predict_fn(model, tf, "cuda", half=False)
    if args.fp32:
        predict = base
    else:
        def predict(im, conf):  # noqa: ANN001, ANN202
            with torch.autocast("cuda", dtype=torch.float16):
                return base(im, conf)
    res = time_predictor(predict, Path(args.test_dir), model_name=args.name,
                         dtype="fp32" if args.fp32 else "fp16",
                         notes="DEIMv2 deploy-mode model + postprocessor, fp16 via torch.autocast (model.half() breaks DINOv3 RoPE); "
                               "PIL -> Resize 640 -> normalize -> forward -> top-300 -> conf filter")
    Path(args.out).write_text(json.dumps(res, indent=2))
    print(json.dumps({k: res[k] for k in ("reported_median_ms", "stable_within_10pct")}))


if __name__ == "__main__":
    main()
