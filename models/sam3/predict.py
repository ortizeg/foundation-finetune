"""Write a protocol dump for one split.

    python models/sam3/predict.py --split valid --out /workspace/out/zeroshot/valid.json
    python models/sam3/predict.py --ckpt /workspace/runs/peft/checkpoints/best.pt \
        --split valid --out /workspace/out/peft/valid.json

No ``--ckpt`` = zero-shot base SAM 3. Dump: ``{file_name: [{bbox_xyxy, class_id,
confidence}]}`` in original pixels, every split image present, score >= 0.01,
top 300 per image across the five prompts.
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
import time
from pathlib import Path

import torch
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parent))
from ffm_sam3.build import load_finetuned  # noqa: E402
from ffm_sam3.infer import CLASSES, Sam3BoxPredictor  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default=None)
    ap.add_argument("--split", required=True, choices=["train", "valid", "test"])
    ap.add_argument("--data-root", default="/workspace/data/merged5")
    ap.add_argument("--out", required=True)
    ap.add_argument("--conf", type=float, default=0.01)
    ap.add_argument("--topk", type=int, default=300)
    ap.add_argument("--dtype", default="bf16", choices=["bf16", "fp16", "fp32"])
    ap.add_argument("--limit", type=int, default=0, help="smoke test: first N images only")
    args = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")

    split_dir = Path(args.data_root) / args.split
    coco = json.loads((split_dir / "_annotations.coco.json").read_text())
    names = [c["name"] for c in sorted(coco["categories"], key=lambda c: c["id"])]
    assert names == CLASSES, names
    dtype = {"bf16": torch.bfloat16, "fp16": torch.float16, "fp32": torch.float32}[args.dtype]

    model = load_finetuned(args.ckpt)
    predictor = Sam3BoxPredictor(model, CLASSES, dtype=dtype)
    images = sorted(coco["images"], key=lambda im: im["file_name"])
    if args.limit:
        images = images[: args.limit]
    dump, t0 = {}, time.time()
    for i, im in enumerate(images):
        pil = Image.open(split_dir / im["file_name"]).convert("RGB")
        assert pil.size == (im["width"], im["height"])
        dump[im["file_name"]] = predictor(pil, conf=args.conf, topk=args.topk)
        if i % 20 == 0:
            logging.info(f"{i}/{len(images)} {len(dump[im['file_name']])} boxes")
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(dump))
    logging.info(f"wrote {args.out}: {len(dump)} images, "
                 f"{sum(map(len, dump.values()))} boxes, {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
