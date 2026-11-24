"""Write a PRD-format prediction dump for one split from a selected checkpoint.

    python predict.py --ckpt /workspace/runs/peft/best --split valid --beams 1 --out valid.json
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import torch
from loguru import logger

sys.path.insert(0, str(Path(__file__).parent))
import ff2  # noqa: E402

DATA = Path("/workspace/data/merged5")


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--ckpt", type=Path, required=True)
    p.add_argument("--split", choices=["valid", "test"], required=True)
    p.add_argument("--beams", type=int, default=1)
    p.add_argument("--batch", type=int, default=8)
    p.add_argument("--limit", type=int, default=0)
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()

    model, processor = ff2.load_ckpt(args.ckpt, dtype=torch.float32)
    model.cuda().eval()
    recs = ff2.read_jsonl(DATA / f"jsonl/{args.split}.jsonl")
    if args.limit:
        recs = recs[: args.limit]
    t0 = time.time()
    dump = ff2.predict_split(model, processor, recs, batch=args.batch, num_beams=args.beams)
    m = ff2.coco_map(dump, DATA / f"{args.split}/_annotations.coco.json") if not args.limit else {}
    logger.info(f"{args.split} beams={args.beams} n={len(dump)} "
                f"boxes/img {sum(map(len, dump.values())) / len(dump):.1f} "
                f"{time.time() - t0:.0f}s monitor {m}")
    args.out.write_text(json.dumps(dump))


if __name__ == "__main__":
    main()
