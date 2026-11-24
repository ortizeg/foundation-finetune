"""Write a merged5 prediction dump for one split with a fine-tuned LLMDet checkpoint.

  python predict.py --ckpt /workspace/runs/peft/best --split test --out test.json

Same preprocessing/decoding as the per-epoch val pass in train.py: shortest side
800 (cap 1333, LLMDet's own test resize), bf16 autocast, closed-set decode, top 300
(query, class) pairs with score >= 0.01, no NMS.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from llmdet_common import load
from train import predict_split


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--split", choices=["valid", "test"], required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--short", type=int, default=800)
    ap.add_argument("--long-cap", type=int, default=1333)
    args = ap.parse_args()
    model, processor = load(args.ckpt)
    dump = predict_split(model, processor, args.split, args.short, args.long_cap, "cuda")
    args.out.write_text(json.dumps(dump))
    print(f"wrote {len(dump)} images, {sum(map(len, dump.values()))} boxes -> {args.out}")


if __name__ == "__main__":
    main()
