"""Dump predictions for one split from a saved checkpoint (local dir or HF repo).

    python predict.py --ckpt /workspace/runs/peft/best --split valid --out valid.json
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).parent))
from mmgd import coco_map, predict_split  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--split", choices=["valid", "test"], required=True)
    ap.add_argument("--data", type=Path, default=Path("/workspace/data/merged5"))
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--short", type=int, default=800)
    ap.add_argument("--max-size", type=int, default=1600)
    ap.add_argument("--thr", type=float, default=0.01)
    args = ap.parse_args()

    from transformers import AutoTokenizer, MMGroundingDinoForObjectDetection

    dev = torch.device("cuda")
    tok = AutoTokenizer.from_pretrained(args.ckpt)
    model = MMGroundingDinoForObjectDetection.from_pretrained(args.ckpt).to(dev).eval()
    from mmgd import CocoDet, collate

    px, mask = collate([CocoDet(args.data / args.split, train=False, scales=[args.short], max_size=args.max_size)[0]])[:2]
    print(json.dumps({"input_shape": list(px.shape), "image_hw": [int(mask[0].sum(0).max()), int(mask[0].sum(1).max())]}))  # noqa: T201
    dump = predict_split(model, tok, args.data / args.split, args.short, args.max_size, args.thr, dev)
    args.out.write_text(json.dumps(dump))
    n = sum(len(v) for v in dump.values())
    msg = {"images": len(dump), "boxes": n}
    if args.split == "valid":
        msg.update(coco_map(dump, args.data / "valid"))
    print(json.dumps(msg))  # noqa: T201


if __name__ == "__main__":
    main()
