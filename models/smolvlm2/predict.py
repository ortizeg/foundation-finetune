"""Predict a split with a saved arm (or zero-shot base) -> dump json (+ raw texts)."""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from smol_common import coco_map, load_jsonl, load_model, predict_split


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--arm", required=True, choices=["zeroshot", "peft", "full"])
    ap.add_argument("--ckpt", default=None)
    ap.add_argument("--split", required=True, choices=["valid", "test"])
    ap.add_argument("--data", default="/workspace/data/merged5")
    ap.add_argument("--out", required=True)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--bs", type=int, default=8)
    a = ap.parse_args()
    recs = load_jsonl(Path(a.data) / f"jsonl/{a.split}.jsonl")
    if a.limit:
        recs = recs[:a.limit]
    model, proc = load_model(a.arm, ckpt=a.ckpt)
    t = time.time()
    dump, texts = predict_split(model, proc, recs, batch_size=a.bs)
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(dump))
    out.with_name(out.stem + "_texts.json").write_text(json.dumps(texts))
    msg = f"{a.arm} {a.split}: {len(recs)} images, {sum(map(len, dump.values()))} dets, {(time.time()-t)/60:.1f} min"
    if not a.limit:
        msg += f" pycoco {coco_map(dump, Path(a.data) / a.split / '_annotations.coco.json')}"
    print(msg, flush=True)  # noqa: T201


if __name__ == "__main__":
    main()
