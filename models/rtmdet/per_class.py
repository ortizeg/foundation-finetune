"""Per-class AP@50:95 / AP@50 / AP@75 and size-bucket mAP of seed groups, the harness's supervision scorer.

Run from the object-detection-eval worktree with its pixi python:
    python <ff>/models/rtmdet/per_class.py --out x.json --group rtm=a.json,b.json --group yolox=...
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import supervision as sv
from supervision.metrics import MeanAveragePrecision

from object_detection_eval.data.coco_gt import load_coco_gt
from object_detection_eval.data.taxonomy import resolve_taxonomy
from object_detection_eval.metrics.bootstrap import load_predictions

DATA = Path("/Users/ortizeg/1Projects/⛹️‍♂️ Next Play/data/basketball-player-detection-3")
NAMES = ["player", "ball", "referee", "rim", "number"]


def score(gt: dict, pred: dict) -> dict:
    m = MeanAveragePrecision()
    for fn in gt:
        m.update(pred.get(fn, sv.Detections.empty()), gt[fn])
    r = m.compute()
    out = {"all": float(r.map50_95), "small": float(r.small_objects.map50_95),
           "medium": float(r.medium_objects.map50_95), "large": float(r.large_objects.map50_95)}
    for i, c in enumerate(r.matched_classes):
        ap = r.ap_per_class[i]
        out[NAMES[int(c)]] = float(np.mean(ap))
        out[NAMES[int(c)] + "@50"] = float(ap[0])
        out[NAMES[int(c)] + "@75"] = float(ap[5])
    return out


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--group", action="append", required=True)
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args()
    name_to_id, _ = resolve_taxonomy("merged5")
    gt = load_coco_gt(DATA / "test" / "_annotations.coco.json", name_to_id)
    res = {}
    for g in a.group:
        name, paths = g.split("=", 1)
        runs = [score(gt, load_predictions(Path(x))) for x in paths.split(",")]
        res[name] = {k: float(np.mean([r[k] for r in runs])) for k in runs[0]}
    a.out.write_text(json.dumps(res, indent=2) + "\n")
    keys = list(next(iter(res.values())))
    print(f"{'':10}" + "".join(f"{k:>11}" for k in keys))  # noqa: T201
    for n, r in res.items():
        print(f"{n:10}" + "".join(f"{r[k]:11.4f}" for k in keys))  # noqa: T201


if __name__ == "__main__":
    main()
