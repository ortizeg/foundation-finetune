"""Clip-clustered paired bootstrap of seed groups (RTMDet study): the machinery of object-detection-eval's
run_finetune_bootstrap.py (3 test clips, all 10 distinct clip resamples enumerated exactly, a group scored on each
resample as its seeds' mean), applied to native test dumps in this repo.

Run from the object-detection-eval worktree with its pixi python:

    python <ff>/models/rtmdet/bootstrap.py --out <ff>/results/rtmdet/bootstrap_640.json \
        --group rtm=<ff>/results/rtmdet/rtm_e1_s{0,1,2}/test.json --group yolox=... --pair rtm:yolox
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ODE = Path.cwd()
sys.path.insert(0, str(ODE / "scripts"))
import run_clustered_bootstrap as rcb  # noqa: E402
import run_finetune_bootstrap as rfb  # noqa: E402
from loguru import logger  # noqa: E402

from object_detection_eval.data.coco_gt import load_coco_gt  # noqa: E402
from object_detection_eval.data.taxonomy import resolve_taxonomy  # noqa: E402
from object_detection_eval.metrics.bootstrap import load_predictions  # noqa: E402


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--group", action="append", required=True, help="name=dump1,dump2,...")
    p.add_argument("--pair", action="append", default=[], help="a:b  (reports a - b)")
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--data-root", type=Path, default=rcb._DEFAULT_DATA_ROOT)
    a = p.parse_args()
    name_to_id, _ = resolve_taxonomy("merged5")
    gt = load_coco_gt(a.data_root / "test" / "_annotations.coco.json", name_to_id)
    preds, groups = {}, {}
    for g in a.group:
        name, paths = g.split("=", 1)
        groups[name] = []
        for i, path in enumerate(paths.split(",")):
            key = f"{name}#{i}"
            preds[key] = load_predictions(Path(path))
            groups[name].append(key)
    pairs = [tuple(x.split(":")) for x in a.pair]
    res = rfb._clustered([], [], preds, gt, groups, pairs)
    a.out.write_text(json.dumps(res, indent=2) + "\n")
    for k, s in res["groups"].items():
        logger.info(f"{k:<12} {s['point_estimate']:.4f}")
    for k, e in res["pairs"].items():
        logger.info(f"{k:<24} {e['point_diff']:+.4f} [{e['ci_2.5']:+.4f}, {e['ci_97.5']:+.4f}] "
                    f"clips ahead {e['clips_ahead']}")


if __name__ == "__main__":
    main()
