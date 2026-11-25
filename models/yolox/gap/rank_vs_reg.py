"""Box tightness: ranking or regression? For every GT box, over a model's raw (pre-NMS) candidates of its class:
  ceiling  = max IoU of any candidate (score > 0.001): the tightest box the network produced;
  top      = IoU of the highest-scoring candidate that overlaps the GT at IoU >= 0.5: what NMS keeps;
  vote     = score-weighted mean of candidates with IoU >= 0.7 to `top` (box voting), IoU to GT.
Large ceiling - top means a tighter box existed but scored lower (ranking: IoU-aware scoring or voting
helps); small ceiling means the regressor never produced one (regression).
    python rank_vs_reg.py --arms yolox_e1_s0 yolox_e1_s1 yolox_e1_s2 --split test
"""
import argparse, sys
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parent))
from diag import CLASSES, iou_mat, load_gt  # noqa: E402
from post import load_raw, to_dets  # noqa: E402

p = argparse.ArgumentParser(); p.add_argument("--arms", nargs="+"); p.add_argument("--split", default="test"); a = p.parse_args()
from loguru import logger; logger.remove()
gt = load_gt(a.split)
rows = {c: {"ceil": [], "top": [], "vote": []} for c in CLASSES}
for arm in a.arms:
    orig, _, _ = load_raw(arm, a.split)
    for k, (gb, gc) in gt.items():
        b, c, s = to_dets(orig[k], 0.001)
        for g, cls in zip(gb, gc, strict=True):
            m = c == cls
            if not m.any(): continue
            bb, ss = b[m], s[m]
            iou = iou_mat(g[None], bb)[0]
            if iou.max() < 0.5: continue
            ok = iou >= 0.5
            i = np.flatnonzero(ok)[np.argmax(ss[ok])]
            near = iou_mat(bb[i:i + 1], bb)[0] >= 0.7
            v = (bb[near] * ss[near, None]).sum(0) / ss[near].sum()
            r = rows[CLASSES[cls]]
            r["ceil"].append(iou.max()); r["top"].append(iou[i]); r["vote"].append(iou_mat(g[None], v[None])[0, 0])
print(f"{'class':8s} {'n':>5s} {'ceiling':>8s} {'top':>8s} {'vote':>8s} | share>=.75: {'ceil':>6s} {'top':>6s} {'vote':>6s}")
for c, r in rows.items():
    x = {k: np.array(v) for k, v in r.items()}
    print(f"{c:8s} {len(x['top']):5d} {x['ceil'].mean():8.3f} {x['top'].mean():8.3f} {x['vote'].mean():8.3f} | "
          f"{(x['ceil'] >= .75).mean():12.3f} {(x['top'] >= .75).mean():6.3f} {(x['vote'] >= .75).mean():6.3f}")
