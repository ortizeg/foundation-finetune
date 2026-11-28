"""Accuracy-ablation table: harness metrics + box-tightness metrics per arm, mean ± sd over seeds.

    python models/yolox/ablation_table.py results/yolox/ablation_w1 [--split valid] [--ref e1] [--out table.json]

Arm folders are <arm>_s<seed>/ holding <split>.json (harness dump). Per seed:
  * harness (object-detection-eval compute_metrics): mAP@50:95, mAP@50, mAP@75
  * own COCO-style AP at IoU 0.85 and 0.95 (strict localisation), per-class AP@50:95 (player, ball, number)
  * tightness, from the best-scored same-class detection matched to each GT at IoU >= 0.5:
      - mean matched IoU per class and overall (all classes pooled)
      - share of matched GTs at IoU >= 0.75 / 0.9
      - signed edge offsets: median (pred edge - GT edge) / GT size, per side, outward positive
        (negative = box too small on that side), pooled over player + referee ("person")
Arms are compared with the reference arm on paired seeds (mean of per-seed differences).
"""

from __future__ import annotations

import argparse
import json
import re
import statistics as st
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent / "gap"))
from diag import CLASSES, ap101, harness, iou_mat, load_dump, load_gt, match_class  # noqa: E402


def tightness(gt, pred) -> dict:
    """Best-scored same-class detection with IoU >= 0.5 for each GT (no one-to-one constraint: the kept box a
    viewer would see for that object)."""
    ious = defaultdict(list)
    edges = defaultdict(list)  # class -> list of (left, top, right, bottom) signed offsets, outward positive
    for k, (gb, gc) in gt.items():
        pb, pc, ps = pred.get(k, (np.zeros((0, 4)), np.zeros(0, int), np.zeros(0)))
        for c in range(len(CLASSES)):
            g = gb[gc == c]
            m = pc == c
            p, s = pb[m], ps[m]
            if not len(g) or not len(p):
                continue
            iou = iou_mat(g, p)
            for j in range(len(g)):
                ok = np.flatnonzero(iou[j] >= 0.5)
                if not len(ok):
                    continue
                i = ok[np.argmax(s[ok])]
                ious[c].append(iou[j, i])
                w, h = g[j, 2] - g[j, 0], g[j, 3] - g[j, 1]
                edges[c].append(((g[j, 0] - p[i, 0]) / w, (g[j, 1] - p[i, 1]) / h,
                                 (p[i, 2] - g[j, 2]) / w, (p[i, 3] - g[j, 3]) / h))
    allv = np.concatenate([np.asarray(v) for v in ious.values()]) if ious else np.zeros(0)
    person = [e for c in (CLASSES.index("player"), CLASSES.index("referee")) for e in edges[c]]
    pe = np.median(np.asarray(person), 0) if person else np.full(4, np.nan)
    return {
        "mean_iou": float(allv.mean()) if len(allv) else float("nan"),
        "share_iou75": float((allv >= 0.75).mean()) if len(allv) else float("nan"),
        "share_iou90": float((allv >= 0.9).mean()) if len(allv) else float("nan"),
        **{f"mean_iou_{CLASSES[c]}": float(np.mean(v)) for c, v in ious.items()},
        "person_edge_lr": float((pe[0] + pe[2]) / 2), "person_edge_tb": float((pe[1] + pe[3]) / 2),
    }


def strict_ap(gt, pred, thr: float) -> float:
    return float(np.nanmean([ap101(*match_class(gt, pred, c, thr)[:3]) for c in range(len(CLASSES))]))


def per_class_ap(gt, pred, c: int) -> float:
    return float(np.mean([ap101(*match_class(gt, pred, c, t)[:3]) for t in np.linspace(0.5, 0.95, 10)]))


def score_seed(path: Path, split: str, gt) -> dict:
    h = harness(path, split)
    pred = load_dump(path)
    row = {"mAP": h["mAP_50_95"], "mAP50": h["mAP_50"], "mAP75": h["mAP_75"],
           "AP85": strict_ap(gt, pred, 0.85), "AP95": strict_ap(gt, pred, 0.95)}
    for name in ("player", "ball", "number"):
        row[f"AP_{name}"] = per_class_ap(gt, pred, CLASSES.index(name))
    row.update(tightness(gt, pred))
    return row


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("root", type=Path)
    p.add_argument("--split", default="valid", choices=["valid", "test"])
    p.add_argument("--ref", default="e1")
    p.add_argument("--out", type=Path)
    a = p.parse_args()
    gt = load_gt(a.split)
    seeds: dict[str, dict[int, dict]] = defaultdict(dict)
    for d in sorted(a.root.iterdir()):
        m = re.fullmatch(r"(.+)_s(\d+)", d.name)
        if m and (d / f"{a.split}.json").exists():
            seeds[m.group(1)][int(m.group(2))] = score_seed(d / f"{a.split}.json", a.split, gt)
    keys = ["mAP", "mAP50", "mAP75", "AP85", "AP95", "AP_player", "AP_ball", "AP_number", "mean_iou", "share_iou75",
            "share_iou90", "person_edge_lr", "person_edge_tb"]
    ref = seeds.get(a.ref, {})
    table = {}
    for arm, rows in seeds.items():
        t = {"n": len(rows)}
        for k in keys:
            v = [r[k] for r in rows.values()]
            t[k] = (st.mean(v), st.stdev(v) if len(v) > 1 else 0.0)
            paired = [rows[s][k] - ref[s][k] for s in rows if s in ref]
            t[f"d_{k}"] = st.mean(paired) if paired and arm != a.ref else None
        table[arm] = t
    order = sorted(table, key=lambda x: (x != a.ref, -table[x]["mAP"][0]))
    cols = ["mAP", "mAP75", "AP85", "AP_player", "AP_ball", "AP_number", "mean_iou", "share_iou90", "person_edge_lr",
            "person_edge_tb"]
    print(f"split={a.split} ref={a.ref}  (mean over seeds; Δ = paired mean difference vs ref, in points)")
    print("arm".ljust(14) + "n  " + "".join(c[:12].rjust(16) for c in cols))
    for arm in order:
        t = table[arm]
        cells = []
        for c in cols:
            mu = t[c][0]
            pct = 100 * mu
            dd = t[f"d_{c}"]
            cells.append((f"{pct:.2f}" + (f" ({100 * dd:+.2f})" if dd is not None else "")).rjust(16))
        print(arm.ljust(14) + f"{t['n']}  " + "".join(cells))
    if a.out:
        a.out.write_text(json.dumps({"split": a.split, "ref": a.ref, "seeds": seeds, "table": table}, indent=1))


if __name__ == "__main__":
    main()
