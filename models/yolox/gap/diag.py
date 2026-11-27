"""P0 diagnostics: where does tuned YOLOX-M lose to tuned YOLO26m? No retraining, existing dumps only.

    python models/yolox/gap/diag.py --split test [--out results/yolox/_gap/p0_test.json]

For each (model, size, seed) dump this reports:
  * harness metrics (object-detection-eval compute_metrics: mAP@50:95, @50, @75, per-class AP50);
  * per-class AP at IoU 0.50 / 0.75 / 50:95 (own COCO-style 101-point AP, checked against the harness);
  * recall ceiling: share of GT boxes that ANY kept det of the right class covers at IoU >= 0.5 / 0.75
    (a GT with no det at all cannot be recovered by a threshold, only by the network or NMS);
  * player crowding: GT players binned by their max IoU with another GT person (player or referee),
    with the recall ceiling and the recall at the best-F1 score per bin;
  * localisation: mean IoU of matched true positives per class (best-F1 operating point);
  * protocol check: YOLO26m re-scored with YOLOX's conf floor (0.01) to size the conf-floor asymmetry.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

ODE = Path("/Users/ortizeg/1Projects/⛹️‍♂️ Next Play/code/object-detection-eval_worktrees/foundation-finetune")
DATA = Path("/Users/ortizeg/1Projects/⛹️‍♂️ Next Play/data/basketball-player-detection-3")
FF = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ODE / "src"))

CLASSES = ["player", "ball", "referee", "rim", "number"]
IOUS = np.linspace(0.5, 0.95, 10)

ARMS = {
    ("yolox", 640): [FF / f"results/yolox/_gap/dl/yolox_e1_s{s}" for s in range(3)],
    ("yolox", 1280): [FF / f"results/yolox/_gap/dl/yolox_e1_1280_s{s}" for s in range(3)],
    ("yolo26m", 640): [FF / f"results/yolo26m/yolo26m_e1b_s{s}" for s in range(3)],
    ("yolo26m", 1280): [FF / f"results/yolo26m/yolo26m_e1b_1280_s{s}" for s in range(3)],
}


def load_gt(split: str) -> dict[str, tuple[np.ndarray, np.ndarray]]:
    from object_detection_eval.data.coco_gt import load_coco_gt
    from object_detection_eval.data.taxonomy import resolve_taxonomy

    name_to_id, _ = resolve_taxonomy("merged5")
    gt = load_coco_gt(DATA / split / "_annotations.coco.json", name_to_id)
    return {k: (np.asarray(v.xyxy, float).reshape(-1, 4), np.asarray(v.class_id, int)) for k, v in gt.items()}


def load_dump(path: Path, conf: float = 0.0) -> dict[str, tuple[np.ndarray, np.ndarray, np.ndarray]]:
    raw = json.loads(path.read_text())
    out = {}
    for k, dets in raw.items():
        dets = [d for d in dets if d["confidence"] > conf]
        b = np.array([d["bbox_xyxy"] for d in dets], float).reshape(-1, 4)
        out[k] = (b, np.array([d["class_id"] for d in dets], int), np.array([d["confidence"] for d in dets], float))
    return out


def iou_mat(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    if not len(a) or not len(b):
        return np.zeros((len(a), len(b)))
    lt = np.maximum(a[:, None, :2], b[None, :, :2])
    rb = np.minimum(a[:, None, 2:], b[None, :, 2:])
    inter = np.clip(rb - lt, 0, None).prod(-1)
    aa = (a[:, 2:] - a[:, :2]).prod(-1)
    bb = (b[:, 2:] - b[:, :2]).prod(-1)
    return inter / np.maximum(aa[:, None] + bb[None] - inter, 1e-9)


def match_class(gt, pred, c: int, thr: float):
    """COCO greedy matching for one class at one IoU threshold over all images.

    Returns (scores, tp flags, n_gt, per-GT best-score-of-match list with (image, gt index, matched IoU))."""
    scores, tps, n_gt = [], [], 0
    gt_hits = []  # (img, gi, score, iou) for matched GTs
    for k, (gb, gc) in gt.items():
        g = gb[gc == c]
        n_gt += len(g)
        pb, pc, ps = pred.get(k, (np.zeros((0, 4)), np.zeros(0, int), np.zeros(0)))
        m = pc == c
        p, s = pb[m], ps[m]
        order = np.argsort(-s, kind="stable")
        p, s = p[order], s[order]
        ious = iou_mat(p, g)
        used = np.zeros(len(g), bool)
        gidx = np.flatnonzero(gc == c)
        for i in range(len(p)):
            best, bj = thr, -1
            for j in range(len(g)):
                if not used[j] and ious[i, j] >= best:
                    best, bj = ious[i, j], j
            scores.append(s[i])
            if bj >= 0:
                used[bj] = True
                tps.append(1)
                gt_hits.append((k, int(gidx[bj]), float(s[i]), float(ious[i, bj])))
            else:
                tps.append(0)
    return np.array(scores), np.array(tps), n_gt, gt_hits


def ap101(scores: np.ndarray, tps: np.ndarray, n_gt: int) -> float:
    if n_gt == 0:
        return float("nan")
    if not len(scores):
        return 0.0
    o = np.argsort(-scores, kind="stable")
    tp = np.cumsum(tps[o])
    fp = np.cumsum(1 - tps[o])
    rec = tp / n_gt
    prec = tp / np.maximum(tp + fp, 1e-9)
    prec = np.maximum.accumulate(prec[::-1])[::-1]
    r = np.linspace(0, 1, 101)
    idx = np.searchsorted(rec, r, side="left")
    return float(np.mean([prec[i] if i < len(prec) else 0.0 for i in idx]))


def best_f1_threshold(scores, tps, n_gt) -> float:
    if not len(scores):
        return 1.0
    o = np.argsort(-scores, kind="stable")
    tp = np.cumsum(tps[o])
    fp = np.cumsum(1 - tps[o])
    f1 = 2 * tp / (tp + fp + n_gt)
    return float(scores[o][int(np.argmax(f1))])


def analyse(gt, pred) -> dict:
    res: dict = {"per_class": {}}
    aps = np.zeros((len(CLASSES), len(IOUS)))
    for c, name in enumerate(CLASSES):
        row = {}
        for t, thr in enumerate(IOUS):
            s, tp, n, hits = match_class(gt, pred, c, thr)
            aps[c, t] = ap101(s, tp, n)
            if t == 0:
                thr_f1 = best_f1_threshold(s, tp, n)
                hits50 = hits
                n_gt = n
                f1_hits = [h for h in hits if h[2] >= thr_f1]
                row["best_f1_score_thr"] = thr_f1
                row["recall_at_best_f1"] = len(f1_hits) / max(n, 1)
                row["precision_at_best_f1"] = len(f1_hits) / max(int((s >= thr_f1).sum()), 1)
                row["mean_tp_iou_at_best_f1"] = float(np.mean([h[3] for h in f1_hits])) if f1_hits else None
                row["share_tp_iou_ge_075"] = float(np.mean([h[3] >= 0.75 for h in f1_hits])) if f1_hits else None
        row.update(AP50=aps[c, 0], AP75=aps[c, 5], AP50_95=float(aps[c].mean()), n_gt=n_gt)
        # recall ceiling: any det of class c with IoU >= thr, ignoring scores and one-to-one matching
        for thr in (0.5, 0.75):
            cov = tot = 0
            for k, (gb, gc) in gt.items():
                g = gb[gc == c]
                pb, pc, _ = pred.get(k, (np.zeros((0, 4)), np.zeros(0, int), np.zeros(0)))
                tot += len(g)
                if len(g):
                    cov += int((iou_mat(g, pb[pc == c]).max(1, initial=0) >= thr).sum()) if (pc == c).any() else 0
            row[f"ceiling_recall_iou{int(thr * 100)}"] = cov / max(tot, 1)
        res["per_class"][name] = row
        if name == "player":
            res["player_hits50"] = hits50
            res["player_f1_thr"] = thr_f1
    res["mAP50_95"] = float(np.nanmean(aps))
    res["mAP50"] = float(np.nanmean(aps[:, 0]))
    res["mAP75"] = float(np.nanmean(aps[:, 5]))
    return res


def crowd_bins(gt, pred, res) -> dict:
    """Player recall by crowding (max IoU with another GT person)."""
    bins = [(-1, 0.0), (0.0, 0.2), (0.2, 0.45), (0.45, 1.01)]
    labels = ["isolated (0)", "(0, 0.2]", "(0.2, 0.45]", "> 0.45"]
    hit_best = {(h[0], h[1]): h[2] for h in res["player_hits50"]}
    out = {lab: {"n": 0, "ceiling": 0, "recall_best_f1": 0} for lab in labels}
    for k, (gb, gc) in gt.items():
        people = np.flatnonzero((gc == 0) | (gc == 2))
        pi = np.flatnonzero(gc == 0)
        if not len(pi):
            continue
        m = iou_mat(gb[pi], gb[people])
        for r, gi in enumerate(pi):
            others = m[r][people != gi]
            crowd = others.max(initial=0.0)
            lab = next(lb for lb, (lo, hi) in zip(labels, bins, strict=True) if lo < crowd <= hi or (lo == -1 and crowd == 0))
            o = out[lab]
            o["n"] += 1
            pb, pc, _ = pred.get(k, (np.zeros((0, 4)), np.zeros(0, int), np.zeros(0)))
            if (pc == 0).any() and iou_mat(gb[gi : gi + 1], pb[pc == 0]).max() >= 0.5:
                o["ceiling"] += 1
            if hit_best.get((k, int(gi)), -1) >= res["player_f1_thr"]:
                o["recall_best_f1"] += 1
    for o in out.values():
        o["ceiling"] = o["ceiling"] / max(o["n"], 1)
        o["recall_best_f1"] = o["recall_best_f1"] / max(o["n"], 1)
    return out


def harness(path: Path, split: str) -> dict:
    sys.path.insert(0, str(ODE / "scripts"))
    from write_vlm_metrics import score_vlm_metrics

    return score_vlm_metrics(path, DATA / split / "_annotations.coco.json")


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--split", default="test", choices=["valid", "test"])
    p.add_argument("--out", type=Path)
    a = p.parse_args()
    from loguru import logger

    logger.remove()
    gt = load_gt(a.split)
    report: dict = {}
    for (model, size), dirs in ARMS.items():
        for d in dirs:
            dump = d / f"{a.split}.json"
            pred = load_dump(dump)
            r = analyse(gt, pred)
            r["crowd"] = crowd_bins(gt, pred, r)
            r.pop("player_hits50")
            h = harness(dump, a.split)
            r["harness"] = {k: h[k] for k in ("mAP_50_95", "mAP_50", "mAP_75")}
            if model == "yolo26m":
                tmp = Path("/tmp") / f"_conf01_{d.name}_{a.split}.json"
                raw = json.loads(dump.read_text())
                tmp.write_text(json.dumps({k: [x for x in v if x["confidence"] > 0.01] for k, v in raw.items()}))
                r["harness_conf_floor_0.01"] = harness(tmp, a.split)["mAP_50_95"]
                tmp.unlink()
            r["n_boxes_per_image"] = float(np.mean([len(v[0]) for v in pred.values()]))
            report[f"{model}_{size}_{d.name}"] = r
            print(f"{model:8s} {size:5d} {d.name:22s} harness {r['harness']['mAP_50_95']:.4f} own {r['mAP50_95']:.4f}", flush=True)  # noqa: T201
    if a.out:
        a.out.parent.mkdir(parents=True, exist_ok=True)
        a.out.write_text(json.dumps(report, indent=1, default=float))
    summarize(report)


def summarize(report: dict) -> None:
    def mean(key_fn, model, size):
        v = [key_fn(r) for k, r in report.items() if k.startswith(f"{model}_{size}_")]
        return float(np.mean(v))

    rows = [
        ("mAP@50:95 (harness)", lambda r: r["harness"]["mAP_50_95"]),
        ("mAP@50 (harness)", lambda r: r["harness"]["mAP_50"]),
        ("mAP@75 (harness)", lambda r: r["harness"]["mAP_75"]),
        ("boxes / image", lambda r: r["n_boxes_per_image"]),
    ]
    for c in CLASSES:
        rows += [
            (f"{c} AP50", lambda r, c=c: r["per_class"][c]["AP50"]),
            (f"{c} AP75", lambda r, c=c: r["per_class"][c]["AP75"]),
            (f"{c} AP50:95", lambda r, c=c: r["per_class"][c]["AP50_95"]),
            (f"{c} ceiling recall @.5", lambda r, c=c: r["per_class"][c]["ceiling_recall_iou50"]),
            (f"{c} ceiling recall @.75", lambda r, c=c: r["per_class"][c]["ceiling_recall_iou75"]),
            (f"{c} recall @bestF1", lambda r, c=c: r["per_class"][c]["recall_at_best_f1"]),
            (f"{c} precision @bestF1", lambda r, c=c: r["per_class"][c]["precision_at_best_f1"]),
            (f"{c} mean TP IoU @bestF1", lambda r, c=c: r["per_class"][c]["mean_tp_iou_at_best_f1"] or 0),
        ]
    for lab in ["isolated (0)", "(0, 0.2]", "(0.2, 0.45]", "> 0.45"]:
        rows += [
            (f"player crowd {lab} n", lambda r, lab=lab: r["crowd"][lab]["n"]),
            (f"player crowd {lab} ceiling", lambda r, lab=lab: r["crowd"][lab]["ceiling"]),
            (f"player crowd {lab} recall@bestF1", lambda r, lab=lab: r["crowd"][lab]["recall_best_f1"]),
        ]
    print(f"{'metric':38s} {'X640':>7s} {'Y640':>7s} {'Y-X':>7s} | {'X1280':>7s} {'Y1280':>7s} {'Y-X':>7s}")  # noqa: T201
    for name, fn in rows:
        x6, y6, x12, y12 = (mean(fn, m, s) for m, s in [("yolox", 640), ("yolo26m", 640), ("yolox", 1280), ("yolo26m", 1280)])
        print(f"{name:38s} {x6:7.3f} {y6:7.3f} {y6 - x6:+7.3f} | {x12:7.3f} {y12:7.3f} {y12 - x12:+7.3f}")  # noqa: T201
    y = [r.get("harness_conf_floor_0.01") for k, r in report.items() if k.startswith("yolo26m")]
    print("YOLO26m mAP@50:95 with conf floor 0.01 (per arm):", [round(v, 4) for v in y])  # noqa: T201


if __name__ == "__main__":
    main()
