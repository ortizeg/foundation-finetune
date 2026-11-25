"""P1: post-processing sweep on YOLOX-M raw candidates (raw_dump.py), no retraining.

    python models/yolox/gap/post.py --split valid --size 640 [--out results/yolox/_gap/p1_valid_640.json]

Variants, each applied to every seed and scored with diag.py's AP (identical to the harness to
4 decimals; finalists are re-scored by the harness itself):
  nms{t}_c{floor}         greedy per-class NMS at IoU t (published: t 0.45, floor 0.01, no max-det)
  pnms{t}                 player-only NMS IoU t, others 0.45
  soft{sigma}             Gaussian Soft-NMS, per class, score floor 0.001
  flip_*                  original + flipped candidates (2x latency), then NMS / WBF
  seedwbf                 3 seeds' NMS-0.65 outputs fused with WBF (3x latency; upper bound, not deployable as one model)
All variants cap at 300 boxes / image (YOLO26m's max_det) unless named _nocap.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from diag import CLASSES, IOUS, ap101, iou_mat, load_gt, match_class  # noqa: E402

FF = Path(__file__).resolve().parents[3]
RAW = FF / "results/yolox/_gap/raw"


def load_raw(arm: str, split: str, raw_dir: Path = RAW):
    z = np.load(raw_dir / f"{arm}_{split}.npz")
    names = json.loads(str(z["names"]))
    orig = {n[0]: z[f"r{i}"] for i, n in enumerate(names)}
    flip = {n[0]: z[f"f{i}"] for i, n in enumerate(names)} if "f0" in z.files else None
    wh = {n[0]: (n[1], n[2]) for n in names}
    return orig, flip, wh


def to_dets(c: np.ndarray, floor: float, alpha: float = 1.0):
    """raw rows -> (boxes, cls, score). YOLOX's single-label score is obj * max class (alpha 1);
    alpha < 1 down-weights the binary-trained objectness (score obj**alpha * cls), alpha 0 = cls only."""
    cls = c[:, 5:].argmax(1)
    sc = c[:, 4] ** alpha * c[:, 5:].max(1)
    m = sc > floor
    return c[m, :4], cls[m], sc[m]


def nms(b, s, thr):
    order = np.argsort(-s, kind="stable")
    keep = []
    while len(order):
        i = order[0]
        keep.append(i)
        rest = order[1:]
        if not len(rest):
            break
        iou = iou_mat(b[i : i + 1], b[rest])[0]
        order = rest[iou <= thr]
    return np.array(keep, int)


def soft_nms(b, s, sigma, floor=1e-3):
    b, s = b.copy(), s.copy()
    idx = np.arange(len(s))
    keep, ks = [], []
    while len(s):
        i = int(np.argmax(s))
        keep.append(idx[i])
        ks.append(s[i])
        bi = b[i : i + 1]
        b, s, idx = np.delete(b, i, 0), np.delete(s, i), np.delete(idx, i)
        if not len(s):
            break
        iou = iou_mat(bi, b)[0]
        s = s * np.exp(-(iou**2) / sigma)
        m = s > floor
        b, s, idx = b[m], s[m], idx[m]
    return np.array(keep, int), np.array(ks)


def wbf(b, s, thr, n_models):
    """Per-class weighted box fusion (ZFTurbo style, conf_type 'avg')."""
    order = np.argsort(-s, kind="stable")
    clusters: list[list[int]] = []
    fused: list[np.ndarray] = []
    for i in order:
        if fused:
            iou = iou_mat(b[i : i + 1], np.array(fused))[0]
            j = int(np.argmax(iou))
            if iou[j] > thr:
                clusters[j].append(i)
                w = s[clusters[j]]
                fused[j] = (b[clusters[j]] * w[:, None]).sum(0) / w.sum()
                continue
        clusters.append([i])
        fused.append(b[i].copy())
    fb = np.array(fused).reshape(-1, 4)
    fs = np.array([s[c].mean() * min(len(c), n_models) / n_models for c in clusters])
    return fb, fs


def per_class(b, c, s, fn):
    ob, oc, os_ = [], [], []
    for k in np.unique(c):
        m = c == k
        bb, ss = fn(b[m], s[m])
        ob.append(bb)
        oc.append(np.full(len(ss), k))
        os_.append(ss)
    if not ob:
        return np.zeros((0, 4)), np.zeros(0, int), np.zeros(0)
    return np.concatenate(ob), np.concatenate(oc), np.concatenate(os_)


def finish(b, c, s, wh, cap):
    W, H = wh
    b = b.copy()
    b[:, [0, 2]] = b[:, [0, 2]].clip(0, W)
    b[:, [1, 3]] = b[:, [1, 3]].clip(0, H)
    if cap and len(s) > cap:
        o = np.argsort(-s, kind="stable")[:cap]
        b, c, s = b[o], c[o], s[o]
    return b, c, s


def variant_fns():
    """name -> fn(orig_cands, flip_cands, wh, seeds_cands) -> (b, c, s)."""
    V = {}

    def mk_nms(t, floor, cap=300, player_t=None):
        def f(o, fl, wh, _):
            b, c, s = to_dets(o, floor)
            thr = {k: (player_t if (player_t is not None and k == 0) else t) for k in range(5)}
            out = [[], [], []]
            for k in np.unique(c):
                m = c == k
                kk = nms(b[m], s[m], thr[int(k)])
                out[0].append(b[m][kk]), out[1].append(c[m][kk]), out[2].append(s[m][kk])
            if not out[0]:
                return np.zeros((0, 4)), np.zeros(0, int), np.zeros(0)
            return finish(*(np.concatenate(x) for x in out), wh, cap)

        return f

    V["nms0.45_c0.01_nocap (published)"] = mk_nms(0.45, 0.01, cap=None)
    for t in (0.45, 0.5, 0.55, 0.6, 0.65, 0.7, 0.75, 0.8):
        V[f"nms{t}_c0.001"] = mk_nms(t, 0.001)
    V["nms0.65_c0.01"] = mk_nms(0.65, 0.01)
    for pt in (0.6, 0.7):
        V[f"pnms{pt}_c0.001"] = mk_nms(0.45, 0.001, player_t=pt)

    def mk_soft(sigma, alpha=1.0):
        def f(o, fl, wh, _):
            b, c, s = to_dets(o, 0.001, alpha)
            o_ = np.argsort(-s)[:1000]
            b, c, s = b[o_], c[o_], s[o_]
            bb, cc, ss = per_class(b, c, s, lambda bx, sx: (lambda k: (bx[k[0]], k[1]))(soft_nms(bx, sx, sigma)))
            return finish(bb, cc, ss, wh, 300)

        return f

    for sg in (0.3, 0.5):
        V[f"soft{sg}"] = mk_soft(sg)
    for al in (0.0, 0.25, 0.5, 0.75):
        V[f"soft0.3_a{al}"] = mk_soft(0.3, al)

    def mk_flip(mode, t):
        def f(o, fl, wh, _):
            cand = np.concatenate([o, fl])
            b, c, s = to_dets(cand, 0.001)
            if mode == "nms":
                bb, cc, ss = per_class(b, c, s, lambda bx, sx: (bx[nms(bx, sx, t)], sx[nms(bx, sx, t)]))
            else:  # nms each view at 0.65 first, then WBF the two views
                b1, c1, s1 = per_class(*to_dets(o, 0.001), lambda bx, sx: (bx[nms(bx, sx, 0.65)], sx[nms(bx, sx, 0.65)]))
                b2, c2, s2 = per_class(*to_dets(fl, 0.001), lambda bx, sx: (bx[nms(bx, sx, 0.65)], sx[nms(bx, sx, 0.65)]))
                bb, cc, ss = per_class(np.concatenate([b1, b2]), np.concatenate([c1, c2]), np.concatenate([s1, s2]),
                                       lambda bx, sx: wbf(bx, sx, t, 2))
            return finish(bb, cc, ss, wh, 300)

        return f

    V["flip_nms0.65"] = mk_flip("nms", 0.65)
    V["flip_wbf0.55"] = mk_flip("wbf", 0.55)
    V["flip_wbf0.7"] = mk_flip("wbf", 0.7)

    def seedwbf(o, fl, wh, seeds):
        parts = [per_class(*to_dets(x, 0.001), lambda bx, sx: (bx[nms(bx, sx, 0.65)], sx[nms(bx, sx, 0.65)])) for x in seeds]
        b, c, s = (np.concatenate([p[i] for p in parts]) for i in range(3))
        return finish(*per_class(b, c, s, lambda bx, sx: wbf(bx, sx, 0.6, len(seeds))), wh, 300)

    V["seedwbf0.6 (3 seeds)"] = seedwbf
    return V


def score(gt, pred):
    aps = np.zeros((5, 10))
    for c in range(5):
        for t, thr in enumerate(IOUS):
            s, tp, n, _ = match_class(gt, pred, c, thr)
            aps[c, t] = ap101(s, tp, n)
    return {"mAP50_95": float(aps.mean()), "mAP50": float(aps[:, 0].mean()), "mAP75": float(aps[:, 5].mean()),
            **{f"{n}_AP50": float(aps[i, 0]) for i, n in enumerate(CLASSES)},
            **{f"{n}_AP50_95": float(aps[i].mean()) for i, n in enumerate(CLASSES)}}


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--split", required=True)
    p.add_argument("--size", type=int, required=True)
    p.add_argument("--only", nargs="*")
    p.add_argument("--arms", nargs="*", help="raw-dump arm names (default: the tuned E1 arms at --size)")
    p.add_argument("--out", type=Path)
    p.add_argument("--raw-dir", type=Path, default=RAW, help="where <arm>_<split>.npz live (RTMDet: results/rtmdet/_raw)")
    p.add_argument("--dump-dir", type=Path, help="write harness-format dumps for each variant/seed here")
    a = p.parse_args()
    from loguru import logger

    logger.remove()
    gt = load_gt(a.split)
    arms = a.arms or [f"yolox_e1_s{s}" if a.size == 640 else f"yolox_e1_1280_s{s}" for s in range(3)]
    raws = [load_raw(arm, a.split, a.raw_dir) for arm in arms]
    V = variant_fns()
    res = {}
    for name, fn in V.items():
        if a.only and name not in a.only:
            continue
        per_seed = []
        for si, (orig, flip, wh) in enumerate(raws):
            if name.startswith("seedwbf") and si > 0:
                break
            pred = {}
            for k in orig:
                pred[k] = fn(orig[k], flip[k] if flip else None, wh[k], [r[0][k] for r in raws])
            per_seed.append(score(gt, pred))
            if a.dump_dir:
                a.dump_dir.mkdir(parents=True, exist_ok=True)
                safe = name.split(" ")[0]
                (a.dump_dir / f"{arms[si]}__{safe}_{a.split}.json").write_text(json.dumps({
                    k: [{"bbox_xyxy": [float(x) for x in bb], "class_id": int(cc), "confidence": float(ss)}
                        for bb, cc, ss in zip(*v, strict=True)] for k, v in pred.items()}))
        m = {k: float(np.mean([r[k] for r in per_seed])) for k in per_seed[0]}
        m["per_seed_mAP50_95"] = [r["mAP50_95"] for r in per_seed]
        res[name] = m
        print(f"{name:32s} mAP {m['mAP50_95']:.4f} [{' '.join(f'{x:.4f}' for x in m['per_seed_mAP50_95'])}]  "  # noqa: T201
              f"AP50 {m['mAP50']:.4f} AP75 {m['mAP75']:.4f} playerAP50 {m['player_AP50']:.4f} "
              f"player50:95 {m['player_AP50_95']:.4f} ball50 {m['ball_AP50']:.4f}", flush=True)
    if a.out:
        a.out.write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
