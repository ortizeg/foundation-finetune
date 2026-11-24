"""Assemble results/yolo26m/<arm>/meta.json (run locally).

    python models/yolo26m/make_meta.py <arm_dir> <dph> <gpu> --box-hours H [--subset frac25_draw0] [--note ...]

Expects in <arm_dir>: ffm_train_meta.json, results.csv, args.yaml (from the box), and
valid_metrics.json / test_metrics.json (common/score.sh output).
"""

from __future__ import annotations

import argparse
import csv
import json
import math
from pathlib import Path

N_TRAIN = 464
SUBSETS = {"frac25_draw0": 163, "frac25_draw1": 141, "frac50_draw0": 254, "frac50_draw1": 250}


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("arm_dir", type=Path)
    p.add_argument("dph", type=float)
    p.add_argument("gpu")
    p.add_argument("--box-hours", type=float, default=None)
    p.add_argument("--subset", default=None)
    p.add_argument("--note", default="")
    p.add_argument("--predict-imgsz", type=int, default=None, help="default: train imgsz")
    p.add_argument("--no-hf", action="store_true", help="sweep arm: weights not pushed")
    a = p.parse_args()
    tm = json.loads((a.arm_dir / "ffm_train_meta.json").read_text())
    rows = list(csv.DictReader((a.arm_dir / "results.csv").open()))
    key = "metrics/mAP50-95(B)"
    best = max(rows, key=lambda r: 0.9 * float(r[key]) + 0.1 * float(r["metrics/mAP50(B)"]))
    n_img = SUBSETS[a.subset] if a.subset else N_TRAIN
    steps_per_epoch = math.ceil(n_img / tm["batch"])
    meta = {
        "slug": "yolo26m",
        "arm": a.arm_dir.name,
        "upstream": {"repo": "https://github.com/ultralytics/ultralytics", "version": "8.4.21 (PyPI)"},
        "model_id": "yolo26m.pt (COCO-pretrained, Ultralytics release v8.4.0)",
        "arm_definition": "Full fine-tune, published YOLO26m recipe (AdamW, batch 8, nbs 64, linear lrf 0.01, "
                          "warmup 3 ep, Ultralytics default aug) with this arm's overrides.",
        "recipe": {"lr0": tm["lr0"], "lr_mult_vs_published": tm["lr_mult"], "epochs": tm["epochs"],
                   "close_mosaic": tm["close_mosaic"], "imgsz": tm["imgsz"],
                   "mixup": tm.get("mixup", 0.0), "cache": tm.get("cache", "false"), "batch": tm["batch"],
                   "optimizer": "AdamW momentum 0.9 wd 0.0005", "patience": 100, "deterministic": True},
        "seed": tm["seed"],
        "data": tm["data"],
        "subset_id": a.subset,
        "train_images": n_img,
        "image_fraction": n_img / N_TRAIN,
        "trainable_params": tm["trainable_params"],
        "total_params": tm["total_params"],
        "epochs_run": len(rows),
        "selected_epoch": int(float(best["epoch"])),
        "selection": "Ultralytics best.pt = max val fitness (0.9*mAP50-95 + 0.1*mAP50, Ultralytics validator on valid)",
        "native_val_mAP50_95_at_selected": float(best[key]),
        "optimizer_steps_per_epoch": steps_per_epoch,
        "batches_run": steps_per_epoch * len(rows),
        "optimizer_steps_note": "nbs 64 / batch 8 = 8-batch gradient accumulation; optimizer steps = batches_run/8",
        "optimizer_steps": steps_per_epoch * len(rows) // 8,
        "gpu": a.gpu,
        "train_hours": round(tm["train_hours"], 3),
        "box_hours": a.box_hours,
        "cost_usd": round((a.box_hours or tm["train_hours"]) * a.dph, 3),
        "dph": a.dph,
        "predict": f"conf 0.001, max_det 300, imgsz {a.predict_imgsz or tm['imgsz']}, end2end (NMS-free) head; boxes only",
        "predict_imgsz": a.predict_imgsz or tm["imgsz"],
        "hf_repo_private": None if a.no_hf else "ortizeg/ffm-yolo26m-" + a.arm_dir.name,
    }
    for split in ("valid", "test"):
        f = a.arm_dir / f"{split}_metrics.json"
        if f.exists():
            m = json.loads(f.read_text())
            meta[f"{split}_metrics"] = {k: m[k] for k in ("mAP_50_95", "mAP_50", "per_class_ap50") if k in m}
    if a.note:
        meta["notes"] = a.note
    (a.arm_dir / "meta.json").write_text(json.dumps(meta, indent=2))
    print(json.dumps({k: meta[k] for k in ("arm", "selected_epoch", "epochs_run", "cost_usd")}))  # noqa: T201


if __name__ == "__main__":
    main()
