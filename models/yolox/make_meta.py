"""Assemble results/yolox/<arm>/meta.json (run locally).

    python models/yolox/make_meta.py <arm_dir> --seed 0 --predict-size 1280 --train-input 1600 \
        --multiscale-range 10 --batch 16 --selected-epoch 180 --native-val-ap 0.70 \
        --train-hours 1.2 --gpu "A100 SXM4 80GB" --dph 1.17 --box-hours 1.5 [--cost-usd X] [--note ...]

Expects valid_metrics.json / test_metrics.json (common/score.sh output) in <arm_dir>.
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

N_TRAIN = 464
EPOCHS = 200


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("arm_dir", type=Path)
    p.add_argument("--seed", type=int, required=True)
    p.add_argument("--predict-size", type=int, required=True)
    p.add_argument("--train-input", type=int, required=True)
    p.add_argument("--multiscale-range", type=int, required=True)
    p.add_argument("--batch", type=int, default=16)
    p.add_argument("--selected-epoch", type=int, required=True)
    p.add_argument("--native-val-ap", type=float, required=True)
    p.add_argument("--train-hours", type=float, required=True)
    p.add_argument("--gpu", required=True)
    p.add_argument("--dph", type=float, required=True)
    p.add_argument("--box-hours", type=float, default=None)
    p.add_argument("--cost-usd", type=float, default=None)
    p.add_argument("--hf-repo", default=None)
    p.add_argument("--provenance", default=None)
    p.add_argument("--note", default="")
    a = p.parse_args()
    lo, hi = (a.train_input // 32 - a.multiscale_range) * 32, (a.train_input // 32 + a.multiscale_range) * 32
    steps = math.ceil(N_TRAIN / a.batch)  # YOLOX max_iter = len(train_loader)
    lr = 0.0004 / 64.0 * a.batch
    meta = {
        "slug": "yolox",
        "arm": a.arm_dir.name,
        "upstream": {"repo": "https://github.com/ortizeg/YOLOX (fork of Megvii-BaseDetection/YOLOX)",
                     "version": "branch feat/taxonomy-ablation @ 8d71c7f (training code 64c55e2)"},
        "model_id": "yolox_m.pth (official COCO, release 0.1.1rc0, sha256 60076992...)",
        "arm_definition": "Full fine-tune, published YOLOX-M basketball recipe "
                          "(exps/default/yolox_m_basketball_merged5_adamw.py) on merged5; no lr sweep.",
        "recipe": {
            "exp": "exps/default/yolox_m_basketball_merged5_adamw.py",
            "train_input_size": a.train_input, "multiscale_range": a.multiscale_range,
            "train_sizes_px": [lo, hi], "test_size_for_selection": a.train_input,
            "predict_size": a.predict_size, "epochs": EPOCHS, "warmup_epochs": 10, "no_aug_epochs": 30,
            "eval_interval": 5, "batch": a.batch,
            "lr": lr, "lr_rule": "basic_lr_per_img 6.25e-6 x batch (YOLOX linear scaling)",
            "optimizer": "AdamW wd 0.05 (BN/bias no wd), yoloxwarmcos min_lr_ratio 0.05, EMA",
            "aug": "mosaic 1.0 scale 0.5-1.5, mixup 0.5 scale 0.5-1.5, hsv 1.0, flip 0.5, degrees 10, "
                   "translate 0.2, shear 2",
            "fp16": True, "cache": "ram",
        },
        "seed": a.seed,
        "seed_note": "YOLOX 'seed N' opt seeds init/sampler/multiscale; dataloader workers reseed from uuid4, "
                     "so augmentation is not reproducible",
        "data": "merged5 (YOLOX scripts/build_basketball_datasets.py from the Roboflow export)",
        "train_images": N_TRAIN,
        "trainable_params": 25_282_000,
        "total_params": 25_282_000,
        "params_note": "YOLOX model summary: Params 25.28M (5-class head)",
        "epochs_run": EPOCHS,
        "selected_epoch": a.selected_epoch,
        "selection": f"YOLOX best_ckpt.pth = max val COCO AP@50:95 (EMA weights, YOLOX COCOEvaluator at "
                     f"test_size {a.train_input}, conf 0.01, nms 0.65, every 5 epochs + last 30)",
        "native_val_AP50_95_at_selected": a.native_val_ap,
        "optimizer_steps_per_epoch": steps,
        "optimizer_steps": steps * EPOCHS,
        "gpu": a.gpu,
        "train_hours": round(a.train_hours, 3),
        "box_hours": a.box_hours,
        "cost_usd": a.cost_usd if a.cost_usd is not None else round((a.box_hours or a.train_hours) * a.dph, 3),
        "dph": a.dph,
        "predict": f"object-detection-eval YOLOXDetector equivalent (models/yolox/predict.py): top-left letterbox "
                   f"{a.predict_size}, pad 114, BGR 0-255; obj*cls > 0.01; per-class greedy NMS IoU 0.45; no max-det",
        "hf_repo_private": a.hf_repo,
    }
    if a.provenance:
        meta["provenance"] = a.provenance
    for split in ("valid", "test"):
        f = a.arm_dir / f"{split}_metrics.json"
        if f.exists():
            m = json.loads(f.read_text())
            meta[f"{split}_metrics"] = {k: m[k] for k in ("mAP_50_95", "mAP_50", "per_class_ap50") if k in m}
    if a.note:
        meta["notes"] = a.note
    (a.arm_dir / "meta.json").write_text(json.dumps(meta, indent=2))
    print(json.dumps({k: meta[k] for k in ("arm", "selected_epoch", "cost_usd")}))  # noqa: T201


if __name__ == "__main__":
    main()
