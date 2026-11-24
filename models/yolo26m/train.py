"""Train YOLO26m on merged5 (or a clip subset) with the published recipe plus overrides.

    python train.py --name yolo26m_e1_lr1x --lr-mult 1 --seed 0
    python train.py --name yolo26m_1280_s0 --lr-mult 1 --imgsz 1280 --seed 0
    python train.py --name yolo26m_frac25_d0 --data /workspace/data/subsets/frac25_draw0/yolo/data.yaml --epochs 545

Defaults reproduce the taxonomy-ablation merged5 seeds (YOLOX/training_results/taxonomy_ablation/
yolo26m/5c_seed*/5c_seed*.py): yolo26m.pt, 300 ep, 640, batch 8, AdamW lr0 0.000714, momentum 0.9,
warmup_bias_lr 0, everything else Ultralytics 8.4.21 defaults. Only the flags passed change.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

LR0 = 0.000714  # published value (Ultralytics optimizer='auto' for nc=10, pinned)


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--name", required=True)
    p.add_argument("--data", default="/workspace/data/merged5/yolo/data.yaml")
    p.add_argument("--lr-mult", type=float, default=1.0)
    p.add_argument("--epochs", type=int, default=300)
    p.add_argument("--close-mosaic", type=int, default=10)
    p.add_argument("--imgsz", type=int, default=640)
    p.add_argument("--batch", type=int, default=8)
    p.add_argument("--seed", type=int, default=0)
    # 0.0 is the Ultralytics 8.4.21 default (what every earlier arm trained with).
    p.add_argument("--mixup", type=float, default=0.0)
    p.add_argument("--project", default="/workspace/runs")
    # cache='disk' stores decoded, resized images as .npy: same pixels, deterministic, and it removes
    # the JPEG-decode bottleneck that held the 4090 at ~40% util in the E1 sweep (which ran uncached).
    p.add_argument("--cache", default="false", choices=["false", "disk", "ram"])
    args = p.parse_args()

    # The AMP self-check downloads yolo26n.pt; skip it (AMP is known-good on these GPUs).
    import ultralytics.engine.trainer as _tr

    _tr.check_amp = lambda *a, **k: True
    from ultralytics import YOLO

    model = YOLO("/workspace/yolo26m.pt")
    counts: dict = {}

    def on_train_start(trainer) -> None:
        m = trainer.model
        counts["trainable_params"] = sum(q.numel() for q in m.parameters() if q.requires_grad)
        counts["total_params"] = sum(q.numel() for q in m.parameters())
        print("PARAMS", json.dumps(counts), flush=True)  # noqa: T201

    model.add_callback("on_train_start", on_train_start)
    lr0 = round(LR0 * args.lr_mult, 7)
    t0 = time.time()
    model.train(
        data=args.data, epochs=args.epochs, imgsz=args.imgsz, batch=args.batch,
        project=args.project, name=args.name, exist_ok=True, verbose=True,
        seed=args.seed, deterministic=True,
        optimizer="AdamW", lr0=lr0, momentum=0.9, warmup_bias_lr=0.0,
        close_mosaic=args.close_mosaic, mixup=args.mixup, cache=False if args.cache == "false" else args.cache,
    )
    counts["train_hours"] = (time.time() - t0) / 3600
    counts.update(vars(args), lr0=lr0)
    out = Path(args.project) / args.name / "ffm_train_meta.json"
    out.write_text(json.dumps(counts, indent=2))
    print("DONE", json.dumps(counts), flush=True)  # noqa: T201


if __name__ == "__main__":
    main()
