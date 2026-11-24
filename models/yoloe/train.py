"""Fine-tune YOLOE-26x or YOLO-World-v2-x on merged5 (box-only detection).

    python models/yoloe/train.py --model yoloe --arm peft --epochs 40
    python models/yoloe/train.py --model yoloworld --arm full --epochs 80

Arms:
- yoloe/peft: the official Ultralytics YOLOE linear probe. YOLOEPETrainer fuses
  the text embeddings of our 5 class names into the classifier, and everything
  is frozen except the last 1x1 conv of each class branch (cv3.i.2 and
  one2one_cv3.i.2), exactly the freeze list from the Ultralytics YOLOE docs
  ("linear probing"), extended to the end2end one2one branch YOLOE-26 has.
- yoloe/full: same trainer, nothing frozen (the docs' fine-tune recipe).
- yoloworld/peft: WorldTrainer (text embeddings of our 5 names from CLIP, text
  encoder frozen as always); backbone + neck frozen, the WorldDetect head trained.
- yoloworld/full: WorldTrainer, nothing frozen.
- yoloe/mid (round 2, E4): YOLOEPETrainer with the image backbone (layers
  0..10 of yoloe-26.yaml, through C2PSA) frozen; neck + head train.

Round 2, E3: ``--subset /workspace/data/subsets/frac25_draw0`` trains on a
clip-grouped subset (val/test stay full). Every epoch-denominated setting
(epochs, patience, close_mosaic, warmup_epochs) is divided by the subset's
actual image fraction, so the total optimizer steps match the full-data run.

Training is detection-only: YOLOE starts from yoloe-26x.yaml loaded with the
yoloe-26x-seg.pt weights (masks are never scored and merged5 has no polygons).
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

from common_cfg import IMGSZ, MODELS, write_data_yaml


def yoloe_probe_freeze(model) -> list[str]:
    """Docs freeze list: all but the last conv of the class branches."""
    head_index = len(model.model.model) - 1
    freeze = [str(i) for i in range(head_index)]
    for name, _ in model.model.model[-1].named_children():
        if "cv3" not in name:
            freeze.append(f"{head_index}.{name}")
    for branch in ("cv3", "one2one_cv3"):
        for i in range(3):
            freeze += [f"{head_index}.{branch}.{i}.0", f"{head_index}.{branch}.{i}.1"]
    return freeze


# yoloe-26.yaml backbone = layers 0..10 (Conv .. SPPF, C2PSA); the neck starts at 11.
YOLOE_BACKBONE_LAYERS = 11


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--model", choices=list(MODELS), required=True)
    p.add_argument("--arm", choices=["peft", "full", "mid"], required=True)
    p.add_argument("--epochs", type=int, default=60)
    p.add_argument("--batch", type=int, default=8)
    p.add_argument("--lr0", type=float, default=None)
    p.add_argument("--patience", type=int, default=20)
    p.add_argument("--fraction", type=float, default=1.0)
    p.add_argument("--name", default=None)
    p.add_argument("--project", default="/workspace/runs")
    p.add_argument("--workers", type=int, default=6)
    p.add_argument("--imgsz", type=int, default=IMGSZ)
    p.add_argument("--subset", type=Path, default=None, help="round-2 subset dir (E3)")
    args = p.parse_args()

    # The AMP self-check downloads yolo26n.pt from GitHub, which the box could
    # not reach (curl hung for minutes). AMP is known-good on an RTX 4090: skip it.
    import ultralytics.engine.trainer as _tr

    _tr.check_amp = lambda *a, **k: True

    cfg = MODELS[args.model]
    name = args.name or f"{args.model}_{args.arm}"
    subset = None
    if args.subset is not None:
        subset = json.loads((args.subset / "subset.json").read_text())
        train_dir = (args.subset / "yolo" / "images" / "train").resolve()
        data = write_data_yaml(args.model, Path(f"/workspace/data_{args.model}_{args.subset.name}.yaml"),
                               train=str(train_dir))
        scale = 1.0 / subset["image_fraction"]
    else:
        data = write_data_yaml(args.model, Path(f"/workspace/data_{args.model}.yaml"))
        scale = 1.0
    lr0 = args.lr0 if args.lr0 is not None else (1e-3 if args.arm == "peft" else 2e-4)
    epochs = round(args.epochs * scale)
    patience = round(args.patience * scale)
    close_mosaic = round(10 * scale)
    warmup_epochs = 3.0 * scale

    common = dict(
        data=str(data), epochs=epochs, imgsz=args.imgsz, batch=args.batch,
        optimizer="AdamW", lr0=lr0, weight_decay=0.025, momentum=0.9,
        warmup_bias_lr=0.0, warmup_epochs=warmup_epochs, close_mosaic=close_mosaic,
        patience=patience, seed=0,
        deterministic=False, workers=args.workers, cache="ram", device=0,
        project=args.project, name=name, exist_ok=True, plots=False,
        fraction=args.fraction,
    )

    if args.model == "yoloe":
        from ultralytics import YOLOE
        from ultralytics.models.yolo.yoloe import YOLOEPETrainer

        model = YOLOE(cfg["det_yaml"]).load(cfg["weights"])
        extra = {"trainer": YOLOEPETrainer}
        if args.arm == "peft":
            extra["freeze"] = yoloe_probe_freeze(model)
        elif args.arm == "mid":
            extra["freeze"] = YOLOE_BACKBONE_LAYERS
    else:
        from ultralytics import YOLOWorld

        model = YOLOWorld(cfg["weights"])
        extra = {}
        if args.arm == "peft":
            head_index = len(model.model.model) - 1
            extra["freeze"] = [str(i) for i in range(head_index)]

    counts: dict = {}

    def on_train_start(trainer) -> None:
        m = trainer.model
        counts["trainable_params"] = sum(p.numel() for p in m.parameters() if p.requires_grad)
        counts["total_params"] = sum(p.numel() for p in m.parameters())
        print("PARAMS", json.dumps(counts), flush=True)  # noqa: T201

    model.add_callback("on_train_start", on_train_start)
    t0 = time.time()
    model.train(**common, **extra)
    counts["train_hours"] = (time.time() - t0) / 3600
    counts.update(model=args.model, arm=args.arm, lr0=lr0, epochs=epochs,
                  batch=args.batch, imgsz=args.imgsz, names=cfg["names"],
                  freeze=extra.get("freeze"), patience=patience, close_mosaic=close_mosaic,
                  warmup_epochs=warmup_epochs, epoch_scale=scale, subset=subset,
                  subset_dir=str(args.subset) if args.subset else None)
    out = Path(args.project) / name / "ffm_train_meta.json"
    out.write_text(json.dumps(counts, indent=2))
    print("DONE", json.dumps({k: v for k, v in counts.items() if k != "freeze"}), flush=True)  # noqa: T201


if __name__ == "__main__":
    main()
