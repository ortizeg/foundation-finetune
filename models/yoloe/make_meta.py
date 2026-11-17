"""Assemble results/yoloe/<arm>/meta.json from the box's run metadata (run locally).

    python models/yoloe/make_meta.py <arm_dir> <dph> <gpu> [--note "..."]

Expects in <arm_dir>: ffm_train_meta.json, results.csv (copied from the box),
valid_metrics.json (common/score.sh output) and test_metrics.json if present.
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

UPSTREAM = {
    "repo": "https://github.com/ultralytics/ultralytics",
    "version": "8.4.163 (PyPI wheel, same version as object-detection-eval's vlm env)",
}
MODEL_ID = {"yoloe": "yoloe-26x-seg.pt -> yoloe-26x.yaml (detection head)",
            "yoloworld": "yolov8x-worldv2.pt"}
ARM_DEF = {
    ("yoloe", "peft"): "Official Ultralytics YOLOE linear probe (YOLOEPETrainer + docs freeze list): "
                       "text embeddings of the 5 class prompts fused into the classifier; only the last "
                       "1x1 conv of each class branch trains (cv3.{0,1,2}.2 and one2one_cv3.{0,1,2}.2).",
    ("yoloe", "full"): "Full fine-tune, YOLOEPETrainer with nothing frozen (docs fine-tune recipe).",
    ("yoloe", "mid"): "Round 2 E4 middle level: YOLOEPETrainer, image backbone (yoloe-26.yaml layers 0-10, "
                      "Conv..SPPF+C2PSA) frozen via Ultralytics freeze=11; neck (11-22) + YOLOEDetect head train "
                      "at the full arm's lr. BN running stats in frozen layers still update (Ultralytics freeze).",
    ("yoloworld", "peft"): "WorldTrainer; backbone + neck (layers 0-21) frozen, CLIP text encoder frozen, "
                           "WorldDetect head (box branch, class-embedding branch, contrastive heads) trains. "
                           "Text embeddings = CLIP ViT-B/32 of the 5 class names.",
    ("yoloworld", "full"): "Full fine-tune with WorldTrainer (CLIP text encoder frozen as upstream always does).",
}


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("arm_dir", type=Path)
    p.add_argument("dph", type=float)
    p.add_argument("gpu")
    p.add_argument("--note", default="")
    a = p.parse_args()
    tm = json.loads((a.arm_dir / "ffm_train_meta.json").read_text())
    rows = list(csv.DictReader((a.arm_dir / "results.csv").open()))
    key = next(k for k in rows[0] if "mAP50-95" in k)
    best = max(rows, key=lambda r: 0.9 * float(r[key]) + 0.1 * float(r[key.replace("mAP50-95", "mAP50")]))
    meta = {
        "slug": "yoloe",
        "arm": a.arm_dir.name,
        "upstream": UPSTREAM,
        "model_id": MODEL_ID[tm["model"]],
        "arm_definition": ARM_DEF[(tm["model"], tm["arm"])],
        "class_prompts": tm["names"],
        "trainable_params": tm["trainable_params"],
        "total_params": tm["total_params"],
        "trainable_fraction": tm["trainable_params"] / tm["total_params"],
        "image_size": tm["imgsz"],
        "epochs_max": tm["epochs"],
        "epochs_run": len(rows),
        "selected_epoch": int(float(best["epoch"])),
        "selection": "Ultralytics best.pt = max val fitness (0.9*mAP50-95 + 0.1*mAP50, Ultralytics validator on valid)",
        "lr0": tm["lr0"],
        "optimizer": "AdamW, wd 0.025, momentum 0.9, cosine off (linear lrf=0.01), warmup 3 ep, close_mosaic 10, AMP",
        "batch": tm["batch"] if a.arm_dir.name != "yoloe_full" else 4,
        "batch_note": "nbs=64: gradients accumulate to a nominal batch of 64 whatever the per-step batch",
        "augmentation": "Ultralytics defaults (mosaic, hsv, fliplr 0.5, scale 0.5, translate 0.1)",
        "seed": 0,
        "gpu": a.gpu,
        "train_hours": round(tm["train_hours"], 3),
        "cost_usd": round(tm["train_hours"] * a.dph, 3),
        "cost_note": "train wall-clock x box $/h; setup/predict overhead is in the plan doc total",
        "predict": f"conf 0.001, max_det 300, imgsz {tm['imgsz']}, per-class NMS IoU 0.7 (YOLOE-26 is end2end, NMS-free); boxes only",
        "confidence": "native detector class score",
        "hf_repo_private": "ortizeg/ffm-yoloe-" + a.arm_dir.name.replace("_", "-"),
    }
    if tm.get("subset"):
        meta["subset"] = tm["subset"]
        meta["subset_id"] = Path(tm["subset_dir"]).name
        meta["image_fraction"] = tm["subset"]["image_fraction"]
        meta["epoch_scale"] = tm["epoch_scale"]
        meta["schedule_note"] = ("E3: epochs, patience, close_mosaic and warmup_epochs divided by the actual image "
                                 "fraction, so total optimizer steps match the full-data 80-epoch run")
    for k in ("patience", "close_mosaic", "warmup_epochs"):
        if k in tm:
            meta[k] = tm[k]
    nb = -(-(tm["subset"]["n_images"] if tm.get("subset") else 464) // tm["batch"])
    meta["optimizer_steps_per_epoch"] = nb
    meta["optimizer_steps_run"] = nb * len(rows)
    meta["optimizer_steps_note"] = "dataloader iterations (per-step batch); nbs=64 accumulation means ~1/4 as many weight updates"
    for split in ("valid", "test"):
        f = a.arm_dir / f"{split}_metrics.json"
        if f.exists():
            m = json.loads(f.read_text())
            meta[f"{split}_metrics"] = {k: m[k] for k in ("mAP_50_95", "mAP_50", "per_class_ap50") if k in m}
    if a.note:
        meta["notes"] = a.note
    (a.arm_dir / "meta.json").write_text(json.dumps(meta, indent=2))
    print(json.dumps({k: meta[k] for k in ("arm", "selected_epoch", "trainable_params", "cost_usd")}))  # noqa: T201


if __name__ == "__main__":
    main()
