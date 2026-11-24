"""Write results/deimm/<arm>/meta.json after finish_local.sh.

    python make_meta.py <arm> --cfg deimm_bball_lr1 --seed 0 --imgsz 640 --dph 0.47 --box-hours 1.1 [--note ...]
"""

import argparse
import json
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
RECIPES = {
    "lr1": "published DEIM-M recipe: AdamW lr 4e-4, backbone 4e-5, wd 1e-4; 120 ep, warmup 50 it, flat to 64, last 16 at min lr; mosaic/mixup [4,49], aug+multiscale stop 90",
    "lr05": "published recipe with lr x0.5: lr 2e-4, backbone 2e-5",
    "lr2": "published recipe with lr x2: lr 8e-4, backbone 8e-5",
    "long": "published recipe (lr x1), schedule x4/3: 160 ep, flat to 85, last 21 at min lr; mosaic/mixup [4,65], aug+multiscale stop 120",
}

ap = argparse.ArgumentParser()
ap.add_argument("arm")
ap.add_argument("--cfg", required=True)
ap.add_argument("--seed", type=int, required=True)
ap.add_argument("--imgsz", type=int, required=True)
ap.add_argument("--dph", type=float, required=True)
ap.add_argument("--box-hours", type=float, required=True)
ap.add_argument("--note", default="")
a = ap.parse_args()

d = REPO / "results" / "deimm" / a.arm
sel = json.loads((d / "selection.json").read_text())
key = a.cfg.replace("deimm_bball_", "").replace("1280_", "")
iters_per_epoch = 464 // 16  # drop_last
meta = {
    "model": "DEIM (D-FINE) M, HGNetv2-B2",
    "arm": a.arm,
    "experiment": "E2 resolution parity (1280)" if a.imgsz == 1280 else "E1 equal-effort",
    "config": f"models/deimm/configs/{a.cfg}.yml",
    "recipe": RECIPES[key],
    "seed": a.seed,
    "image_size": a.imgsz,
    "train_subset": "full merged5 train (464 images, fraction 1.0)",
    "num_classes": 5,
    "taxonomy_note": "published DEIM-M trained on the raw 10-class export; this run trains on merged5 (ids 0..4). The object-detection-eval taxonomy ablation (YOLOX-M, YOLO26m, 3 seeds) found 10c vs merged5 training within seed noise.",
    "init_checkpoint": "DEIM-D-FINE-M COCO (gdrive 18Lj2a6UN6k_n_UzqnJyiaiLGpDzQQit8, sha256 2b6cd058...19bc)",
    "upstream": {"repo": "https://github.com/ShihuaHuang95/DEIM", "commit": "09d35d53d39ee3145a1e61e3a989b28b9468d1dd"},
    "trainable_params": sel.get("n_parameters"),
    "total_params": sel.get("n_parameters"),
    "epochs_run": sel["epochs_run"],
    "optimizer_steps": sel["epochs_run"] * iters_per_epoch,
    "selected_epoch": sel["selected_epoch"],
    "selected_checkpoint": sel["checkpoint"],
    "selection": "max upstream val mAP@50:95 over all epochs (best_stg1 < stop_epoch <= best_stg2); val only",
    "selected_val_map_upstream_eval": sel["selected_val_map_upstream_eval"],
    "decode": "upstream deploy postprocessor, top-300 queries, conf >= 0.01, no NMS",
    "gpu": (d / "gpu.txt").read_text().strip(),
    "train_seconds": int((d / "train_time.txt").read_text().split()[1]),
    "box_hours": a.box_hours,
    "dph": a.dph,
    "cost_usd": round(a.box_hours * a.dph, 2),
    "hf_repo": f"ortizeg/ffm-deimm-{a.arm}",
    "val_metrics": json.loads((d / "valid_metrics.json").read_text()),
    "test_metrics": json.loads((d / "test_metrics.json").read_text()),
    "notes": a.note,
}
(d / "meta.json").write_text(json.dumps(meta, indent=2))
print(d / "meta.json", meta["val_metrics"]["mAP_50_95"], meta["test_metrics"]["mAP_50_95"])  # noqa: T201
