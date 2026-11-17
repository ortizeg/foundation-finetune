"""Write results/mmgdino/<arm>/meta.json from selection.json + local score outputs.

    python models/mmgdino/make_meta.py <arm> <train_hours> <cost_usd> [extra_json]
"""

import json
import sys
from pathlib import Path

arm, hours, cost = sys.argv[1], float(sys.argv[2]), float(sys.argv[3])
base = arm.split("_")[0]  # seed repeats: peft_s1 -> peft
extra = json.loads(sys.argv[4]) if len(sys.argv) > 4 else {}
R = Path(__file__).resolve().parents[2] / "results" / "mmgdino" / arm
sel = json.loads((R / "selection.json").read_text())
a = sel["args"]
up = (Path(__file__).parent / "UPSTREAM").read_text()
arm_def = {
    "peft": "Swin-B image backbone and BERT-base text encoder frozen; trained: input projections, "
            "feature enhancer (deformable self-attn + text self-attn + bi-directional image-text fusion), "
            "text projection, query-selection head, 6-layer decoder, contrastive class heads and box heads.",
    "full": "All parameters trained (Swin-B and BERT at lr x 0.1 of the head lr, AdamW, grad clip 0.1).",
    "mid": "peft + the last Swin-B stage (encoder.layers[3] and its stage4 output norm) trainable at "
           "lr x 0.1; BERT-base text encoder and Swin stages 1-3 frozen.",
}[base]
meta = {
    "slug": "mmgdino",
    "arm": base,
    "run": arm,
    "model_id": "openmmlab-community/mm_grounding_dino_base_all",
    "model": "MM-Grounding-DINO Swin-B (all-data pretraining), HF transformers port",
    "upstream": up.strip().splitlines(),
    "hf_checkpoint": f"ortizeg/ffm-mmgdino-{arm} (private)",
    "arm_definition": arm_def,
    "trainable_params": sel["trainable"],
    "total_params": sel["total"],
    "trainable_fraction": sel["trainable"] / sel["total"],
    "text_prompt": "basketball player. basketball. referee. basketball hoop. jersey number.",
    "image_size": f"train: shortest side random in {a['scales']} (max long side {a['max_size']}) + hflip; "
                  f"eval/test: shortest side {a['eval_short']} (1422x800 for 1920x1080)",
    "epochs_max": int(a["epochs"]),
    "selected_epoch": sel["epoch"],
    "lr": float(a["lr"]),
    "backbone_text_lr_mult": float(a["lr_mult"]) if base in ("full", "mid") else None,
    "batch_size": int(a["bs"]) * int(a["accum"]),
    "optimizer": f"AdamW wd {a['wd']}, warmup {a['warmup_iters']} iters, cosine, clip {a['clip']}, bf16 autocast, "
                 "aux decoder losses on, two-stage encoder loss on",
    "early_stopping": f"val mAP every {a['eval_every']} epochs, patience {a['patience']} evals",
    "seed": int(a["seed"]),
    "gpu": "1x RTX A6000 48GB (vast.ai)",
    "train_hours": hours,
    "cost_usd": cost,
    "val_metrics_monitor_pycocotools": sel["val_coco_map"],
    "val_metrics": json.loads((R / "valid_metrics.json").read_text()),
    "test_metrics": json.loads((R / "test_metrics.json").read_text()),
    "decode": "class score = mean sigmoid over the phrase's tokens (mmdet convention); top-300 over "
              "900 queries x 5 classes; threshold 0.01; no NMS; no tiling",
    "confidence": "real model score (see decode)",
    **extra,
}
(R / "meta.json").write_text(json.dumps(meta, indent=2))
print("wrote", R / "meta.json")  # noqa: T201
