"""Write results/llmdet/<run>/meta.json from the run's history.json + local score outputs.

  python models/llmdet/make_meta.py <run> --arm peft --gpu "A100 PCIe 80GB" --dph 0.894 \
      --cost-note "..."
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]

ARMS = {
    "peft": "Swin-L image backbone (model.backbone) and BERT text encoder (model.text_backbone) "
            "frozen and kept in eval mode; trained: input projections/neck, fusion encoder, "
            "decoder, query embeddings, text projection, class/box heads (incl. two-stage "
            "encoder heads).",
    "full": "All parameters trainable; backbone + text encoder at 0.1x lr; AdamW wd 0.05; "
            "Swin drop-path linearly 0 -> 0.2.",
    "mid": "peft plus Swin-L stage 4 trainable at 0.1x lr (encoder.layers.3 blocks, the "
           "patch-merging layer feeding it = encoder.layers.2.downsample, and "
           "hidden_states_norms.stage4); stages 1-3, patch embed and BERT frozen; backbone "
           "kept in eval mode; AdamW wd 1e-4, no drop-path.",
}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("run")
    ap.add_argument("--arm", required=True)
    ap.add_argument("--gpu", required=True)
    ap.add_argument("--dph", type=float, required=True)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--hf-repo", required=True)
    ap.add_argument("--notes", default="")
    ap.add_argument("--subset", default="", help="E3 subset id, e.g. frac25_draw0")
    ap.add_argument("--subset-json", type=Path, default=None,
                    help="local copy of /workspace/data/subsets/<id>/subset.json")
    ap.add_argument("--round", default="1")
    a = ap.parse_args()
    d = ROOT / "results" / "llmdet" / a.run
    h = json.loads((d / "history.json").read_text())
    args = h["args"]
    hours = h["train_hours"]
    meta = {
        "model": "LLMDet-large (Swin-L), HF transformers port",
        "model_id": "iSEE-Laboratory/llmdet_large",
        "upstream": {"repo": "https://github.com/iSEE-Laboratory/LLMDet",
                     "code_path": "transformers==4.57.1 MMGroundingDinoForObjectDetection "
                                  "(no upstream mmdet clone); kernels==0.10.5 "
                                  "kernels-community/deformable-detr@a4431ff2"},
        "prompt": "player . ball . referee . rim . number .",
        "arm": a.arm,
        "arm_definition": ARMS[a.arm],
        "trainable_params": h["trainable"],
        "total_params": h["total"],
        "trainable_fraction": h["trainable"] / h["total"],
        "image_size": {"train_short_side": args["scales"], "test_short_side": args["test_short"],
                       "long_cap": args["long_cap"]},
        "augmentation": "horizontal flip p=0.5, multi-scale short side",
        "optimizer": f"AdamW lr {args['lr']} (backbone/text x{args['slow_mult']} in full), "
                     f"wd {args['wd']}, cosine with {args['warmup']} warmup steps, "
                     f"grad clip {args['clip']}, bf16 autocast",
        "batch": f"{args['batch']} x accum {args['accum']} = "
                 f"{int(args['batch']) * int(args['accum'])}",
        "epochs_max": int(args["epochs"]),
        "epochs_run": len(h["history"]),
        "early_stop_rule": "lead's rule: stop when val mAP@50:95 has not improved for 5 "
                           f"consecutive epochs, or at the epoch cap ({args['epochs']}; cosine "
                           "schedule spans the cap)"
                           + (f"; patience may not stop before epoch {args['min_epochs']} "
                              "(E3 step floor: 60% of the full seed-0 peft run's 2088 steps)"
                              if int(args.get("min_epochs", 0) or 0) else ""),
        "steps_per_epoch": h.get("steps_per_epoch"),
        "optimizer_steps": h.get("opt_steps"),
        "n_train_images": h.get("n_train_images", 464),
        "subset": a.subset or "full",
        "subset_info": json.loads(a.subset_json.read_text()) if a.subset_json else None,
        "train_image_fraction": h.get("n_train_images", 464) / 464,
        "round": a.round,
        "selected_epoch": h["best_epoch"],
        "selection": "best val mAP@50:95 (pycocotools monitor, maxDets 300) over epochs",
        "seed": a.seed,
        "gpu": a.gpu,
        "train_hours": round(hours, 3),
        "cost_usd_train_compute": round(hours * a.dph, 2),
        "dph": a.dph,
        "decode": "closed-set: per-class score = mean sigmoid over the class phrase's tokens; "
                  "top 300 (query, class) pairs with score >= 0.01; no NMS; real model scores",
        "val_metrics": json.loads((d / "valid_metrics.json").read_text()),
        "test_metrics": json.loads((d / "test_metrics.json").read_text()),
        "val_history": [{k: r[k] for k in ("epoch", "loss", "val_map", "val_map50")}
                        for r in h["history"]],
        "hf_repo": a.hf_repo,
        "notes": a.notes,
    }
    (d / "meta.json").write_text(json.dumps(meta, indent=2) + "\n")
    print(json.dumps({k: meta[k] for k in ("selected_epoch", "epochs_run", "train_hours")}))


if __name__ == "__main__":
    main()
