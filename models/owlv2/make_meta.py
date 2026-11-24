"""Build results/owlv2/<arm>/meta.json from a run's summary.json (run locally).

  python make_meta.py <arm> <summary.json> <gpu> <train_hours> <cost_usd> [notes]
"""

import json
import sys
from pathlib import Path

arm, summ, gpu, hours, cost = sys.argv[1:6]
notes = sys.argv[6] if len(sys.argv) > 6 else ""
s = json.loads(Path(summ).read_text())
out = Path(__file__).resolve().parents[2] / "results" / "owlv2" / arm
vm = out / "valid_metrics.json"
arm_def = {
    "peft": "ViT-L/14 vision tower and CLIP text tower frozen; trained: detector final layer_norm, "
            "class_head (dense0 + logit_shift + logit_scale), box_head, objectness_head",
    "mid": "peft + the last 6 of the 24 ViT-L/14 encoder layers (layers 18-23) and the vision "
           "post-layernorm at the vision lr; embeddings, pre-LN, layers 0-17 and the text tower frozen",
    "full": "peft + the entire vision tower (embeddings, 24 encoder layers, pre/post layernorm) at a "
            "low lr; text tower frozen (5 prompt embeddings fixed)",
}[arm]
meta = {
    "upstream": "https://github.com/huggingface/transformers (Owlv2ForObjectDetection)",
    "upstream_version": "transformers==4.51.3 (pip; same as the zero-shot row)",
    "model_id": s["base_model"],
    "hf_repo": f"ortizeg/ffm-owlv2-{arm} (private)",
    "arm": arm,
    "arm_definition": arm_def,
    "trainable_params": s["trainable_params"],
    "total_params": s["total_params"],
    "trainable_fraction": s["trainable_params"] / s["total_params"],
    "prompts": s["prompts"],
    "image_size": "1008x1008 (OWLv2-L/14 native: processor pads to square bottom/right, resizes to 1008; 72x72=5184 tokens)",
    "epochs": s["epochs"],
    "selected_epoch": s["best_epoch"],
    "batch_size": s["bs"],
    "lr": {"heads": s["lr_head"], "vision_tower": s["lr_backbone"]},
    "weight_decay": {"heads": s["wd_head"], "vision_tower": s["wd_backbone"]},
    "schedule": "AdamW, linear warmup 5% then cosine to 0, grad clip 1.0",
    "loss": "Hungarian matching (cost 2*focal-cls + 5*L1 + 2*GIoU) + sigmoid focal cls (a=0.25,g=2) "
            "over the 5 text queries, L1, GIoU, focal objectness; weights " + json.dumps(s["loss"]),
    "augmentation": "horizontal flip p=0.5 (applied before the processor pads)",
    "precision": "peft: frozen fp32 backbone tokens cached as fp16; full: bf16 autocast backbone, "
                 "heads fp32; predictions fp32",
    "decode": "per (token, class) sigmoid score >= 0.01, top 300; class-wise NMS iou="
              f"{s['nms_iou']} (chosen on val); boxes * max(W,H) as transformers' _scale_boxes",
    "tiling": "none (the zero-shot row uses 2x2 tiles + full frame; fine-tuned rows use the full frame only)",
    "gpu": gpu,
    "train_hours": float(hours),
    "cost_usd": float(cost),
    "seed": s["seed"],
    "val_metrics": json.loads(vm.read_text()) if vm.exists() else None,
    "val_map_monitor_pycocotools": s["best_val_map_monitor"],
    "notes": notes,
}
(out / "meta.json").write_text(json.dumps(meta, indent=2) + "\n")
print(f"wrote {out / 'meta.json'}")
