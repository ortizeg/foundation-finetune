"""Assemble results/llmdet/latency_trt_t4.json from the on-box outputs + local valid scores.

  python models/llmdet/trt/assemble.py --indir results/llmdet/trt --tags fp16[,fp16_fp32ln]
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--indir", type=Path, required=True)
    ap.add_argument("--tags", default="fp16")
    ap.add_argument("--reported", default="fp16")
    ap.add_argument("--notes", default="")
    ap.add_argument("--extra", type=Path, default=None, help="json merged in at top level")
    a = ap.parse_args()
    meta = json.loads((ROOT / "results/llmdet/peft/meta.json").read_text())
    pt_val = meta["val_metrics"]["mAP_50_95"]
    variants = {}
    for tag in a.tags.split(","):
        gpu = json.loads((a.indir / f"{tag}_gpu.json").read_text())
        ep = a.indir / f"{tag}_e2e.json"
        e2e = json.loads(ep.read_text()) if ep.exists() else None
        val = json.loads((a.indir / f"{tag}_valid_metrics.json").read_text())
        v = val.get("mAP_50_95", val.get("map"))
        variants[tag] = {
            "fp32_layers": gpu.get("fp32_layers", []),
            "gpu_compute": {"runs": gpu["runs"], "reported_median_ms": gpu["runs"][-1]["median_ms"],
                            "reported_p99_ms": gpu["runs"][-1]["p99_ms"]},
            "e2e": None if e2e is None else {"protocol": e2e["protocol"],
                    "runs": e2e["runs"], "stable_within_10pct": e2e["stable_within_10pct"],
                    "reported_median_ms": e2e["reported_median_ms"],
                    "reported_p90_ms": e2e["reported_p90_ms"], "environment": e2e["environment"],
                    "measured_at": e2e["measured_at"]},
            "val_map_50_95_trt": v,
            "val_metrics_trt": val,
            "delta_map_pt_vs_pytorch": round((v - pt_val) * 100, 2),
            "trt_version": gpu["trt_version"], "gpu": gpu["gpu"], "onnx": gpu["onnx"],
        }
    rep = variants[a.reported]
    out = {
        "model": "LLMDet-large fine-tuned (peft, seed 0; ortizeg/ffm-llmdet-peft)",
        "runtime": f"TensorRT {rep['trt_version']} (pip tensorrt-cu12), fp16",
        "gpu": rep["gpu"],
        "input": "pixel_values 1x3x750x1333 float32 (1920x1080 frames, short 800 / cap 1333, "
                 "ImageNet-normalised outside the engine) + orig_target_sizes 1x2 int64 [w,h]",
        "engine_scope": "to-boxes: Swin-L backbone, neck, text projection, fusion encoder, "
                        "two-stage query selection, decoder, class/box heads, closed-set decode "
                        "(sigmoid over prompt tokens, mean per class phrase, top-300 (query, "
                        "class) pairs, cxcywh->xyxy scaled to orig size + clamp). Outside: "
                        "PIL decode, resize/normalise (torch on GPU), score threshold on host.",
        "baked_constants": "BERT text-encoder output (last_hidden_state) for the fixed prompt "
                           "'player . ball . referee . rim . number .', token ids / attention "
                           "and phrase masks, class<-token map. No text encoder in the engine.",
        "deformable_attention": "HF pure-PyTorch grid_sample path -> ONNX GridSample (opset 17); "
                                "no plugin",
        "reported_variant": a.reported,
        "gpu_compute_median_ms": rep["gpu_compute"]["reported_median_ms"],
        "gpu_compute_p99_ms": rep["gpu_compute"]["reported_p99_ms"],
        "e2e_median_ms": rep["e2e"]["reported_median_ms"],
        "e2e_p90_ms": rep["e2e"]["reported_p90_ms"],
        "val_map_50_95_pytorch": pt_val,
        "val_map_50_95_trt": rep["val_map_50_95_trt"],
        "delta_map_pt": rep["delta_map_pt_vs_pytorch"],
        "pytorch_fp16_t4_e2e_median_ms": 734.93,
        "variants": variants,
        "notes": a.notes,
    }
    if a.extra:
        out.update(json.loads(a.extra.read_text()))
    p = ROOT / "results/llmdet/latency_trt_t4.json"
    p.write_text(json.dumps(out, indent=2))
    print(json.dumps({k: out[k] for k in ("gpu_compute_median_ms", "e2e_median_ms",
                                          "val_map_50_95_trt", "delta_map_pt")}))


if __name__ == "__main__":
    main()
