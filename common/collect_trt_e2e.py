"""Collect every T4 TensorRT end-to-end timing into results/trt_e2e/summary.json.

    python3 common/collect_trt_e2e.py

Nothing is typed here but where each number lives: latency, accuracy and engine
checks are read from the raw result files. A row without a usable engine is
listed in ``not_timed``.
"""

from __future__ import annotations

import json
from pathlib import Path

RESULTS = Path(__file__).resolve().parents[1] / "results"
E2E = RESULTS / "trt_e2e"


def _read(path: str) -> dict:
    return json.loads((RESULTS / path).read_text())


def _dig(path: str, keys: tuple) -> float:
    node = _read(path)
    for k in keys:
        node = node[k]
    return float(node)


def _pt(path: str, *keys: str) -> tuple[str, tuple]:
    return path, keys or ("reported_median_ms",)


# key, label, input, latency file, path to the latency block, PyTorch ms, PyTorch val,
# TensorRT val, host, cpu, note
def _row(key, label, size, file, block=(), pt=None, val_pt=None, val_trt=None, *,
         host="A", cpu="all", note=""):
    return dict(key=key, label=label, input=size, file=file, block=block, pt=pt,
                val_pt=val_pt, val_trt=val_trt, host=host, cpu=cpu, note=note)


def _det(key, label, size, note=""):
    return _row(key, label, size, f"trt_e2e/det/{key}.json", cpu="10", note=note)


def _scored(key, label, size, file, block, pt, arm, *, cpu="10", note=""):
    return _row(key, label, size, file, block, pt, f"{arm}/valid_metrics.json",
                f"trt_e2e/val/{key}_metrics.json", cpu=cpu, note=note)


def _yolo(key, label, size, arm, pt=None, note=""):
    return _scored(key, label, size, f"trt_e2e/yolo/{key}.json", ("e2e",), pt, arm, note=note)


YOLOE_PT = "yoloe/latency_t4.json"
ROWS = [
    _det("yolo26m_640_pub", "YOLO26m @640 (published)", "640x640"),
    _det("deimm_640_pub", "DEIM-M @640 (published)", "640x640"),
    _det("yoloxm_640_pub", "YOLOX-M @640 (published)", "640x640"),
    _det("rfdetrm_640_pub", "RF-DETR-M @640 (published)", "640x640"),
    _det("damom_640_pub", "DAMO-YOLO-M @640 (published)", "640x640"),
    _det("rtdetrv2m_640_pub", "RT-DETRv2-M @640 (published)", "640x640"),
    _det("deimm_640_e1_lr2", "DEIM-M @640 (e1_lr2)", "640x640"),
    _det("deimm_1280_s0", "DEIM-M @1280 (1280_s0)", "1280x1280"),
    _det("yoloxm_1280_e1_s0", "YOLOX-M @1280 (e1_1280_s0)", "1280x1280"),
    _yolo("yolo26m_1280_s0", "YOLO26m @1280 (1280_s0)", "1280x1280", "yolo26m/yolo26m_1280_s0"),
    _yolo("yoloe_full_640", "YOLOE-26x @640 (full)", "640x640", "yoloe/yoloe_full_640",
          _pt(YOLOE_PT, "runs", "yoloe_full_640", "reported_median_ms")),
    _yolo("yoloe_full", "YOLOE-26x @1280 (full)", "1280x1280", "yoloe/yoloe_full",
          _pt(YOLOE_PT, "runs", "yoloe_full_1280", "reported_median_ms")),
    _yolo("yoloworld_full_nms", "YOLO-World-v2-x @1280 (full)", "1280x1280",
          "yoloe/yoloworld_full",
          _pt(YOLOE_PT, "runs", "yoloworld_full_1280", "reported_median_ms")),
    _yolo("yoloworld_peft_nms", "YOLO-World-v2-x @1280 (peft)", "1280x1280",
          "yoloe/yoloworld_peft"),
    _scored("deimv2_m", "DEIMv2-M (full)", "640x640",
            "trt_e2e/deimv2/deimv2_m_e2e.json", (),
            _pt("deimv2/latency_t4.json", "pytorch_fp16", "DEIMv2-M (full)",
                "reported_median_ms"), "deimv2/full", note="norm layers pinned to fp32"),
    _scored("llmdet_640", "LLMDet-large @640 (peft_640_s0)", "360x640",
            "trt_e2e/llmdet/llmdet_640_e2e.json", (), None, "llmdet/peft_640_s0"),
    _scored("llmdet_native", "LLMDet-large (peft)", "750x1333",
            "trt_e2e/llmdet/llmdet_native_e2e.json", (),
            _pt("llmdet/latency_trt_t4.json", "pytorch_fp16_t4_e2e_median_ms"),
            "llmdet/peft", cpu="all"),
    _scored("mmgd_640", "MM-Grounding-DINO-B @640 (peft_640_s0)", "360x640",
            "trt_e2e/mmgdino/mmgd_640_e2e.json", (), None, "mmgdino/peft_640_s0"),
    _scored("mmgd_native", "MM-Grounding-DINO-B (peft)", "800x1422",
            "trt_e2e/mmgdino/mmgd_native_e2e.json", (),
            _pt("mmgdino/latency_trt_t4.json", "pytorch_fp16_e2e_median_ms"),
            "mmgdino/peft", cpu="all"),
    _scored("owlv2", "OWLv2-L/14 (full)", "1008x1008",
            "trt_e2e/owlv2/e2e_fp16.json", ("cv2pre",),
            _pt("owlv2/latency_t4.json"), "owlv2/full", cpu="all",
            note="cv2 pre-processing; the HF image processor PyTorch used takes about "
                 "420 ms on this host"),
    _scored("sam3", "SAM 3 (full)", "1008x1008", "trt_e2e/sam3/trt_fp16.json", ("e2e",),
            _pt("sam3/latency_trt_t4.json", "pytorch_fp16_reference_ms", "e2e_median"),
            "sam3/full", cpu="all"),
    _row("florence2", "Florence-2-large (full)", "768x768",
         "florence2/trt/latency_trt_t4.json", (),
         None,
         "florence2/full/valid_metrics.json", "florence2/trt/valid_trt_metrics.json"),
    _row("paligemma2_448", "PaliGemma 2 3B-448 (peft)", "448x448",
         "paligemma2/trt/latency_trt_t4_448.json", (), None,
         "paligemma2/peft/valid_metrics.json",
         "paligemma2/trt/valid_448_static_metrics.json", host="B",
         note="fixed-shape decode and prefill profiles"),
    _row("paligemma2_896", "PaliGemma 2 3B-896 (peft_896)", "896x896",
         "paligemma2/trt/latency_trt_t4_896.json", (), None,
         "paligemma2/peft_896/valid_metrics.json",
         "paligemma2/trt/valid_896_metrics.json", host="B",
         note="flexible-shape engine (the fixed-shape build returned NaN)"),
    _row("qwen3vl", "Qwen3-VL 4B (full)", "1920x1088",
         "qwen3vl/trt/latency_trt_t4.json", (), None,
         "qwen3vl/full/valid_metrics.json", "qwen3vl/trt/valid_dynamic_metrics.json",
         note="flexible-shape engine (the fixed-shape build ran out of GPU memory)"),
    _row("smolvlm2", "SmolVLM2-2.2B (peft)", "SigLIP tiles",
         "smolvlm2/trt/latency_trt_t4.json", (), None,
         "smolvlm2/peft/valid_metrics.json", "smolvlm2/trt/valid_metrics.json", host="B",
         note="accuracy is about zero under both runtimes"),
]

# PyTorch end-to-end medians of the VLMs, one latency file per timed arm.
VLM_PYTORCH = {"florence2": "florence2/latency_t4.json",
               "paligemma2_448": "paligemma2/latency_t4.json",
               "paligemma2_896": "paligemma2/latency_t4_896.json",
               "qwen3vl": "qwen3vl/latency_t4.json",
               "smolvlm2": "smolvlm2/latency_t4.json"}

def collect(vlm_pytorch_ms: dict[str, float]) -> dict:
    rows, missing = [], []
    for r in ROWS:
        if not (RESULTS / r["file"]).is_file():
            missing.append(f"{r['key']}: {r['file']}")
            continue
        block = _read(r["file"])
        for k in r["block"]:
            block = block[k]
        out = {"key": r["key"], "label": r["label"], "input": r["input"], "host": r["host"],
               "cpus": r["cpu"], "note": r["note"], "source": r["file"],
               "trt_ms": block["reported_median_ms"], "trt_p90_ms": block["reported_p90_ms"],
               "runs_ms": [x["median_ms"] for x in block["runs"]],
               "passes": block["protocol"]["passes"], "images": block["protocol"]["images"],
               "stable_within_10pct": block["stable_within_10pct"],
               "pytorch_ms": vlm_pytorch_ms.get(r["key"]),
               "val_pytorch": None, "val_trt": None, "ort_check": None}
        if r["pt"]:
            out["pytorch_ms"] = _dig(*r["pt"])
        if r["val_pt"]:
            out["val_pytorch"] = _dig(r["val_pt"], ("mAP_50_95",))
            out["val_trt"] = _dig(r["val_trt"], ("mAP_50_95",))
        if "engine_check_vs_onnxruntime" in block:
            out["ort_check"] = block["engine_check_vs_onnxruntime"]
        rows.append(out)
    return {"protocol": "batch 1, PIL RGB in -> merged5 boxes out, conf 0.25, TensorRT 10.3 "
                        "fp16, Tesla T4; two same-config runs, the second reported",
            "hosts": {"A": "vast.ai T4, Xeon Gold 6134, 10.24-core container quota",
                      "B": "vast.ai T4 (second box)"},
            "rows": rows, "missing": missing}


def main() -> None:
    out = collect({k: _dig(f, ("reported_median_ms",)) for k, f in VLM_PYTORCH.items()})
    (E2E / "summary.json").write_text(json.dumps(out, indent=2) + "\n")
    for r in out["rows"]:
        print(f"{r['key']:22} {r['trt_ms']:10.2f} {r['pytorch_ms'] or 0:10.1f} "  # noqa: T201
              f"{r['val_pytorch'] or 0:.4f} {r['val_trt'] or 0:.4f} {r['stable_within_10pct']}")
    print("missing:", out["missing"])  # noqa: T201


if __name__ == "__main__":
    main()
