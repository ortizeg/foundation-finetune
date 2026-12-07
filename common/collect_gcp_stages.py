"""Collect the GCP T4 stage-breakdown timings into results/trt_e2e_gcp/summary.json.

    python3 common/collect_gcp_stages.py

Reads results/trt_e2e_gcp/vm*/<row>.json (written by common/det_e2e.py). Nothing typed
here but row labels: every time is read from the raw files. The anchor row
(YOLO26m @640) ran on every VM, so its spread is the VM-to-VM noise floor.
"""

from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1] / "results" / "trt_e2e_gcp"
ANCHOR = "yolo26m_640_pub"
# key, label, group
LABELS = {
    "yolo26m_640_pub": ("YOLO26m", "640"), "yoloxm_640_pub": ("YOLOX-M", "640"),
    "damom_640_pub": ("DAMO-YOLO-M", "640"), "rfdetrm_640_pub": ("RF-DETR-M", "640"),
    "deimm_640_pub": ("DEIM-M", "640"), "deimm_640_e1_lr2": ("DEIM-M (e1_lr2)", "640"),
    "rtdetrv2m_640_pub": ("RT-DETRv2-M", "640"),
    "yoloxm_1280_e1_s0": ("YOLOX-M", "1280"), "deimm_1280_s0": ("DEIM-M", "1280"),
    "yoloxm_640_pub_nms": ("YOLOX-M, GPU NMS", "640"),
    "damom_640_pub_nms": ("DAMO-YOLO-M, GPU NMS", "640"),
    "rtmdetm_640_pub_nms": ("RTMDet-M, GPU NMS", "640"),
    "yoloxm_1280_e1_s0_nms": ("YOLOX-M, GPU NMS", "1280"),
    "deimm_640_pub_cv2pre": ("DEIM-M, cv2 resize", "640"),
    "rtdetrv2m_640_pub_cv2pre": ("RT-DETRv2-M, cv2 resize", "640"),
    "deimm_1280_s0_cv2pre": ("DEIM-M, cv2 resize", "1280"),
}


def main() -> None:
    rows, anchors, cpus = [], {}, {}
    for f in sorted(ROOT.glob("vm*/*.json")):
        if f.name == "summary.json" or f.stem not in LABELS:
            continue
        vm = f.parent.name
        d = json.loads(f.read_text())
        s = d["stages"]
        cpus[vm] = (f.parent / "cpu.txt").read_text().split(":")[-1].strip()
        if f.stem == ANCHOR:
            anchors[vm] = d["reported_median_ms"]
        label, size = LABELS[f.stem]
        chk = d["engine_check_vs_onnxruntime"]
        rows.append({"key": f.stem, "label": label, "input": size, "vm": vm,
                     "median_ms": d["reported_median_ms"], "p90_ms": d["reported_p90_ms"],
                     "mean_ms": s["total_mean_ms"], "pre_ms": s["pre"]["mean_ms"],
                     "engine_ms": s["engine"]["mean_ms"], "post_ms": s["post"]["mean_ms"],
                     "other_ms": s["other_mean_ms"], "runs_ms": [r["median_ms"] for r in d["runs"]],
                     "stable_within_10pct": d["stable_within_10pct"], "check": chk,
                     "graft": f.stem.endswith("_nms"), "cv2_resize": f.stem.endswith("cv2pre"),
                     "source": str(f.relative_to(ROOT.parents[0]))})
    # The anchor ran on every VM: report the mean over VMs as its one row (range in the summary).
    arows = [r for r in rows if r["key"] == ANCHOR]
    rows = [r for r in rows if r["key"] != ANCHOR]
    if arows:
        agg = dict(arows[0])
        for k in ("median_ms", "p90_ms", "mean_ms", "pre_ms", "engine_ms", "post_ms", "other_ms"):
            agg[k] = sum(r[k] for r in arows) / len(arows)
        agg.update(vm=f"mean of {len(arows)} VMs", runs_ms=[], stable_within_10pct=all(
            r["stable_within_10pct"] for r in arows))
        rows.append(agg)
    out = {"protocol": "batch 1, PIL RGB in -> merged5 boxes out, conf 0.25, TensorRT 10.3 fp16, "
                       "Tesla T4, GCP n1-standard-8 (dedicated, on demand); second run reported; "
                       "stage times are means over the reported run's images",
           "anchor": {"key": ANCHOR, "median_ms_per_vm": anchors,
                      "spread_pct": 100 * (max(anchors.values()) - min(anchors.values()))
                      / min(anchors.values())},
           "cpus": cpus, "rows": rows}
    (ROOT / "summary.json").write_text(json.dumps(out, indent=2) + "\n")
    print("anchor", {k: round(v, 1) for k, v in anchors.items()}, round(out["anchor"]["spread_pct"], 1), "%")


if __name__ == "__main__":
    main()
