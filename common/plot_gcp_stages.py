"""Stacked stage-breakdown figure from results/trt_e2e_gcp/summary.json.

    python common/plot_gcp_stages.py   (needs matplotlib; writes stages.png / stages.svg)
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import Patch  # noqa: E402

ROOT = Path(__file__).resolve().parents[1] / "results" / "trt_e2e_gcp"
STAGES = [("pre_ms", "Pre-processing (CPU)", "#E69F00"), ("engine_ms", "TensorRT engine (copy + GPU)", "#0072B2"),
          ("post_ms", "Post-processing (CPU)", "#CC79A7"), ("other_ms", "Other (RGB→BGR, Python)", "#BBBBBB")]
ORDER_640 = ["yolo26m_640_pub", "yoloxm_640_pub", "yoloxm_640_pub_nms", "damom_640_pub", "damom_640_pub_nms",
             "rtmdetm_640_pub_nms", "rfdetrm_640_pub", "deimm_640_pub", "deimm_640_pub_cv2pre",
             "rtdetrv2m_640_pub", "rtdetrv2m_640_pub_cv2pre"]
ORDER_1280 = ["yoloxm_1280_e1_s0", "yoloxm_1280_e1_s0_nms", "deimm_1280_s0", "deimm_1280_s0_cv2pre"]


def panel(ax, rows: list[dict], title: str, xmax: float) -> None:
    ys = list(range(len(rows)))[::-1]
    for y, r in zip(ys, rows, strict=True):
        left, variant = 0.0, r["graft"] or r["cv2_resize"]
        for key, _, color in STAGES:
            ax.barh(y, r[key], left=left, color=color, height=0.68, alpha=0.55 if variant else 1.0,
                    hatch="//" if variant else None, edgecolor="white", linewidth=0.6)
            if r[key] >= 4.5:
                ax.text(left + r[key] / 2, y, f"{r[key]:.0f}", ha="center", va="center", fontsize=8,
                        color="white" if key == "engine_ms" else "#222")
            left += r[key]
        ax.text(left + 0.8, y, f"{r['median_ms']:.1f} ms", va="center", fontsize=9, fontweight="bold")
    ax.set_yticks(ys, [r["label"] for r in rows], fontsize=9)
    ax.set_xlim(0, xmax)
    ax.set_title(title, loc="left", fontsize=11, fontweight="bold")
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(axis="x", alpha=0.25)
    ax.set_axisbelow(True)


def main() -> None:
    d = json.loads((ROOT / "summary.json").read_text())
    by = {r["key"]: r for r in d["rows"]}
    r640 = [by[k] for k in ORDER_640 if k in by]
    r1280 = [by[k] for k in ORDER_1280 if k in by]
    fig, (a, b) = plt.subplots(2, 1, figsize=(10, 9.2), gridspec_kw={"height_ratios": [len(r640), len(r1280)]})
    panel(a, r640, "640 × 640 input", 70)
    panel(b, r1280, "1280 × 1280 input", 110)
    b.set_xlabel("ms per image, mean of each stage (bold label = median end-to-end), image in → boxes out")
    handles = [Patch(color=c, label=n) for _, n, c in STAGES]
    handles += [Patch(facecolor="#999", alpha=0.55, hatch="//", edgecolor="white",
                      label="Optimised variant: GPU NMS, or cv2 resize (accuracy not scored)")]
    fig.legend(handles=handles, loc="lower center", ncol=2, frameon=False, fontsize=9)
    sp = d["anchor"]["spread_pct"]
    fig.suptitle("Where the time goes: closed-set detectors, TensorRT 10.3 fp16, Tesla T4 (GCP n1-standard-8)",
                 x=0.01, ha="left", fontsize=12, fontweight="bold")
    fig.text(0.01, 0.945, f"Same anchor model (YOLO26m @640) on 6 VMs spans {sp:.0f}% in total time; "
             "differences smaller than that between rows on different VMs are noise.", fontsize=8.5, color="#444")
    fig.tight_layout(rect=(0, 0.09, 1, 0.94))
    for ext in ("png", "svg"):
        fig.savefig(ROOT / f"stages.{ext}", dpi=170)


if __name__ == "__main__":
    main()
