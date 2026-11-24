"""Print the stage-A sweep table (val only) from results/yolox/sw_*/ and yolox_640_s0 (published reference)."""

from __future__ import annotations

import json
from pathlib import Path

R = Path(__file__).resolve().parents[2] / "results" / "yolox"
rows = []
for d in sorted(R.glob("sw_*")):
    f = d / "valid_metrics.json"
    if not f.exists():
        continue
    m = json.loads(f.read_text())
    ck = (d / "ckpt_info.txt").read_text().splitlines() if (d / "ckpt_info.txt").exists() else []
    info = json.loads(ck[0]) if ck else {}
    box = json.loads((d / "box.json").read_text()) if (d / "box.json").exists() else {}
    rows.append((m["mAP_50_95"], d.name, m["mAP_50"], m["per_class_ap50"]["ball"], info.get("start_epoch"),
                 info.get("best_ap"), box.get("gpu"), box.get("cost_usd")))
print("| config | val mAP@50:95 | val mAP@50 | val ball AP50 | sel. epoch | native val AP | GPU | $ |")  # noqa: T201
print("|---|---|---|---|---|---|---|---|")  # noqa: T201
for r in sorted(rows, reverse=True):
    print(f"| {r[1][3:]} | {r[0]:.4f} | {r[2]:.4f} | {r[3]:.4f} | {r[4]} | {r[5]:.4f} | {r[6]} | {r[7]} |")  # noqa: T201
