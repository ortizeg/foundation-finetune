"""Pick the val-best epoch from upstream log.txt and the file that holds it.

    python select_ckpt.py <out_dir> <stop_epoch>   -> writes <out_dir>/selection.json, prints the ckpt path

Upstream evaluates val every epoch and writes best_stg1.pth (best of epochs < stop_epoch)
and best_stg2.pth (no-aug stage, only when it beats the global best). Ties keep the earlier epoch.
"""

import json
import sys
from pathlib import Path

out, stop = Path(sys.argv[1]), int(sys.argv[2])
rows = [json.loads(line) for line in (out / "log.txt").read_text().splitlines() if line.strip()]
best = max(rows, key=lambda r: (r["test_coco_eval_bbox"][0], -r["epoch"]))
ckpt = out / ("best_stg2.pth" if best["epoch"] >= stop else "best_stg1.pth")
assert ckpt.exists(), ckpt
sel = {"selected_epoch": best["epoch"], "selected_val_map_upstream_eval": best["test_coco_eval_bbox"][0],
       "checkpoint": ckpt.name, "epochs_run": len(rows), "stop_epoch": stop,
       "n_parameters": rows[-1].get("n_parameters")}
(out / "selection.json").write_text(json.dumps(sel, indent=1))
with open(out / "epoch_log.jsonl", "w") as f:
    for r in rows:
        f.write(json.dumps({"epoch": r["epoch"], "val_map": r["test_coco_eval_bbox"][0],
                            "val_map50": r["test_coco_eval_bbox"][1]}) + "\n")
print(ckpt)  # noqa: T201
