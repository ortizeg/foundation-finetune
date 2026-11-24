"""Write meta.json for a harvested E1 arm from ckpt_info.txt / train_time_<arm>.txt / box.json.

    python models/yolox/meta_from_box.py <arm> <seed> <predict_size> [--note ...]
E1 recipe = stage-A winner sw_s800_lr4_mx50 (lr x4, mixup 0.5); 640 arms train 800/ms5, 1280 arms 1600/ms10.
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
p = argparse.ArgumentParser()
p.add_argument("arm")
p.add_argument("seed", type=int)
p.add_argument("predict_size", type=int)
p.add_argument("--note", default="")
a = p.parse_args()
d = HERE.parents[1] / "results" / "yolox" / a.arm
ck = json.loads((d / "ckpt_info.txt").read_text().splitlines()[0])
th = float((d / f"train_time_{a.arm}.txt").read_text().split()[1]) / 3600
b = json.loads((d / "box.json").read_text())
ti, mr = (800, 5) if a.predict_size == 640 else (1600, 10)
prov = ("E1 recipe = stage-A sweep winner sw_s800_lr4_mx50: published YOLOX-M recipe with basic_lr_per_img x4 "
        "(2.5e-5/img = 4e-4 at batch 16), mixup_prob 0.5, test_size for selection = "
        + ("640 (the predict size); input 800, multiscale_range 5 (640..960), predicted at 640"
           if a.predict_size == 640 else
           "1600; x2 scale rule: input 1600, multiscale_range 10 (1280..1920), predicted at 1280")
        + "; 200 epochs; batch 16 fit. Stack: torch 2.5.1+cu124 (vast pytorch 2.5.1 image).")
cmd = [sys.executable, str(HERE / "make_meta.py"), str(d), "--seed", str(a.seed), "--predict-size", str(a.predict_size),
       "--train-input", str(ti), "--multiscale-range", str(mr), "--batch", "16",
       "--selected-epoch", str(ck["start_epoch"]), "--native-val-ap", str(ck["best_ap"]), "--train-hours", str(th),
       "--gpu", f"{b['gpu']} {b['gpu_ram_mb'] // 1024}GB", "--dph", str(b["dph"]), "--box-hours", str(b["box_hours"]),
       "--cost-usd", str(b["cost_usd"]), "--hf-repo", f"ortizeg/ffm-yolox-{a.arm}", "--provenance", prov, "--note", a.note]
subprocess.run(cmd, check=True)
m = json.loads((d / "meta.json").read_text())
m["recipe"]["lr"] = 0.0004 / 64 * 4 * 16
m["recipe"]["lr_rule"] = "basic_lr_per_img 2.5e-5 (x4 published 6.25e-6) x batch"
m["recipe"]["mixup_prob"] = 0.5
m["recipe"]["test_size_for_selection"] = 640 if a.predict_size == 640 else 1600
m["arm_definition"] = "Full fine-tune, E1 recipe (YOLOX-M stage-A sweep winner) on merged5."
(d / "meta.json").write_text(json.dumps(m, indent=2))
