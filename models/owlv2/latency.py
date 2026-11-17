"""T4 latency for a fine-tuned OWLv2 (common/latency.py protocol).

  HF_TOKEN=... python latency.py --model ortizeg/ffm-owlv2-peft --test /workspace/data/merged5/test --out latency_t4.json
"""

import argparse
import json
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from common.latency import time_predictor  # noqa: E402
from predict import Predictor  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--model", required=True)
ap.add_argument("--test", type=Path, required=True)
ap.add_argument("--out", type=Path, required=True)
ap.add_argument("--name", default="OWLv2-L/14 fine-tuned")
a = ap.parse_args()
pred = Predictor(a.model, dtype=torch.float16)
res = time_predictor(pred, a.test, model_name=a.name, dtype="fp16",
                     notes="vision tower fp16, detection heads fp32; HF Owlv2Processor (numpy, CPU) "
                           "preprocessing inside the timer; decode top-300 + optional class-wise NMS.")
a.out.write_text(json.dumps(res, indent=2))
print(json.dumps(res, indent=2))
