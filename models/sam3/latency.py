"""T4 latency for SAM 3 (protocol: common/latency.py).

    python models/sam3/latency.py --ckpt best.pt --arm peft --out results/sam3/latency_t4.json

fp16 autocast (the T4 has no native bf16). The five-class text features are
computed once at start-up (fixed vocabulary), so the timed path is: PIL in ->
resize/normalise -> image encoder -> fusion encoder + decoder for 5 prompts ->
score/top-k -> boxes.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parents[1]))  # repo root, for common/
from common.latency import time_predictor  # noqa: E402
from ffm_sam3.build import load_finetuned  # noqa: E402
from ffm_sam3.infer import CLASSES, Sam3BoxPredictor  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default=None)
    ap.add_argument("--arm", default="zeroshot")
    ap.add_argument("--test-dir", default="/workspace/data/merged5/test")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    model = load_finetuned(args.ckpt)
    predictor = Sam3BoxPredictor(model, CLASSES, dtype=torch.float16)
    result = time_predictor(
        lambda im, conf: predictor(im, conf=conf, topk=300),
        Path(args.test_dir),
        model_name=f"SAM 3 ({args.arm})",
        dtype="fp16 autocast",
        notes="Native PyTorch, fp32 weights under fp16 autocast, 1008x1008 input, five text "
              "prompts batched against one image encoding; text features for the fixed "
              "vocabulary cached at start-up. Segmentation head off (boxes only). Peft and full "
              "share the architecture, so one timing covers both arms.",
    )
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
