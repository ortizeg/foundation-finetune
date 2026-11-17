"""T4 latency for a fine-tuned PaliGemma 2 arm (common/latency.py protocol).

    python latency.py --repo ortizeg/ffm-paligemma2-peft --arm peft --out latency_t4.json

fp16 on the T4 (no bf16 tensor cores on Turing). Batch 1, greedy generation is
part of the timed path, conf 0.25 applied after parsing.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parents[1]))
from common.latency import time_predictor  # noqa: E402
from predict import predict_images  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True, help="local dir (adapter or full weights)")
    ap.add_argument("--arm", choices=["peft", "full"], required=True)
    ap.add_argument("--model-id", default="google/paligemma2-3b-pt-448")
    ap.add_argument("--test-dir", type=Path, default=Path("/workspace/data/merged5/test"))
    ap.add_argument("--out", type=Path, default=Path("latency_t4.json"))
    a = ap.parse_args()
    from transformers import PaliGemmaForConditionalGeneration, PaliGemmaProcessor

    if a.arm == "peft":
        from peft import PeftModel

        base = PaliGemmaForConditionalGeneration.from_pretrained(a.model_id, torch_dtype=torch.float16)
        model = PeftModel.from_pretrained(base, a.ckpt).merge_and_unload()
    else:
        model = PaliGemmaForConditionalGeneration.from_pretrained(a.ckpt, torch_dtype=torch.float16)
    proc = PaliGemmaProcessor.from_pretrained(a.ckpt)
    model = model.cuda().eval()

    def fn(im, conf):
        boxes = [b for b in predict_images(model, proc, [im])[0] if b["confidence"] >= conf]
        torch.cuda.synchronize()
        return boxes

    res = time_predictor(fn, a.test_dir, model_name=f"PaliGemma 2 3B-448 ({a.arm})", dtype="fp16",
                         notes="native PyTorch fp16, greedy generate (max_new_tokens=320), "
                               "transformers PaliGemmaForConditionalGeneration, LoRA merged")
    a.out.write_text(json.dumps(res, indent=2))
    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
