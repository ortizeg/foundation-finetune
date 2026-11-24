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
    ap.add_argument("--limit", type=int, default=0, help="first N sorted test images (0 = all 94)")
    ap.add_argument("--warmup", type=int, default=10)
    ap.add_argument("--passes", type=int, default=3)
    ap.add_argument("--runs", type=int, default=2)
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

    res_px = a.model_id.rsplit("-", 1)[-1]
    test_dir = a.test_dir
    if a.limit:  # reduced subset (Qwen3-VL precedent): symlink the first N sorted images
        test_dir = Path(f"/tmp/latency_subset_{a.limit}")
        test_dir.mkdir(exist_ok=True)
        imgs = sorted(p for p in a.test_dir.iterdir() if p.suffix.lower() in {".jpg", ".png"})
        for p in imgs[: a.limit]:
            (test_dir / p.name).unlink(missing_ok=True)
            (test_dir / p.name).symlink_to(p)
    res = time_predictor(fn, test_dir, model_name=f"PaliGemma 2 3B-{res_px} ({a.arm})", dtype="fp16",
                         warmup=a.warmup, passes=a.passes, runs=a.runs,
                         notes="native PyTorch fp16, greedy generate (max_new_tokens=320), "
                               "transformers PaliGemmaForConditionalGeneration, LoRA merged")
    a.out.write_text(json.dumps(res, indent=2))
    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
