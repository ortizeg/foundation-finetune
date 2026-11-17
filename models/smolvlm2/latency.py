"""T4 latency for a SmolVLM2 arm (fp16, LoRA merged for peft), via common/latency.py."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parents[1]))
from common.latency import time_predictor
from smol_common import MODEL_ID, generate_dets


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--arm", required=True, choices=["peft", "full"])
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--test-dir", default="/workspace/data/merged5/test")
    ap.add_argument("--out", required=True)
    ap.add_argument("--passes", type=int, default=1)
    a = ap.parse_args()
    from transformers import AutoModelForImageTextToText, AutoProcessor

    proc = AutoProcessor.from_pretrained(MODEL_ID)
    model = AutoModelForImageTextToText.from_pretrained(MODEL_ID, dtype=torch.float16,
                                                        _attn_implementation="sdpa").to("cuda")
    if a.arm == "peft":
        from peft import PeftModel
        model = PeftModel.from_pretrained(model, a.ckpt).merge_and_unload()
    else:
        from safetensors.torch import load_file
        sd = load_file(str(Path(a.ckpt) / "trainable.safetensors"))
        r = model.load_state_dict({k: v.half() for k, v in sd.items()}, strict=False)
        assert not r.unexpected_keys
    model.eval()

    def predict(im, conf):
        d = generate_dets(model, proc, [im], conf=conf, autocast_bf16=False)[0]
        torch.cuda.synchronize()
        return d

    res = time_predictor(predict, Path(a.test_dir), model_name=f"SmolVLM2-2.2B-Instruct ({a.arm})",
                         dtype="fp16", passes=a.passes,
                         notes=(f"{a.arm} arm; LoRA merged into fp16 base (trained under 4-bit QLoRA)"
                                if a.arm == "peft" else "full arm; bf16-saved weights loaded as fp16")
                         + f"; greedy generation up to 1024 tokens is inside the timer; passes={a.passes} "
                           "(protocol default 3 cut to bound T4 time: autoregressive JSON output)")
    Path(a.out).write_text(json.dumps(res, indent=2))
    print(json.dumps(res, indent=2))  # noqa: T201


if __name__ == "__main__":
    main()
