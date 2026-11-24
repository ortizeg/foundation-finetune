"""T4 latency for a fine-tuned MM-Grounding-DINO checkpoint (common/latency.py protocol).

    python latency.py --ckpt ortizeg/ffm-mmgdino-peft --name "MM-GDINO Swin-B (peft)" --out latency_t4.json
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import torch

HERE = Path(__file__).parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent.parent))
from common.latency import time_predictor  # noqa: E402
from mmgd import class_token_map, decode, text_inputs, to_tensor  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--name", required=True)
    ap.add_argument("--test-dir", type=Path, default=Path("/workspace/data/merged5/test"))
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--short", type=int, default=800)
    ap.add_argument("--max-size", type=int, default=1600)
    args = ap.parse_args()

    from transformers import AutoTokenizer, MMGroundingDinoForObjectDetection

    dev = torch.device("cuda")
    tok = AutoTokenizer.from_pretrained(args.ckpt)
    model = MMGroundingDinoForObjectDetection.from_pretrained(args.ckpt, torch_dtype=torch.float16).to(dev).eval()
    txt = text_inputs(tok, 1, dev)  # fixed prompt: tokenised once, as a deployment would
    state: dict = {}

    @torch.no_grad()
    def predict(img, conf):
        px = to_tensor(img, args.short, args.max_size).unsqueeze(0).to(dev, torch.float16)
        mask = torch.ones(1, px.shape[2], px.shape[3], dtype=torch.long, device=dev)
        with torch.autocast("cuda", dtype=torch.float16):  # HF port builds some fp32 tensors internally
            out = model(pixel_values=px, pixel_mask=mask, **txt)
        if "cmap" not in state:
            state["cmap"] = class_token_map(txt["input_ids"], out.logits.shape[-1])
        dets = decode(out.logits, out.pred_boxes, state["cmap"], [img.size], conf)[0]
        torch.cuda.synchronize()
        return dets

    res = time_predictor(predict, args.test_dir, model_name=args.name, dtype="fp16",
                         notes=f"HF transformers MMGroundingDinoForObjectDetection, fp16 weights + fp16 autocast, "
                               f"short side {args.short} (max {args.max_size}), fixed 5-phrase prompt "
                               f"tokenised once outside the timer, top-300 decode + conf filter inside.")
    args.out.write_text(json.dumps(res, indent=2))
    print(json.dumps({k: res[k] for k in ("reported_median_ms", "stable_within_10pct")}))  # noqa: T201


if __name__ == "__main__":
    main()
