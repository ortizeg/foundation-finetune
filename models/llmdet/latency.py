"""T4 latency for a fine-tuned LLMDet checkpoint (common/latency.py protocol).

  cd /workspace/ffm && python models/llmdet/latency.py --ckpt <dir> --name "LLMDet-L (peft)" \
      --out /workspace/latency_t4.json

Path timed: PIL RGB -> uint8 tensor -> GPU resize/normalise (short 800, cap 1333) ->
forward (fp16 autocast, weights fp32; the deformable-attention CUDA kernel runs in
fp32) -> closed-set decode at conf 0.25 -> boxes in original pixels.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from common.latency import time_predictor  # noqa: E402
from llmdet_common import decode, label_map, load, pil_to_u8, to_pixels, tokenize  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--name", required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--test-dir", type=Path, default=Path("/workspace/data/merged5/test"))
    args = ap.parse_args()
    model, processor = load(args.ckpt)
    model.eval()
    tok = tokenize(processor, 1, "cuda")
    lmap = label_map(tok["input_ids"][0].cpu())

    @torch.no_grad()
    def predict(im, conf):
        w, h = im.size
        px = to_pixels(pil_to_u8(im).to("cuda", non_blocking=True), 800, 1333)[None]
        with torch.autocast("cuda", dtype=torch.float16):
            out = model(pixel_values=px, pixel_mask=torch.ones_like(px[:, 0], dtype=torch.long),
                        **tok)
        dets = decode(out.logits[0], out.pred_boxes[0], lmap, w, h, thr=conf, topk=300)
        torch.cuda.synchronize()
        return dets

    res = time_predictor(predict, args.test_dir, model_name=args.name, dtype="fp16-autocast",
                         notes="native PyTorch, fp16 autocast with fp32 master weights; "
                               "deformable attention via kernels-community/deformable-detr "
                               "CUDA kernel in fp32; input short side 800 / cap 1333")
    args.out.write_text(json.dumps(res, indent=2))
    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
