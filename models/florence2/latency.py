"""T4 latency for a selected Florence-2 checkpoint (common/latency.py protocol).

    python latency.py --ckpt /workspace/ckpt --label "Florence-2-large (LoRA, merged)" \
        --beams 1 --out /workspace/latency_t4.json

fp16, batch 1, PIL in -> merged5 boxes out, including generation, the teacher-forced
re-scoring pass that produces the confidences, parsing and the conf filter.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import torch
from PIL import Image

sys.path.insert(0, str(Path(__file__).parent))
sys.path.insert(0, "/workspace/ffm")
import ff2  # noqa: E402
from common.latency import time_predictor  # noqa: E402


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--ckpt", type=Path, required=True)
    p.add_argument("--label", required=True)
    p.add_argument("--beams", type=int, default=1)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--test-dir", type=Path, default=Path("/workspace/data/merged5/test"))
    args = p.parse_args()

    model, processor = ff2.load_ckpt(args.ckpt, dtype=torch.float16)
    model.cuda().eval()
    decoder = ff2.Decoder(processor)

    def predict(image: Image.Image, conf: float) -> list[dict]:
        dets = ff2.predict_batch(model, processor, decoder, [image], num_beams=args.beams,
                                 dtype=torch.float16)[0]
        torch.cuda.synchronize()
        return [d for d in dets if d["confidence"] >= conf]

    res = time_predictor(predict, args.test_dir, model_name=args.label, dtype="fp16",
                         notes=f"num_beams={args.beams}; LoRA merged into base weights; "
                               "includes the teacher-forced re-scoring forward pass used for "
                               "confidences; transformers 4.49.0 remote-code Florence-2, eager attn")
    args.out.write_text(json.dumps(res, indent=2))
    print(json.dumps({k: res[k] for k in ("reported_median_ms", "stable_within_10pct")}))  # noqa: T201


if __name__ == "__main__":
    main()
