"""T4 latency for a fine-tuned YOLOE / YOLO-World checkpoint (common/latency.py protocol).

    python models/yoloe/latency.py --weights best.pt --label "YOLOE-26x (full FT)" --out latency.json

Native PyTorch fp16 (Ultralytics half=True), imgsz 1280 (training size),
PIL RGB in -> merged5 boxes out (class index == merged5 id, no remap).
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import torch  # noqa: E402
from common.latency import time_predictor  # noqa: E402
from common_cfg import IMGSZ, MERGED5  # noqa: E402
from predict import load_model, predict_image  # noqa: E402


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--weights", required=True)
    p.add_argument("--label", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--imgsz", type=int, default=IMGSZ)
    args = p.parse_args()
    model = load_model(args.weights)

    def predict_fn(image, conf):
        out = predict_image(model, image, conf, imgsz=args.imgsz, half=True)
        torch.cuda.synchronize()
        return out

    res = time_predictor(predict_fn, MERGED5 / "test", model_name=args.label, dtype="fp16",
                         notes=f"Ultralytics native PyTorch, half=True, imgsz={args.imgsz}, "
                               "predict() end to end incl. letterbox + NMS/top-k; masks not computed "
                               "(detection-only checkpoint).")
    Path(args.out).write_text(json.dumps(res, indent=2))
    print(json.dumps({k: res[k] for k in ("model", "reported_median_ms", "stable_within_10pct")}))  # noqa: T201


if __name__ == "__main__":
    main()
