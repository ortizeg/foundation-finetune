"""Write a merged5 prediction dump for one split from a trained checkpoint.

    python models/yoloe/predict.py --weights best.pt --split valid --out valid.json [--limit 2]

conf=0.001, max_det=300, imgsz=1280 (the training size), per-class NMS IoU 0.7
(Ultralytics default; YOLOE-26 is end2end so NMS is a no-op there). Boxes only.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from common_cfg import IMGSZ, MERGED5  # IMGSZ = default; --imgsz overrides


def load_model(weights: str):
    from ultralytics import YOLO

    return YOLO(weights)


def predict_image(model, img, conf: float, imgsz: int = IMGSZ, half: bool = False) -> list[dict]:
    r = model.predict(img, conf=conf, iou=0.7, max_det=300, imgsz=imgsz, agnostic_nms=False,
                      half=half, verbose=False)[0]
    b = r.boxes
    xyxy = b.xyxy.cpu().tolist()
    cls = b.cls.cpu().int().tolist()
    scores = b.conf.cpu().tolist()
    return [{"bbox_xyxy": [float(v) for v in bb], "class_id": int(c), "confidence": float(s)}
            for bb, c, s in zip(xyxy, cls, scores, strict=True)]


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--weights", required=True)
    p.add_argument("--split", choices=["train", "valid", "test"], required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--conf", type=float, default=0.001)
    p.add_argument("--limit", type=int, default=0)
    p.add_argument("--imgsz", type=int, default=IMGSZ)
    args = p.parse_args()

    model = load_model(args.weights)
    print("names", model.names, flush=True)  # noqa: T201
    coco = json.loads((MERGED5 / args.split / "_annotations.coco.json").read_text())
    images = coco["images"][: args.limit] if args.limit else coco["images"]
    dump = {}
    for im in images:
        dump[im["file_name"]] = predict_image(model, str(MERGED5 / args.split / im["file_name"]), args.conf, imgsz=args.imgsz)
    Path(args.out).write_text(json.dumps(dump))
    print("wrote", args.out, len(dump), "images", sum(map(len, dump.values())), "boxes", flush=True)  # noqa: T201


if __name__ == "__main__":
    main()
