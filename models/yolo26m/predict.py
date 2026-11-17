"""Write a merged5 prediction dump for one split from a trained YOLO26m checkpoint.

    python predict.py --weights best.pt --split valid --out valid.json --imgsz 640

conf 0.001, max_det 300, IoU 0.7 (YOLO26 is end2end/NMS-free, so NMS is a no-op),
class index == merged5 eval id (0 player, 1 ball, 2 referee, 3 rim, 4 number).
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

MERGED5 = Path("/workspace/data/merged5")


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--weights", required=True)
    p.add_argument("--split", choices=["valid", "test"], required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--imgsz", type=int, default=640)
    p.add_argument("--conf", type=float, default=0.001)
    args = p.parse_args()

    from ultralytics import YOLO

    model = YOLO(args.weights)
    print("names", model.names, flush=True)  # noqa: T201
    coco = json.loads((MERGED5 / args.split / "_annotations.coco.json").read_text())
    dump = {}
    for im in coco["images"]:
        r = model.predict(str(MERGED5 / args.split / im["file_name"]), conf=args.conf, iou=0.7,
                          max_det=300, imgsz=args.imgsz, verbose=False)[0]
        b = r.boxes
        dump[im["file_name"]] = [
            {"bbox_xyxy": [float(v) for v in bb], "class_id": int(c), "confidence": float(s)}
            for bb, c, s in zip(b.xyxy.cpu().tolist(), b.cls.cpu().int().tolist(), b.conf.cpu().tolist(), strict=True)
        ]
    Path(args.out).write_text(json.dumps(dump))
    print("wrote", args.out, len(dump), "images", sum(map(len, dump.values())), "boxes", flush=True)  # noqa: T201


if __name__ == "__main__":
    main()
