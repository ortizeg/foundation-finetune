"""Dump the existing YOLO26s basketball ONNX (YOLOX/training_results/yolo26s, 10-class, imgsz 640, trained in July
alongside the published YOLO26m) through object-detection-eval's own YOLO26Detector, mapped to merged5.

    <ode default python> models/yolo26s/score_existing.py --split test --out results/yolo26s/test.json

Same detector, letterbox and conf 0.01 as the published YOLO26m row (reproduction_640.yaml); class names merge to
merged5 exactly as common/prepare_data.py does.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import cv2
from object_detection_eval.inference.detectors.yolo26 import YOLO26Detector

DATA = Path("/Users/ortizeg/1Projects/⛹️‍♂️ Next Play/data/basketball-player-detection-3")
ART = Path("/Users/ortizeg/1Projects/⛹️‍♂️ Next Play/code/YOLOX/training_results/yolo26s")
M5 = ["player", "ball", "referee", "rim", "number"]
MERGE = {"player": "player", "player-in-possession": "player", "player-jump-shot": "player",
         "player-layup-dunk": "player", "player-shot-block": "player", "ball": "ball", "ball-in-basket": "ball",
         "referee": "referee", "rim": "rim", "number": "number"}


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--split", required=True)
    p.add_argument("--out", required=True)
    a = p.parse_args()
    labels = {int(k): v for k, v in json.loads((ART / "labels_mapping.json").read_text())["id_to_name"].items()}
    det = YOLO26Detector(ART / "model.onnx", labels, confidence_threshold=0.01, providers=["CPUExecutionProvider"])
    coco = json.loads((DATA / a.split / "_annotations.coco.json").read_text())
    dump = {}
    for im in coco["images"]:
        img = cv2.imread(str(DATA / a.split / im["file_name"]))
        H, W = img.shape[:2]
        out = []
        for d in det.predict(img, W, H):
            b = d.bbox
            out.append({"bbox_xyxy": [b.x * W, b.y * H, (b.x + b.w) * W, (b.y + b.h) * H],
                        "class_id": M5.index(MERGE[labels[d.class_id]]), "confidence": float(d.confidence)})
        dump[im["file_name"]] = out
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(dump))


if __name__ == "__main__":
    main()
