"""Convert the raw 10-class Roboflow export into the merged5 training set.

Writes ``<out>/{train,valid,test}/`` with symlinked images and a COCO json whose
categories are the five merged5 classes with ids 0..4 in eval order
(player, ball, referee, rim, number). Every fine-tuning run trains on this, so a
model's class index IS the eval class id and no remap happens at scoring time.

Also writes ``<out>/yolo/`` (Ultralytics layout + data.yaml) and
``<out>/jsonl/{split}.jsonl`` (one image per line, boxes in pixels and in
0-1000 normalised ints, for the generative VLMs).

Usage::

    python common/prepare_data.py --src /data/basketball-player-detection-3 --out /data/merged5
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

CLASSES = ["player", "ball", "referee", "rim", "number"]
MERGE = {
    "player": "player",
    "player-in-possession": "player",
    "player-jump-shot": "player",
    "player-layup-dunk": "player",
    "player-shot-block": "player",
    "ball": "ball",
    "ball-in-basket": "ball",
    "referee": "referee",
    "rim": "rim",
    "number": "number",
}
SPLITS = ["train", "valid", "test"]


def convert_split(src: Path, out: Path, split: str) -> dict:
    """Write one merged5 COCO split and return it."""
    raw = json.loads((src / split / "_annotations.coco.json").read_text())
    raw_names = {c["id"]: c["name"] for c in raw["categories"]}
    (out / split).mkdir(parents=True, exist_ok=True)
    anns = []
    for a in raw["annotations"]:
        name = MERGE.get(raw_names[a["category_id"]])
        if name is None:  # the Roboflow 'basketball' supercategory row
            continue
        anns.append({**a, "id": len(anns), "category_id": CLASSES.index(name)})
    for im in raw["images"]:
        link = out / split / im["file_name"]
        if not link.exists():
            os.symlink((src / split / im["file_name"]).resolve(), link)
    coco = {
        "images": raw["images"],
        "annotations": anns,
        "categories": [
            {"id": i, "name": n, "supercategory": "basketball"} for i, n in enumerate(CLASSES)
        ],
    }
    (out / split / "_annotations.coco.json").write_text(json.dumps(coco))
    return coco


def write_yolo(out: Path, split: str, coco: dict) -> None:
    """Ultralytics layout: images/<split>, labels/<split>, normalised cxcywh."""
    img_dir = out / "yolo" / "images" / split
    lbl_dir = out / "yolo" / "labels" / split
    img_dir.mkdir(parents=True, exist_ok=True)
    lbl_dir.mkdir(parents=True, exist_ok=True)
    by_img: dict[int, list] = {}
    for a in coco["annotations"]:
        by_img.setdefault(a["image_id"], []).append(a)
    for im in coco["images"]:
        w, h = im["width"], im["height"]
        link = img_dir / im["file_name"]
        if not link.exists():
            os.symlink((out / split / im["file_name"]).resolve(), link)
        lines = []
        for a in by_img.get(im["id"], []):
            x, y, bw, bh = a["bbox"]
            lines.append(
                f"{a['category_id']} {(x + bw / 2) / w:.6f} {(y + bh / 2) / h:.6f} "
                f"{bw / w:.6f} {bh / h:.6f}"
            )
        (lbl_dir / (Path(im["file_name"]).stem + ".txt")).write_text("\n".join(lines))


def write_jsonl(out: Path, split: str, coco: dict) -> None:
    """One line per image: pixel xyxy boxes plus 0-1000 normalised ints."""
    (out / "jsonl").mkdir(parents=True, exist_ok=True)
    by_img: dict[int, list] = {}
    for a in coco["annotations"]:
        by_img.setdefault(a["image_id"], []).append(a)
    with (out / "jsonl" / f"{split}.jsonl").open("w") as f:
        for im in coco["images"]:
            w, h = im["width"], im["height"]
            boxes = []
            for a in by_img.get(im["id"], []):
                x, y, bw, bh = a["bbox"]
                xyxy = [x, y, x + bw, y + bh]
                boxes.append(
                    {
                        "label": CLASSES[a["category_id"]],
                        "class_id": a["category_id"],
                        "bbox_xyxy": xyxy,
                        "bbox_1000": [
                            round(xyxy[0] / w * 1000),
                            round(xyxy[1] / h * 1000),
                            round(xyxy[2] / w * 1000),
                            round(xyxy[3] / h * 1000),
                        ],
                    }
                )
            rec = {
                "file_name": im["file_name"],
                "image": str((out / split / im["file_name"]).resolve()),
                "width": w,
                "height": h,
                "boxes": boxes,
            }
            f.write(json.dumps(rec) + "\n")


def main() -> None:
    """Convert all three splits."""
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--src", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    for split in SPLITS:
        coco = convert_split(args.src, args.out, split)
        write_yolo(args.out, split, coco)
        write_jsonl(args.out, split, coco)
        counts = [0] * len(CLASSES)
        for a in coco["annotations"]:
            counts[a["category_id"]] += 1
        print(split, len(coco["images"]), "images", dict(zip(CLASSES, counts, strict=True)))  # noqa: T201
    names = "\n".join(f"  {i}: {n}" for i, n in enumerate(CLASSES))
    (args.out / "yolo" / "data.yaml").write_text(
        f"path: {(args.out / 'yolo').resolve()}\ntrain: images/train\nval: images/valid\n"
        f"test: images/test\nnames:\n{names}\n"
    )


if __name__ == "__main__":
    main()
