"""Clip-grouped, nested training subsets for the data-scaling study.

Frames inside one clip are near-duplicates, so a subset is built from whole
CLIPS, never from individual images: drawing 25% of images at random would keep
almost every clip and measure nothing. For each draw (seeded), the 15 train clips
are shuffled once and taken in order until the subset reaches the target image
fraction. The 25% subset of a draw is therefore contained in its 50% subset
(nested), which keeps the scaling curve free of subset-to-subset noise inside a
draw. Val and test are never subsampled.

Writes ``<out>/frac{25,50}_draw{0,1}/`` with:
  - ``train/_annotations.coco.json`` (merged5 ids 0..4, images symlinked)
  - ``yolo/images/train`` + ``yolo/labels/train`` symlinks, and ``yolo/data.yaml``
    whose val/test point at the full merged5 splits
  - ``jsonl/train.jsonl``
  - ``subset.json`` (clips, image count, fraction, seed)

Usage (after common/prepare_data.py has built /workspace/data/merged5)::

    python common/make_subsets.py --merged5 /workspace/data/merged5 --out /workspace/data/subsets
"""

from __future__ import annotations

import argparse
import json
import os
import random
import re
from pathlib import Path

FRACTIONS = (0.25, 0.50)
DRAWS = (0, 1)
_CLIP_RE = re.compile(r"-\d{4}_png\.rf\..*$")


def clip_of(file_name: str) -> str:
    """Source clip of a Roboflow frame name (everything before -NNNN_png.rf.*)."""
    return _CLIP_RE.sub("", file_name)


def choose_clips(images: list[dict], frac: float, seed: int) -> list[str]:
    """Shuffle clips with ``seed`` and take them until >= ``frac`` of images."""
    counts: dict[str, int] = {}
    for im in images:
        counts[clip_of(im["file_name"])] = counts.get(clip_of(im["file_name"]), 0) + 1
    order = sorted(counts)
    random.Random(seed).shuffle(order)
    target, total, chosen = frac * len(images), 0, []
    for clip in order:
        if total >= target:
            break
        chosen.append(clip)
        total += counts[clip]
    return chosen


def main() -> None:
    """Build every (fraction, draw) subset."""
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--merged5", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args()
    coco = json.loads((a.merged5 / "train" / "_annotations.coco.json").read_text())
    jsonl = {
        json.loads(line)["file_name"]: line
        for line in (a.merged5 / "jsonl" / "train.jsonl").read_text().splitlines()
    }
    for draw in DRAWS:
        for frac in FRACTIONS:
            clips = set(choose_clips(coco["images"], frac, seed=draw))
            imgs = [im for im in coco["images"] if clip_of(im["file_name"]) in clips]
            ids = {im["id"] for im in imgs}
            anns = [x for x in coco["annotations"] if x["image_id"] in ids]
            d = a.out / f"frac{int(frac * 100)}_draw{draw}"
            (d / "train").mkdir(parents=True, exist_ok=True)
            (d / "yolo" / "images" / "train").mkdir(parents=True, exist_ok=True)
            (d / "yolo" / "labels" / "train").mkdir(parents=True, exist_ok=True)
            (d / "jsonl").mkdir(parents=True, exist_ok=True)
            for im in imgs:
                fn = im["file_name"]
                for src, dst in (
                    (a.merged5 / "train" / fn, d / "train" / fn),
                    (a.merged5 / "yolo" / "images" / "train" / fn, d / "yolo" / "images" / "train" / fn),
                    (
                        a.merged5 / "yolo" / "labels" / "train" / (Path(fn).stem + ".txt"),
                        d / "yolo" / "labels" / "train" / (Path(fn).stem + ".txt"),
                    ),
                ):
                    if not dst.exists():
                        os.symlink(src.resolve(), dst)
            sub = {**coco, "images": imgs, "annotations": anns}
            (d / "train" / "_annotations.coco.json").write_text(json.dumps(sub))
            (d / "jsonl" / "train.jsonl").write_text("\n".join(jsonl[im["file_name"]] for im in imgs) + "\n")
            full_yolo = (a.merged5 / "yolo").resolve()
            names = "\n".join(f"  {i}: {n}" for i, n in enumerate(c["name"] for c in coco["categories"]))
            (d / "yolo" / "data.yaml").write_text(
                f"path: /\ntrain: {(d / 'yolo' / 'images' / 'train').resolve()}\n"
                f"val: {full_yolo / 'images' / 'valid'}\ntest: {full_yolo / 'images' / 'test'}\nnames:\n{names}\n"
            )
            meta = {
                "fraction_target": frac,
                "draw_seed": draw,
                "clips": sorted(clips),
                "n_clips": len(clips),
                "n_images": len(imgs),
                "n_annotations": len(anns),
                "image_fraction": len(imgs) / len(coco["images"]),
            }
            (d / "subset.json").write_text(json.dumps(meta, indent=1))
            print(d.name, meta["n_clips"], "clips", meta["n_images"], "images", f"{meta['image_fraction']:.2f}")  # noqa: T201


if __name__ == "__main__":
    main()
