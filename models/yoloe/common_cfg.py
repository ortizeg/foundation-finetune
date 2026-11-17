"""Shared settings for the YOLOE / YOLO-World fine-tuning thread.

Checkpoint, image size and vocabulary are copied from object-detection-eval's
zero-shot rows (benchmarks/basketball/conf/vlm_zeroshot.yaml, `yoloe` and
`yolo_world`), so the report can go zero-shot -> fine-tuned for the same model.
Class index i of each vocabulary is merged5 class id i
(0 player, 1 ball, 2 referee, 3 rim, 4 number).
"""

from __future__ import annotations

from pathlib import Path

MERGED5 = Path("/workspace/data/merged5")

MODELS = {
    "yoloe": {
        "weights": "yoloe-26x-seg.pt",  # zero-shot row's checkpoint
        "det_yaml": "yoloe-26x.yaml",  # detection-only head; seg weights load into it
        "names": [
            "basketball player in a team uniform",
            "orange basketball",
            "referee in a striped shirt",
            "basketball hoop and backboard",
            "number",
        ],
    },
    "yoloworld": {
        "weights": "yolov8x-worldv2.pt",
        "names": [
            "person",
            "basketball",
            "referee",
            "basketball hoop",
            "jersey number on a uniform",
        ],
    },
}

IMGSZ = 1280  # zero-shot rows both run at 1280


def write_data_yaml(model: str, out: Path, train: str = "images/train") -> Path:
    """merged5/yolo/data.yaml with the zero-shot vocabulary as class names.

    ``train`` may be an absolute path (round-2 clip subsets); val/test stay full.
    """
    names = "\n".join(f"  {i}: {n}" for i, n in enumerate(MODELS[model]["names"]))
    out.write_text(
        f"path: {MERGED5 / 'yolo'}\ntrain: {train}\nval: images/valid\n"
        f"test: images/test\nnames:\n{names}\n"
    )
    return out
