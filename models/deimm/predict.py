"""Predict a merged5 split with a DEIM (D-FINE) checkpoint and write the PRD dump.

    python predict.py --cfg /workspace/DEIM/configs/deim_dfine/deimm_bball_lr1.yml \
        --ckpt /workspace/out/<arm>/best_stg1.pth --split valid --out valid.json

Same decode as models/deimv2/predict.py (upstream deploy model + postprocessor, top-300
queries, real scores, no NMS, conf >= 0.01), with DEIM's own preprocessing: Resize to
eval_spatial_size and scale to [0, 1], no mean/std normalisation (HGNetv2 takes raw [0, 1]).
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import torch
import torchvision.transforms as T
from PIL import Image


def build(upstream: str, cfg_path: str, ckpt: str, device: str):
    sys.path.insert(0, upstream)
    from engine.core import YAMLConfig  # noqa: PLC0415

    cfg = YAMLConfig(cfg_path)
    # as train.py -t / export_onnx.py do: weights come from ckpt, never the ImageNet stage-1 download
    # (which also calls torch.distributed.get_rank() and fails outside a process group)
    cfg.yaml_cfg["HGNetv2"]["pretrained"] = False
    state = torch.load(ckpt, map_location="cpu")
    state = state["ema"]["module"] if "ema" in state else state["model"]
    missing, unexpected = cfg.model.load_state_dict(state, strict=False)
    if missing or unexpected:
        raise RuntimeError(f"state mismatch: missing={missing[:5]} unexpected={unexpected[:5]}")

    class Model(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.model = cfg.model.deploy()
            self.postprocessor = cfg.postprocessor.deploy()

        def forward(self, images, orig_sizes):
            return self.postprocessor(self.model(images), orig_sizes)

    size = cfg.yaml_cfg["eval_spatial_size"]
    tf = T.Compose([T.Resize(tuple(size)), T.ToTensor()])
    return Model().to(device).eval(), tf


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--upstream", default="/workspace/DEIM")
    ap.add_argument("--cfg", required=True)
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--data", default="/workspace/data/merged5")
    ap.add_argument("--split", required=True, choices=["train", "valid", "test"])
    ap.add_argument("--out", required=True)
    ap.add_argument("--conf", type=float, default=0.01)
    ap.add_argument("--limit", type=int, default=0, help="smoke test: first N images only")
    args = ap.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    model, tf = build(args.upstream, args.cfg, args.ckpt, device)
    split_dir = Path(args.data) / args.split
    gt = json.loads((split_dir / "_annotations.coco.json").read_text())
    files = sorted(im["file_name"] for im in gt["images"])
    if args.limit:
        files = files[: args.limit]
    dump, t0 = {}, time.time()
    with torch.no_grad():
        for fn in files:
            im = Image.open(split_dir / fn).convert("RGB")
            w, h = im.size
            labels, boxes, scores = model(tf(im).unsqueeze(0).to(device),
                                          torch.tensor([[w, h]], device=device))
            out = []
            for lab, box, sc in zip(labels[0].tolist(), boxes[0].tolist(), scores[0].tolist(), strict=True):
                if sc < args.conf:
                    continue
                x1, y1 = max(0.0, box[0]), max(0.0, box[1])
                x2, y2 = min(float(w), box[2]), min(float(h), box[3])
                out.append({"bbox_xyxy": [x1, y1, x2, y2], "class_id": int(lab), "confidence": float(sc)})
            dump[fn] = out[:300]
    Path(args.out).write_text(json.dumps(dump))
    n = sum(len(v) for v in dump.values())
    print(f"wrote {args.out}: {len(dump)} images, {n} boxes, {time.time() - t0:.1f}s")  # noqa: T201


if __name__ == "__main__":
    main()
