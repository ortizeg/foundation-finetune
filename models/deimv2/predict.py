"""Predict a merged5 split with a DEIMv2 checkpoint and write the PRD dump.

Run from anywhere; ``--upstream`` points at the DEIMv2 clone.

    python predict.py --upstream /workspace/DEIMv2 \
        --cfg /workspace/DEIMv2/configs/deimv2/deimv2_m_bball_peft.yml \
        --ckpt /workspace/out/peft/best_stg2.pth --split valid --out valid.json

``--coco-zeroshot`` uses the 80-class COCO checkpoint as-is and keeps only
person -> player (0) and sports ball -> ball (1): a sanity check of the init
weights / config (e.g. which interaction_indexes the release was trained with),
not a reported row.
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

COCO_KEEP = {0: 0, 32: 1}  # COCO label index (person, sports ball) -> merged5 id


def build(upstream: str, cfg_path: str, ckpt: str, device: str, overrides: dict | None = None):
    sys.path.insert(0, upstream)
    from engine.core import YAMLConfig  # noqa: PLC0415

    cfg = YAMLConfig(cfg_path, **(overrides or {}))
    state = torch.load(ckpt, map_location="cpu")
    state = state["ema"]["module"] if "ema" in state else state["model"]
    missing, unexpected = cfg.model.load_state_dict(state, strict=False)
    # the HF release omits two constant (non-trained) decoder tensors; their config init is used
    missing = [k for k in missing if k not in ("decoder.up", "decoder.reg_scale")]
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
    tf = T.Compose([T.Resize(tuple(size)), T.ToTensor(),
                    T.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])])
    return Model().to(device).eval(), tf


def make_predict_fn(model, tf, device: str, half: bool = False, coco_zeroshot: bool = False):
    dtype = torch.float16 if half else torch.float32
    if half:
        model.half()

    @torch.no_grad()
    def predict(im: Image.Image, conf: float) -> list[dict]:
        w, h = im.size
        x = tf(im).unsqueeze(0).to(device, dtype)
        sizes = torch.tensor([[w, h]], device=device, dtype=dtype)
        labels, boxes, scores = model(x, sizes)
        labels, boxes, scores = labels[0].tolist(), boxes[0].float().tolist(), scores[0].float().tolist()
        if device.startswith("cuda"):
            torch.cuda.synchronize()
        out = []
        for lab, box, sc in zip(labels, boxes, scores, strict=True):
            if sc < conf:
                continue
            if coco_zeroshot:
                if lab not in COCO_KEEP:
                    continue
                lab = COCO_KEEP[lab]
            x1, y1, x2, y2 = (max(0.0, box[0]), max(0.0, box[1]), min(float(w), box[2]), min(float(h), box[3]))
            out.append({"bbox_xyxy": [x1, y1, x2, y2], "class_id": int(lab), "confidence": float(sc)})
        return out[:300]

    return predict


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--upstream", default="/workspace/DEIMv2")
    ap.add_argument("--cfg", required=True)
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--data", default="/workspace/data/merged5")
    ap.add_argument("--split", required=True, choices=["train", "valid", "test"])
    ap.add_argument("--out", required=True)
    ap.add_argument("--conf", type=float, default=0.01)
    ap.add_argument("--limit", type=int, default=0, help="smoke test: first N images only")
    ap.add_argument("--coco-zeroshot", action="store_true")
    ap.add_argument("--interaction", type=str, default="", help="e.g. 5,8,11 to override")
    ap.add_argument("--half", action="store_true")
    args = ap.parse_args()

    overrides = {}
    if args.interaction:
        overrides["DINOv3STAs"] = {"interaction_indexes": [int(i) for i in args.interaction.split(",")]}
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model, tf = build(args.upstream, args.cfg, args.ckpt, device, overrides)
    predict = make_predict_fn(model, tf, device, half=args.half, coco_zeroshot=args.coco_zeroshot)

    split_dir = Path(args.data) / args.split
    gt = json.loads((split_dir / "_annotations.coco.json").read_text())
    files = sorted(im["file_name"] for im in gt["images"])
    if args.limit:
        files = files[: args.limit]
    dump, t0 = {}, time.time()
    for fn in files:
        dump[fn] = predict(Image.open(split_dir / fn).convert("RGB"), args.conf)
    Path(args.out).write_text(json.dumps(dump))
    n = sum(len(v) for v in dump.values())
    print(f"wrote {args.out}: {len(dump)} images, {n} boxes, {time.time() - t0:.1f}s")


if __name__ == "__main__":
    main()
