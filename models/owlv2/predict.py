"""Predict a split with a fine-tuned OWLv2 dir and write the interchange dump.

  python predict.py --model /workspace/runs/peft/hf --split valid --out valid.json [--limit 2]

Path per image (same as the zero-shot adapter): PIL RGB -> Owlv2Processor (pad to
square, 960) -> fp32 forward with the 5 fixed prompts -> per-(token, class) sigmoid
scores >= 0.01, top 300, optional class-wise NMS (chosen on val, stored in
ffm_owlv2.json) -> boxes * max(W, H), clipped to the image.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import torch
from PIL import Image

sys.path.insert(0, str(Path(__file__).parent))
import owl  # noqa: E402


class Predictor:
    def __init__(self, model_dir: str, dtype=torch.float32, nms_iou="auto"):
        from transformers import Owlv2ForObjectDetection, Owlv2Processor

        local = (Path(model_dir) / "preprocessor_config.json").exists()
        self.proc = Owlv2Processor.from_pretrained(model_dir if local else owl.MODEL_ID)
        self.model = Owlv2ForObjectDetection.from_pretrained(model_dir, torch_dtype=torch.float32).cuda().eval()
        self.qemb = owl.text_queries(self.proc, self.model)
        self.dtype = dtype
        if dtype != torch.float32:
            self.model.owlv2.vision_model.to(dtype)
        if nms_iou == "auto":
            meta = Path(model_dir) / "ffm_owlv2.json"
            if not meta.exists():
                from huggingface_hub import hf_hub_download

                meta = Path(hf_hub_download(model_dir, "ffm_owlv2.json"))
            nms_iou = json.loads(meta.read_text())["nms_iou"]
        self.nms_iou = nms_iou

    @torch.no_grad()
    def __call__(self, im: Image.Image, conf: float = 0.01) -> list[dict]:
        w, h = im.size
        pv = self.proc(images=im, return_tensors="pt")["pixel_values"].cuda().to(self.dtype)
        tok = owl.backbone_tokens(self.model, pv)
        lg, bx, _ = owl.heads(self.model, tok, self.qemb)
        out = owl.decode(lg[0], bx[0], w, h, thr=conf, topk=300, nms_iou=self.nms_iou)
        torch.cuda.synchronize()
        return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--data", type=Path, default=Path("/workspace/data/merged5"))
    ap.add_argument("--split", required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--limit", type=int, default=0, help="smoke: predict only N images, rest []")
    a = ap.parse_args()
    torch.backends.cuda.matmul.allow_tf32 = False  # exact fp32 for the dumps
    pred = Predictor(a.model)
    items = owl.load_split(a.data / a.split / "_annotations.coco.json")
    dump = {}
    for i, (f, *_rest) in enumerate(items):
        if a.limit and i >= a.limit:
            dump[f] = []
            continue
        dump[f] = pred(Image.open(a.data / a.split / f).convert("RGB"))
    a.out.write_text(json.dumps(dump))
    n = sum(len(v) for v in dump.values())
    print(f"wrote {a.out}: {len(dump)} images, {n} boxes, nms={pred.nms_iou}", flush=True)
    if not a.limit:
        print(f"monitor mAP: {owl.coco_map(dump, a.data / a.split / '_annotations.coco.json'):.4f}")


if __name__ == "__main__":
    main()
