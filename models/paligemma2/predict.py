"""Predict a merged5 split with PaliGemma 2 and write the dump.

    # fine-tuned (peft adapter dir or full checkpoint dir)
    python predict.py --ckpt /workspace/runs/peft/best --arm peft --split test --out test.json
    # zero-shot reference
    python predict.py --model-id google/paligemma2-3b-mix-448 --split valid --out zs_valid.json

Greedy decoding; confidence per box = exp(mean log-prob) of its 4 loc tokens and
its label tokens (pg_common.parse_tokens). Every split image appears in the dump.
"""

from __future__ import annotations

import argparse
import contextlib
import io
import json
import sys
from pathlib import Path

import torch

DEV = "cuda" if torch.cuda.is_available() else "cpu"
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parent))
from pg_common import PREFIX, parse_tokens  # noqa: E402

MAX_NEW = 320  # <= 25 objects/image x ~8 tokens, plus slack


def load_jsonl(p: Path) -> list[dict]:
    return [json.loads(line) for line in Path(p).read_text().splitlines() if line.strip()]


@torch.inference_mode()
def predict_images(model, proc, images: list[Image.Image], prefix: str = PREFIX,
                   max_new: int = MAX_NEW) -> list[list[dict]]:
    """Batch of PIL images (identical prompt, so no padding) -> dump boxes per image."""
    dev = next(model.parameters()).device
    dtype = next(p for p in model.parameters() if p.is_floating_point()).dtype
    inp = proc(text=["<image>" + prefix] * len(images), images=images, return_tensors="pt").to(dev)
    inp["pixel_values"] = inp["pixel_values"].to(dtype)
    n_in = inp["input_ids"].shape[1]
    with torch.autocast(DEV, dtype=torch.bfloat16, enabled=dtype == torch.float32):
        out = model.generate(**inp, max_new_tokens=max_new, do_sample=False, use_cache=True,
                             output_scores=True, return_dict_in_generate=True)
    gen = out.sequences[:, n_in:]
    # per-token log-prob of the greedy choice (compute_transition_scores breaks on
    # PaliGemmaConfig, which has no top-level vocab_size)
    lp = torch.stack(
        [torch.log_softmax(s.float(), dim=-1).gather(1, gen[:, t : t + 1]).squeeze(1)
         for t, s in enumerate(out.scores)], dim=1)
    eos, pad = proc.tokenizer.eos_token_id, proc.tokenizer.pad_token_id
    res = []
    for b, im in enumerate(images):
        ids = gen[b].tolist()
        stop = next((i for i, t in enumerate(ids) if t in (eos, pad)), len(ids))
        toks = [t or "" for t in proc.tokenizer.convert_ids_to_tokens(ids[:stop])]  # None = id past tokenizer vocab
        res.append(parse_tokens(toks, lp[b, :stop].float().tolist(), im.width, im.height))
    return res


def predict_records(model, proc, recs: list[dict], bs: int = 8) -> dict[str, list[dict]]:
    dump: dict[str, list[dict]] = {}
    for i in range(0, len(recs), bs):
        chunk = recs[i : i + bs]
        ims = [Image.open(r["image"]).convert("RGB") for r in chunk]
        for r, boxes in zip(chunk, predict_images(model, proc, ims), strict=True):
            dump[r["file_name"]] = boxes
    return dump


def coco_map(dump: dict, ann_file: Path, file_names: list[str]) -> dict:
    """pycocotools mAP for monitoring/selection only (not for reporting)."""
    from pycocotools.coco import COCO
    from pycocotools.cocoeval import COCOeval

    with contextlib.redirect_stdout(io.StringIO()):
        gt = COCO(str(ann_file))
    ids = {im["file_name"]: im["id"] for im in gt.dataset["images"]}
    dets = []
    for fn, boxes in dump.items():
        for b in boxes:
            x1, y1, x2, y2 = b["bbox_xyxy"]
            dets.append({"image_id": ids[fn], "category_id": b["class_id"],
                         "bbox": [x1, y1, x2 - x1, y2 - y1], "score": b["confidence"]})
    n = sum(len(v) for v in dump.values())
    if not dets:
        return {"map": 0.0, "map50": 0.0, "n_boxes": 0}
    with contextlib.redirect_stdout(io.StringIO()):
        dt = gt.loadRes(dets)
        ev = COCOeval(gt, dt, "bbox")
        ev.params.imgIds = [ids[f] for f in file_names]
        ev.evaluate()
        ev.accumulate()
        ev.summarize()
    pc = ev.eval["precision"][0, :, :, 0, 2]  # AP50 per class
    ap50 = [float(pc[:, k][pc[:, k] > -1].mean()) if (pc[:, k] > -1).any() else 0.0
            for k in range(pc.shape[1])]
    return {"map": float(ev.stats[0]), "map50": float(ev.stats[1]), "n_boxes": n,
            "ap50_per_class": ap50}


def load_model(ckpt: str | None, arm: str | None, model_id: str):
    from transformers import PaliGemmaForConditionalGeneration, PaliGemmaProcessor

    if ckpt and arm == "peft":
        from peft import PeftModel

        base = PaliGemmaForConditionalGeneration.from_pretrained(model_id, torch_dtype=torch.bfloat16)
        model = PeftModel.from_pretrained(base, ckpt).merge_and_unload()
        proc = PaliGemmaProcessor.from_pretrained(ckpt)
    else:
        src = ckpt or model_id
        model = PaliGemmaForConditionalGeneration.from_pretrained(src, torch_dtype=torch.bfloat16)
        proc = PaliGemmaProcessor.from_pretrained(src)
    return model.to(DEV).eval(), proc


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default=None)
    ap.add_argument("--arm", choices=["peft", "full"], default=None)
    ap.add_argument("--model-id", default="google/paligemma2-3b-pt-448")
    ap.add_argument("--data", type=Path, default=Path("/workspace/data/merged5"))
    ap.add_argument("--split", choices=["valid", "test"], required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--bs", type=int, default=8)
    a = ap.parse_args()
    model, proc = load_model(a.ckpt, a.arm, a.model_id)
    recs = load_jsonl(a.data / "jsonl" / f"{a.split}.jsonl")
    if a.limit:
        recs = recs[: a.limit]
    dump = predict_records(model, proc, recs, bs=a.bs)
    a.out.write_text(json.dumps(dump))
    m = coco_map(dump, a.data / a.split / "_annotations.coco.json", [r["file_name"] for r in recs])
    print(f"{a.split}: {len(dump)} images, monitor metrics {json.dumps(m)}", flush=True)


if __name__ == "__main__":
    main()
