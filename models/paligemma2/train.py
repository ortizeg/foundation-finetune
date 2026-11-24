"""Fine-tune PaliGemma 2 (3B, 448 px) for merged5 detection.

Arms
  peft : LoRA r=16 / alpha=32 / dropout 0.05 on the Gemma-2 attention projections
         (q,k,v,o), SigLIP frozen, multi-modal projector trainable (the Q1 recipe
         had the connector unfrozen). bf16 weights, lr 2e-4.
  full : full Gemma-2 LM + projector trainable, SigLIP frozen. fp32 master
         weights + bf16 autocast, AdamW, lr 1e-5, weight decay 0.05.

Each eval epoch generates on `valid` (greedy), writes a dump, and computes COCO
mAP@50:95 with pycocotools (monitoring/selection only; the reported numbers come
from object-detection-eval's scorer). The best-val checkpoint is kept in
<out>/best (adapter for peft, full weights for full).

    python train.py --arm peft --data /workspace/data/merged5 --out /workspace/runs/peft
"""

from __future__ import annotations

import argparse
import json
import math
import random
import shutil
import sys
import time
from pathlib import Path

import torch

DEV = "cuda" if torch.cuda.is_available() else "cpu"
from PIL import Image
from torch.utils.data import DataLoader, Dataset

sys.path.insert(0, str(Path(__file__).resolve().parent))
from pg_common import PREFIX, encode_suffix  # noqa: E402
from predict import coco_map, load_jsonl, predict_records  # noqa: E402


class DetSet(Dataset):
    """merged5 jsonl records with optional hflip + random crop augmentation."""

    def __init__(self, recs: list[dict], aug: bool) -> None:
        self.recs, self.aug = recs, aug

    def __len__(self) -> int:
        return len(self.recs)

    def __getitem__(self, i: int) -> tuple[Image.Image, str]:
        r = self.recs[i]
        im = Image.open(r["image"]).convert("RGB")
        w, h = r["width"], r["height"]
        boxes = [dict(b) for b in r["boxes"]]
        if self.aug:
            if random.random() < 0.5:  # horizontal flip
                im = im.transpose(Image.FLIP_LEFT_RIGHT)
                for b in boxes:
                    x1, y1, x2, y2 = b["bbox_xyxy"]
                    b["bbox_xyxy"] = [w - x2, y1, w - x1, y2]
            if random.random() < 0.5:  # zoom-in crop keeping aspect, helps small objects
                s = random.uniform(0.6, 1.0)
                cw, ch = w * s, h * s
                cx, cy = random.uniform(0, w - cw), random.uniform(0, h - ch)
                kept = []
                for b in boxes:
                    x1, y1, x2, y2 = b["bbox_xyxy"]
                    nx1, ny1 = max(x1, cx), max(y1, cy)
                    nx2, ny2 = min(x2, cx + cw), min(y2, cy + ch)
                    if nx2 <= nx1 or ny2 <= ny1:
                        continue
                    if (nx2 - nx1) * (ny2 - ny1) < 0.5 * (x2 - x1) * (y2 - y1):
                        continue
                    kept.append({**b, "bbox_xyxy": [nx1 - cx, ny1 - cy, nx2 - cx, ny2 - cy]})
                boxes = kept
                im = im.crop((int(cx), int(cy), int(cx + cw), int(cy + ch)))
                w, h = im.size
        return im, encode_suffix(boxes, w, h)


def build(arm: str, model_id: str):
    from transformers import PaliGemmaForConditionalGeneration, PaliGemmaProcessor

    proc = PaliGemmaProcessor.from_pretrained(model_id)
    dtype = torch.bfloat16 if arm == "peft" else torch.float32
    model = PaliGemmaForConditionalGeneration.from_pretrained(
        model_id, torch_dtype=dtype, attn_implementation="eager")  # Gemma-2 softcapping: HF recommends eager for training
    for n, p in model.named_parameters():
        p.requires_grad = False
    if arm == "peft":
        from peft import LoraConfig, get_peft_model

        cfg = LoraConfig(
            r=16, lora_alpha=32, lora_dropout=0.05, bias="none",
            target_modules=r".*language_model.*\.(q_proj|k_proj|v_proj|o_proj)",
            modules_to_save=["multi_modal_projector"],
        )
        model = get_peft_model(model, cfg)
    else:
        for n, p in model.named_parameters():
            if "vision_tower" not in n:
                p.requires_grad = True
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    model.enable_input_require_grads()
    return model, proc


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--arm", choices=["peft", "full"], required=True)
    ap.add_argument("--model-id", default="google/paligemma2-3b-pt-448")
    ap.add_argument("--data", type=Path, default=Path("/workspace/data/merged5"))
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--epochs", type=int, default=15)
    ap.add_argument("--lr", type=float, default=None)
    ap.add_argument("--bs", type=int, default=4)
    ap.add_argument("--accum", type=int, default=2)
    ap.add_argument("--eval-every", type=int, default=1)
    ap.add_argument("--eval-from", type=int, default=3)
    ap.add_argument("--patience", type=int, default=4, help="evals without val gain")
    ap.add_argument("--max-steps", type=int, default=0, help="smoke test: stop after N steps")
    ap.add_argument("--eval-limit", type=int, default=0, help="smoke test: val images")
    ap.add_argument("--no-aug", action="store_true")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    lr = a.lr or (2e-4 if a.arm == "peft" else 1e-5)
    random.seed(a.seed)
    torch.manual_seed(a.seed)
    a.out.mkdir(parents=True, exist_ok=True)

    model, proc = build(a.arm, a.model_id)
    model.to(DEV)
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total = sum(p.numel() for p in model.parameters())
    print(f"arm={a.arm} trainable={trainable} total={total} frac={trainable / total:.4f}", flush=True)

    train = load_jsonl(a.data / "jsonl" / "train.jsonl")
    valid = load_jsonl(a.data / "jsonl" / "valid.jsonl")
    if a.eval_limit:
        valid = valid[: a.eval_limit]

    def collate(batch):
        ims, sufs = zip(*batch, strict=True)
        return proc(text=["<image>" + PREFIX] * len(ims), images=list(ims), suffix=list(sufs),
                    return_tensors="pt", padding="longest")

    dl = DataLoader(DetSet(train, aug=not a.no_aug), batch_size=a.bs, shuffle=True,
                    num_workers=a.workers, collate_fn=collate, drop_last=True)
    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=lr, weight_decay=0.0 if a.arm == "peft" else 0.05,
                            betas=(0.9, 0.999))
    steps_total = a.epochs * len(dl) // a.accum
    warm = max(1, int(0.05 * steps_total))

    def lr_at(s: int) -> float:
        if s < warm:
            return (s + 1) / warm
        return 0.5 * (1 + math.cos(math.pi * (s - warm) / max(1, steps_total - warm)))

    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_at)
    hist, best, since = [], -1.0, 0
    step, t0 = 0, time.time()
    for ep in range(1, a.epochs + 1):
        model.train()
        run = 0.0
        for it, batch in enumerate(dl):
            batch = {k: v.to(DEV) for k, v in batch.items()}
            batch["pixel_values"] = batch["pixel_values"].to(torch.bfloat16 if a.arm == "peft" else torch.float32)
            with torch.autocast(DEV, dtype=torch.bfloat16):
                loss = model(**batch).loss / a.accum
            loss.backward()
            run += loss.item() * a.accum
            if (it + 1) % a.accum == 0:
                torch.nn.utils.clip_grad_norm_(params, 1.0)
                opt.step()
                sched.step()
                opt.zero_grad(set_to_none=True)
                step += 1
                if step % 10 == 0:
                    print(f"ep {ep} step {step}/{steps_total} loss {run / (it + 1):.4f} "
                          f"lr {sched.get_last_lr()[0]:.2e} {time.time() - t0:.0f}s", flush=True)
                if a.max_steps and step >= a.max_steps:
                    break
        rec = {"epoch": ep, "train_loss": run / max(1, it + 1), "elapsed_s": time.time() - t0}
        if a.max_steps or (ep >= a.eval_from and ep % a.eval_every == 0) or ep == a.epochs:
            model.eval()
            dump = predict_records(model, proc, valid, bs=8)
            (a.out / f"valid_ep{ep}.json").write_text(json.dumps(dump))
            m = coco_map(dump, a.data / "valid" / "_annotations.coco.json",
                         [r["file_name"] for r in valid])
            rec.update(m)
            print(f"EVAL ep {ep}: {json.dumps(m)}", flush=True)
            if m["map"] > best:
                best, since = m["map"], 0
                if (a.out / "best").exists():
                    shutil.rmtree(a.out / "best")
                model.save_pretrained(a.out / "best")
                proc.save_pretrained(a.out / "best")
                shutil.copy(a.out / f"valid_ep{ep}.json", a.out / "valid_best.json")
                (a.out / "best_epoch.txt").write_text(str(ep))
            else:
                since += 1
        hist.append(rec)
        (a.out / "history.json").write_text(json.dumps(
            {"arm": a.arm, "lr": lr, "trainable": trainable, "total": total, "history": hist}, indent=1))
        if a.max_steps or since >= a.patience:
            break
    print(f"DONE best val map {best:.4f}", flush=True)


if __name__ == "__main__":
    main()
