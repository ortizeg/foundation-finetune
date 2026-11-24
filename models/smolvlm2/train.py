"""Train SmolVLM2-2.2B for merged5 detection. Arms: peft (Q1 QLoRA) | full (LLM + connector).

Selection: val mAP@50:95 (pycocotools, monitoring) every --eval-every epochs; best kept.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import random
import sys
import time
from pathlib import Path

os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
import numpy as np
import torch
from PIL import Image
from torch.utils.data import DataLoader, Dataset

sys.path.insert(0, str(Path(__file__).resolve().parent))
from smol_common import PROMPT, DetCollator, coco_map, load_jsonl, load_model, make_target, param_counts, predict_split


class DetDataset(Dataset):
    def __init__(self, recs):
        self.recs = recs

    def __len__(self):
        return len(self.recs)

    def __getitem__(self, i):
        r = self.recs[i]
        return Image.open(r["image"]).convert("RGB"), PROMPT, make_target(r)


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)  # noqa: T201


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--arm", required=True, choices=["peft", "full"])
    ap.add_argument("--data", default="/workspace/data/merged5")
    ap.add_argument("--out", required=True)
    ap.add_argument("--epochs", type=int, default=12)
    ap.add_argument("--lr", type=float, default=None)
    ap.add_argument("--wd", type=float, default=None)
    ap.add_argument("--bs", type=int, default=4)
    ap.add_argument("--accum", type=int, default=4)
    ap.add_argument("--eval-every", type=int, default=2)
    ap.add_argument("--eval-from", type=int, default=2)
    ap.add_argument("--patience", type=int, default=3, help="evals without improvement")
    ap.add_argument("--max-steps", type=int, default=0, help="smoke test: stop after N optimizer steps")
    ap.add_argument("--val-limit", type=int, default=0)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    lr = a.lr or (2e-4 if a.arm == "peft" else 1e-5)
    wd = a.wd if a.wd is not None else (0.01 if a.arm == "peft" else 0.1)
    random.seed(a.seed); np.random.seed(a.seed); torch.manual_seed(a.seed)
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    data = Path(a.data)
    train = load_jsonl(data / "jsonl/train.jsonl")
    val = load_jsonl(data / "jsonl/valid.jsonl")
    if a.val_limit:
        val = val[:a.val_limit]

    model, processor = load_model(a.arm, train=True)
    pc = param_counts(model)
    log(f"arm={a.arm} lr={lr} wd={wd} params trainable={pc['trainable']:,} total={pc['total']:,}")
    params = [p for p in model.parameters() if p.requires_grad]
    if a.arm == "peft":
        opt = torch.optim.AdamW(params, lr=lr, weight_decay=wd)
    else:
        import bitsandbytes as bnb
        opt = bnb.optim.AdamW8bit(params, lr=lr, weight_decay=wd)
    # Q1: cosine over epochs, eta_min = 1% lr, no warmup (stepped per optimizer step here)
    dl = DataLoader(DetDataset(train), batch_size=a.bs, shuffle=True, num_workers=4,
                    collate_fn=DetCollator(processor), drop_last=False,
                    generator=torch.Generator().manual_seed(a.seed))
    steps_per_epoch = math.ceil(len(dl) / a.accum)
    total_steps = steps_per_epoch * a.epochs
    warm = 0 if a.arm == "peft" else max(1, int(0.05 * total_steps))
    def lr_at(s):
        if s < warm:
            return lr * (s + 1) / warm
        t = (s - warm) / max(1, total_steps - warm)
        return lr * (0.01 + 0.99 * 0.5 * (1 + math.cos(math.pi * t)))
    gt_val = data / "valid/_annotations.coco.json"
    hist, best, bad, step = [], -1.0, 0, 0
    t0 = time.time()
    for ep in range(1, a.epochs + 1):
        model.train()
        run_loss, nb = 0.0, 0
        for i, batch in enumerate(dl):
            batch = {k: v.to("cuda") for k, v in batch.items()}
            with torch.autocast("cuda", dtype=torch.bfloat16):
                loss = model(**batch).loss / a.accum
            loss.backward()
            run_loss += loss.item() * a.accum; nb += 1
            if (i + 1) % a.accum == 0 or i + 1 == len(dl):
                for g in opt.param_groups:
                    g["lr"] = lr_at(step)
                torch.nn.utils.clip_grad_norm_(params, 1.0)
                opt.step(); opt.zero_grad(set_to_none=True); step += 1
                if step % 10 == 0:
                    log(f"ep {ep} step {step}/{total_steps} loss {run_loss / nb:.4f} lr {lr_at(step):.2e} "
                        f"mem {torch.cuda.max_memory_allocated() / 1e9:.1f}GB")
                if a.max_steps and step >= a.max_steps:
                    break
        log(f"epoch {ep} train_loss {run_loss / max(nb, 1):.4f} elapsed {(time.time() - t0) / 60:.1f} min")
        rec = {"epoch": ep, "train_loss": run_loss / max(nb, 1)}
        if a.max_steps or (ep >= a.eval_from and (ep - a.eval_from) % a.eval_every == 0) or ep == a.epochs:
            te = time.time()
            dump, texts = predict_split(model, processor, val, batch_size=8)
            m = coco_map(dump, gt_val) if not a.val_limit else {"map5095": -1, "n_dets": sum(map(len, dump.values()))}
            rec.update({f"val_{k}": v for k, v in m.items()}); rec["eval_min"] = (time.time() - te) / 60
            log(f"epoch {ep} VAL {m} ({rec['eval_min']:.1f} min) sample: {next(iter(texts.values()))[:300]!r}")
            score = m["map5095"]
            if score > best or a.max_steps:
                best, bad = score, 0
                (out / "valid.json").write_text(json.dumps(dump))
                (out / "valid_texts.json").write_text(json.dumps(texts))
                save(model, a.arm, out / "best")
                rec["saved"] = True
                (out / "best_epoch.json").write_text(json.dumps({"epoch": ep, **m}))
            else:
                bad += 1
        hist.append(rec)
        (out / "history.json").write_text(json.dumps(hist, indent=1))
        if a.max_steps or bad >= a.patience:
            log(f"stop at epoch {ep} (best {best:.4f})")
            break
    (out / "train_meta.json").write_text(json.dumps({
        "arm": a.arm, "lr": lr, "wd": wd, "bs": a.bs, "accum": a.accum, "epochs_max": a.epochs,
        "epochs_run": hist[-1]["epoch"], "steps": step, "params": pc, "train_hours": (time.time() - t0) / 3600,
        "best_val_map5095_pycoco": best, "seed": a.seed}, indent=1))
    log("done")


def save(model, arm: str, d: Path) -> None:
    d.mkdir(parents=True, exist_ok=True)
    if arm == "peft":
        model.save_pretrained(str(d))
    else:
        from safetensors.torch import save_file
        sd = {n: p.detach().to(torch.bfloat16).contiguous() for n, p in model.named_parameters() if p.requires_grad}
        # lm_head is tied to embed_tokens in some configs; save_file rejects shared storage
        save_file({k: v.clone() for k, v in sd.items()}, str(d / "trainable.safetensors"))


if __name__ == "__main__":
    main()
