"""Fine-tune Florence-2-large on merged5 with the ``<OD>`` target format.

    python train.py --arm peft --out /workspace/runs/peft
    python train.py --arm full --out /workspace/runs/full

Arms:
  peft: LoRA r=16/alpha=32 (dropout 0.05) on q/k/v/out_proj of every attention block of
        the BART-style language encoder-decoder (encoder self-attn, decoder self-attn and
        cross-attn); vision-to-language connector (image_projection, image_proj_norm,
        positional/temporal embeds) trainable; DaViT vision tower, token embeddings and
        lm_head frozen.
  full: every parameter trainable; language model + connector at --lr, DaViT at --vision-lr.

Selection: greedy-decoded val mAP@50:95 (pycocotools, monitoring only) every
``--eval-every`` epochs; best checkpoint kept; early stop after ``--patience`` evals
without improvement.
"""

from __future__ import annotations

import argparse
import json
import math
import random
import sys
import time
from pathlib import Path

import numpy as np
import torch
from loguru import logger

sys.path.insert(0, str(Path(__file__).parent))
import ff2  # noqa: E402

DATA = Path("/workspace/data/merged5")


# lora_all64 (follow-up queue item 1): every nn.Linear of the language encoder-decoder layers
# (self/cross-attn q/k/v/out_proj + MLP fc1/fc2); lm_head and DaViT stay frozen.
LORA_TARGET_ALL = (r".*language_model.*\.layers\.\d+\."
                   r"((self_attn|encoder_attn)\.(q_proj|k_proj|v_proj|out_proj)|fc1|fc2)$")
LORA_ARMS = {"peft": (16, 32, ff2.LORA_TARGET), "lora_all64": (64, 128, LORA_TARGET_ALL)}


def build(arm: str, args: argparse.Namespace) -> tuple[torch.nn.Module, object, list[dict]]:
    model, processor = ff2.load_base()
    if arm in LORA_ARMS:
        from peft import LoraConfig, get_peft_model

        for p in model.parameters():
            p.requires_grad = False
        r, alpha, target = LORA_ARMS[arm]
        cfg = LoraConfig(r=r, lora_alpha=alpha, lora_dropout=0.05, target_modules=target,
                         bias="none")
        model = get_peft_model(model, cfg)
        n_lora = sum(1 for n, _ in model.named_modules() if n.endswith(".lora_A"))
        logger.info(f"{arm}: LoRA r={r} alpha={alpha} on {n_lora} linear layers")
        for n, p in model.named_parameters():
            if any(c in n for c in ff2.CONNECTOR_KEYS):
                p.requires_grad = True
        groups = [{"params": [p for p in model.parameters() if p.requires_grad],
                   "lr": args.lr, "weight_decay": 0.0}]
    else:
        vision, rest = [], []
        for n, p in model.named_parameters():
            p.requires_grad = True
            (vision if n.startswith("vision_tower") else rest).append(p)
        groups = [{"params": rest, "lr": args.lr, "weight_decay": args.wd},
                  {"params": vision, "lr": args.vision_lr, "weight_decay": args.wd}]
    return model, processor, groups


def save(model: torch.nn.Module, arm: str, out: Path, size: int) -> None:
    out.mkdir(parents=True, exist_ok=True)
    (out / "ff2.json").write_text(json.dumps({"size": size, "task": ff2.TASK}))
    if arm in LORA_ARMS:
        model.save_pretrained(str(out))  # adapter only
        torch.save(ff2.connector_state(model), out / "connector.pt")
    else:
        from safetensors.torch import save_file

        sd = {k: v.detach().cpu().contiguous() for k, v in model.state_dict().items()
              if "lm_head" not in k}
        save_file(sd, str(out / "model.safetensors"))


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--arm", choices=["peft", "lora_all64", "full"], required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--epochs", type=int, default=40)
    p.add_argument("--batch", type=int, default=8)
    p.add_argument("--lr", type=float, default=None)
    p.add_argument("--vision-lr", type=float, default=3e-6)
    p.add_argument("--wd", type=float, default=0.05)
    p.add_argument("--warmup", type=float, default=0.05)
    p.add_argument("--eval-every", type=int, default=2)
    p.add_argument("--patience", type=int, default=4)
    p.add_argument("--max-steps", type=int, default=0, help="smoke test: stop after N steps")
    p.add_argument("--eval-limit", type=int, default=0)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--accum", type=int, default=1, help="gradient accumulation steps")
    p.add_argument("--size", type=int, default=768, help="square input size (native 768)")
    args = p.parse_args()
    if args.lr is None:
        args.lr = 2e-4 if args.arm in LORA_ARMS else 1.5e-5
    args.out.mkdir(parents=True, exist_ok=True)
    logger.add(args.out / "train.log")
    logger.info(f"args {vars(args)}")

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)

    model, processor, groups = build(args.arm, args)
    ff2.set_size(processor, args.size)
    trainable, total = ff2.log_params(model)
    model.cuda()

    train = ff2.read_jsonl(DATA / "jsonl/train.jsonl")
    val = ff2.read_jsonl(DATA / "jsonl/valid.jsonl")
    if args.eval_limit:
        val = val[: args.eval_limit]
    g = torch.Generator().manual_seed(args.seed)
    loader = torch.utils.data.DataLoader(
        ff2.ODDataset(train, augment=True), batch_size=args.batch, shuffle=True,
        num_workers=6, collate_fn=ff2.Collator(processor), drop_last=True, generator=g,
        persistent_workers=True)

    opt = torch.optim.AdamW(groups, betas=(0.9, 0.999))
    steps_total = args.epochs * (len(loader) // args.accum)
    warm = max(1, int(args.warmup * steps_total))

    def lr_lambda(s: int) -> float:
        if s < warm:
            return (s + 1) / warm
        return 0.5 * (1 + math.cos(math.pi * (s - warm) / max(1, steps_total - warm)))

    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda)
    params = [q for gr in groups for q in gr["params"]]

    best, best_ep, bad, step, micro = -1.0, -1, 0, 0, 0
    history = []
    t0 = time.time()
    for ep in range(1, args.epochs + 1):
        model.train()
        losses = []
        for batch in loader:
            batch = {k: v.cuda(non_blocking=True) for k, v in batch.items()}
            with torch.autocast("cuda", dtype=torch.bfloat16):
                loss = model(**batch).loss
            (loss / args.accum).backward()
            losses.append(loss.item())
            micro += 1
            if micro % args.accum:
                continue
            torch.nn.utils.clip_grad_norm_(params, 1.0)
            opt.step()
            sched.step()
            opt.zero_grad(set_to_none=True)
            step += 1
            if step % 10 == 0:
                logger.info(f"ep {ep} step {step} loss {np.mean(losses[-10:]):.4f} "
                            f"lr {sched.get_last_lr()[0]:.2e}")
            if args.max_steps and step >= args.max_steps:
                break
        smoke = bool(args.max_steps and step >= args.max_steps)
        if ep % args.eval_every == 0 or ep == args.epochs or smoke:
            te = time.time()
            dump = ff2.predict_split(model, processor, val, batch=16)
            m = ff2.coco_map(dump, DATA / "valid/_annotations.coco.json")
            nbox = sum(len(v) for v in dump.values()) / max(1, len(dump))
            history.append({"epoch": ep, "loss": float(np.mean(losses)), **m})
            logger.info(f"EVAL ep {ep} val mAP {m['map']:.4f} mAP50 {m['map50']:.4f} "
                        f"boxes/img {nbox:.1f} ({time.time() - te:.0f}s) "
                        f"elapsed {(time.time() - t0) / 3600:.2f}h "
                        f"mem {torch.cuda.max_memory_allocated() / 2**30:.1f}GiB")
            if m["map"] > best:
                best, best_ep, bad = m["map"], ep, 0
                save(model, args.arm, args.out / "best", args.size)
                logger.info(f"new best {best:.4f} at ep {ep}")
            else:
                bad += 1
                if bad >= args.patience:
                    logger.info(f"early stop at ep {ep}")
                    break
        if smoke:
            break
    summary = {"arm": args.arm, "best_val_map_monitor": best, "selected_epoch": best_ep,
               "epochs_run": ep, "steps": step, "train_hours": (time.time() - t0) / 3600,
               "trainable_params": trainable, "total_params": total, "history": history,
               "args": {k: str(v) for k, v in vars(args).items()},
               "gpu": torch.cuda.get_device_name(0)}
    (args.out / "summary.json").write_text(json.dumps(summary, indent=2))
    logger.info(f"DONE best {best:.4f} at ep {best_ep}")


if __name__ == "__main__":
    main()
