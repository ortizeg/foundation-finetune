"""Fine-tune Qwen3-VL for merged5 grounding (plain HF transformers + peft).

Arms:
  peft: LoRA r=16/alpha=32/dropout 0.05 on the LLM's q,k,v,o projections only;
        vision tower + merger (incl. deepstack mergers) frozen; base in bf16.
  full: every LLM parameter (embeddings, decoder, lm_head) trainable, vision tower
        + mergers frozen; fp32 master weights, bf16 autocast, AdamW.

Loss is next-token CE on the assistant answer only. Logits are computed only at
answer positions (saves several GB vs full-sequence logits over a 151k vocab).
A checkpoint is saved at the end of every epoch; selection happens on val with
predict.py + the shared scorer.

  python train.py --model Qwen/Qwen3-VL-8B-Instruct --arm peft --epochs 5 --lr 2e-4 --out /workspace/ckpt/peft8b
"""

from __future__ import annotations

import argparse
import json
import math
import random
import sys
import time
from pathlib import Path

import torch
from PIL import Image
from transformers import AutoProcessor, Qwen3VLForConditionalGeneration

sys.path.insert(0, str(Path(__file__).parent))
from qfmt import PROMPT, format_target  # noqa: E402


def build_example(processor, rec: dict) -> dict:
    img = Image.open(rec["image"]).convert("RGB")
    user = {"role": "user", "content": [{"type": "image", "image": img}, {"type": "text", "text": PROMPT}]}
    asst = {"role": "assistant", "content": [{"type": "text", "text": format_target(rec["boxes"])}]}
    full = processor.apply_chat_template([user, asst], tokenize=True, return_dict=True, return_tensors="pt")
    prompt = processor.apply_chat_template([user], tokenize=True, add_generation_prompt=True,
                                           return_dict=True, return_tensors="pt")
    n = prompt["input_ids"].shape[1]
    assert torch.equal(full["input_ids"][0, :n], prompt["input_ids"][0]), "prompt is not a prefix"
    labels = full["input_ids"].clone()
    labels[:, :n] = -100
    full["labels"] = labels
    return full


def core_and_head(model):
    m = model
    if hasattr(m, "peft_config"):
        m = m.base_model.model
    return m.model, m.lm_head


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--model", required=True)
    p.add_argument("--arm", choices=["peft", "full"], required=True)
    p.add_argument("--train", default="/workspace/data/merged5/jsonl/train.jsonl")
    p.add_argument("--out", required=True)
    p.add_argument("--epochs", type=int, default=5)
    p.add_argument("--lr", type=float, default=2e-4)
    p.add_argument("--wd", type=float, default=0.0)
    p.add_argument("--grad-accum", type=int, default=8)
    p.add_argument("--warmup", type=float, default=0.05)
    p.add_argument("--max-pixels", type=int, default=2_100_000)  # native 1920x1080 -> 1920x1088
    p.add_argument("--max-steps", type=int, default=0, help="smoke test: stop after N micro-steps")
    p.add_argument("--save-epochs", default="", help="comma list; default all")
    p.add_argument("--seed", type=int, default=0)
    args = p.parse_args()

    random.seed(args.seed)
    torch.manual_seed(args.seed)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    processor = AutoProcessor.from_pretrained(args.model)
    size = dict(processor.image_processor.size)
    size["longest_edge"] = args.max_pixels
    processor.image_processor.size = size
    print("image processor size", size, flush=True)

    dtype = torch.bfloat16 if args.arm == "peft" else torch.float32
    model = Qwen3VLForConditionalGeneration.from_pretrained(args.model, dtype=dtype,
                                                            attn_implementation="sdpa").cuda()
    model.config.use_cache = False
    for prm in model.parameters():
        prm.requires_grad = False

    if args.arm == "peft":
        from peft import LoraConfig, get_peft_model

        cfg = LoraConfig(r=16, lora_alpha=32, lora_dropout=0.05, bias="none",
                         target_modules=r".*language_model.*\.(q_proj|k_proj|v_proj|o_proj)")
        model.enable_input_require_grads()
        model = get_peft_model(model, cfg)
    else:
        core, head = core_and_head(model)
        for prm in core.language_model.parameters():
            prm.requires_grad = True
        for prm in head.parameters():
            prm.requires_grad = True
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    model.train()

    total = sum(x.numel() for x in model.parameters())
    trainable = sum(x.numel() for x in model.parameters() if x.requires_grad)
    print(f"params trainable={trainable} total={total} frac={trainable / total:.5f}", flush=True)
    (out / "params.json").write_text(json.dumps({"trainable": trainable, "total": total}))

    recs = [json.loads(line) for line in open(args.train)]
    params = [x for x in model.parameters() if x.requires_grad]
    opt = torch.optim.AdamW(params, lr=args.lr, weight_decay=args.wd, betas=(0.9, 0.999),
                            fused=True)
    steps_per_epoch = math.ceil(len(recs) / args.grad_accum)
    total_steps = steps_per_epoch * args.epochs
    warm = max(1, int(args.warmup * total_steps))

    def lr_at(step: int) -> float:
        if step < warm:
            return args.lr * (step + 1) / warm
        prog = (step - warm) / max(1, total_steps - warm)
        return args.lr * 0.5 * (1 + math.cos(math.pi * prog))

    save_epochs = {int(e) for e in args.save_epochs.split(",") if e} or set(range(1, args.epochs + 1))
    core, head = core_and_head(model)
    step, micro, t0 = 0, 0, time.time()
    for epoch in range(1, args.epochs + 1):
        order = list(range(len(recs)))
        random.shuffle(order)
        run_loss, run_n = 0.0, 0
        for i, idx in enumerate(order):
            ex = build_example(processor, recs[idx])
            ex = {k: v.cuda() for k, v in ex.items()}
            labels = ex.pop("labels")
            with torch.autocast("cuda", dtype=torch.bfloat16):
                hs = core(**ex, use_cache=False).last_hidden_state
                tgt = labels[0, 1:]
                keep = (tgt != -100).nonzero(as_tuple=True)[0]
                logits = head(hs[0, :-1][keep]).float()
            loss = torch.nn.functional.cross_entropy(logits, tgt[keep])
            (loss / args.grad_accum).backward()
            run_loss += loss.item()
            run_n += 1
            micro += 1
            if (i + 1) % args.grad_accum == 0 or i + 1 == len(order):
                for g in opt.param_groups:
                    g["lr"] = lr_at(step)
                torch.nn.utils.clip_grad_norm_(params, 1.0)
                opt.step()
                opt.zero_grad(set_to_none=True)
                step += 1
                print(f"epoch {epoch} step {step}/{total_steps} loss {run_loss / run_n:.4f} "
                      f"lr {lr_at(step - 1):.2e} tokens {ex['input_ids'].shape[1]} "
                      f"mem {torch.cuda.max_memory_allocated() / 2**30:.1f}G "
                      f"elapsed {(time.time() - t0) / 60:.1f}m", flush=True)
                run_loss, run_n = 0.0, 0
            if args.max_steps and micro >= args.max_steps:
                break
        if args.max_steps and micro >= args.max_steps:
            save_epochs.add(epoch)
        if epoch in save_epochs:
            d = out / f"epoch_{epoch}"
            if args.arm == "peft":
                model.save_pretrained(d)
            else:
                sd = {k: v.detach().to("cpu", torch.bfloat16) for k, v in model.state_dict().items()}
                model.config.torch_dtype = torch.bfloat16
                model.save_pretrained(d, state_dict=sd, safe_serialization=True)
                del sd
            processor.save_pretrained(d)
            print(f"saved {d}", flush=True)
        if args.max_steps and micro >= args.max_steps:
            break
    print(f"done in {(time.time() - t0) / 3600:.2f}h", flush=True)


if __name__ == "__main__":
    main()
