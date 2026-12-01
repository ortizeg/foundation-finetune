"""Fine-tune MM-Grounding-DINO Swin-B on merged5 (one arm), select by val mAP.

    python train.py --arm peft --out /workspace/runs/peft
    python train.py --arm full --out /workspace/runs/full

peft: Swin backbone + BERT text encoder frozen; feature enhancer/fusion, decoder,
      heads, projections, query embeddings trained.
full: everything trained; backbone and text encoder at lr * 0.1 (upstream's
      MM-GDINO fine-tune recipe: AdamW 1e-4, backbone lr_mult 0.1, clip 0.1).
mid:  round-2 E4. peft + the LAST Swin-B stage (encoder.layers[3] and its output norm
      hidden_states_norms["stage4"]) trainable at lr * lr_mult (0.1); BERT frozen.
      Swin stages 1-3 and BERT stay in eval mode; stage 4 is in train mode.

--train-dir (round-2 E3) swaps the training split for a clip-grouped subset
(/workspace/data/subsets/<id>/train); val stays <data>/valid.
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

sys.path.insert(0, str(Path(__file__).parent))
from mmgd import (  # noqa: E402
    MODEL_ID,
    MODEL_REVISION,
    CocoDet,
    coco_map,
    collate,
    patch_hf_loss,
    predict_split,
    text_inputs,
)


def log(f, **kw) -> None:
    line = json.dumps({"t": round(time.time()), **kw})
    print(line, flush=True)  # noqa: T201
    f.write(line + "\n")
    f.flush()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--arm", choices=["peft", "full", "mid"], required=True)
    ap.add_argument("--data", type=Path, default=Path("/workspace/data/merged5"))
    ap.add_argument("--train-dir", type=Path, default=None, help="training split dir (default <data>/train)")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--epochs", type=int, default=40)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--lr-mult", type=float, default=0.1, help="backbone/text lr multiplier (full)")
    ap.add_argument("--wd", type=float, default=1e-4)
    ap.add_argument("--bs", type=int, default=4)
    ap.add_argument("--accum", type=int, default=1)
    ap.add_argument("--clip", type=float, default=0.1)
    ap.add_argument("--warmup-iters", type=int, default=200)
    ap.add_argument("--scales", default="672,704,736,768,800,832,864,896")
    ap.add_argument("--max-size", type=int, default=1600)
    ap.add_argument("--eval-short", type=int, default=800)
    ap.add_argument("--eval-max-size", type=int, default=0,
                    help="long-side cap for in-loop val (default 0 = same as --max-size; E6 sets it apart)")
    ap.add_argument("--shape-log-batches", type=int, default=200,
                    help="log the distinct train tensor shapes over the first N batches (E6 jitter check)")
    ap.add_argument("--eval-every", type=int, default=2)
    ap.add_argument("--patience", type=int, default=5, help="evals without improvement before stopping")
    ap.add_argument("--max-iters", type=int, default=0, help="smoke test: stop after N iters")
    ap.add_argument("--grad-ckpt", action="store_true")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    args.out.mkdir(parents=True, exist_ok=True)
    logf = (args.out / "train_log.jsonl").open("a")
    dev = torch.device("cuda")

    from transformers import AutoTokenizer, MMGroundingDinoForObjectDetection

    patch_hf_loss()
    tok = AutoTokenizer.from_pretrained(MODEL_ID, revision=MODEL_REVISION)
    model = MMGroundingDinoForObjectDetection.from_pretrained(MODEL_ID, revision=MODEL_REVISION)
    model.config.auxiliary_loss = True
    model.to(dev)

    backbone = list(model.model.backbone.parameters())
    text = list(model.model.text_backbone.parameters())
    bb_ids = {id(p) for p in backbone} | {id(p) for p in text}
    swin = model.model.backbone.conv_encoder.model
    stage4 = list(swin.encoder.layers[3].parameters()) + list(swin.hidden_states_norms["stage4"].parameters())
    if args.arm in ("peft", "mid"):
        for p in backbone + text:
            p.requires_grad_(False)
    if args.arm == "mid":
        for p in stage4:
            p.requires_grad_(True)
    if args.grad_ckpt:
        model.model.text_backbone.gradient_checkpointing_enable()
    rest = [p for p in model.parameters() if id(p) not in bb_ids and p.requires_grad]
    n_total = sum(p.numel() for p in model.parameters())
    n_train = sum(p.numel() for p in model.parameters() if p.requires_grad)
    log(logf, event="params", arm=args.arm, trainable=n_train, total=n_total, frac=n_train / n_total,
        args={k: str(v) for k, v in vars(args).items()})

    def groups(ps, lr):
        dec = [p for p in ps if p.ndim > 1]
        nod = [p for p in ps if p.ndim <= 1]
        return [{"params": dec, "lr": lr, "weight_decay": args.wd},
                {"params": nod, "lr": lr, "weight_decay": 0.0}]

    pg = groups(rest, args.lr)
    if args.arm == "full":
        pg += groups(backbone + text, args.lr * args.lr_mult)
    if args.arm == "mid":
        pg += groups(stage4, args.lr * args.lr_mult)
    for g in pg:
        g["base_lr"] = g["lr"]
    opt = torch.optim.AdamW([g for g in pg if g["params"]])

    scales = [int(s) for s in args.scales.split(",")]
    ds = CocoDet(args.train_dir or args.data / "train", train=True, scales=scales, max_size=args.max_size)
    dl = torch.utils.data.DataLoader(ds, batch_size=args.bs, shuffle=True, num_workers=6, collate_fn=collate,
                                     drop_last=True, persistent_workers=True)
    steps_per_epoch = len(dl) // args.accum
    total = steps_per_epoch * args.epochs
    log(logf, event="data", train_dir=str(args.train_dir or args.data / "train"), n_images=len(ds),
        steps_per_epoch=steps_per_epoch, max_steps=total)

    def set_lr(step: int) -> None:
        if step < args.warmup_iters:
            f = (step + 1) / args.warmup_iters
        else:
            f = 0.5 * (1 + math.cos(math.pi * (step - args.warmup_iters) / max(1, total - args.warmup_iters)))
            f = max(f, 0.01)
        for g in opt.param_groups:
            g["lr"] = g["base_lr"] * f

    eval_max = args.eval_max_size or args.max_size
    shapes, img_hws = {}, {}
    best, best_ep, bad, step, it = -1.0, -1, 0, 0, 0
    t0 = time.time()
    for ep in range(1, args.epochs + 1):
        model.train()
        if args.arm in ("peft", "mid"):
            model.model.backbone.eval()
            model.model.text_backbone.eval()
        if args.arm == "mid":
            swin.encoder.layers[3].train()
            swin.hidden_states_norms["stage4"].train()
        run = []
        for px, mask, tgts, _, _ in dl:
            if it == 0:  # actual network input (E5 resize check): padded batch + real image extent
                log(logf, event="input_shape", batch=list(px.shape),
                    image_hw=[int(mask[0].sum(0).max()), int(mask[0].sum(1).max())])
            if it < args.shape_log_batches:  # E6: real variation of the train input (padded batch + per-image)
                k = (int(px.shape[2]), int(px.shape[3]))
                shapes[k] = shapes.get(k, 0) + 1
                for m in mask:
                    hw = (int(m.sum(0).max()), int(m.sum(1).max()))
                    img_hws[hw] = img_hws.get(hw, 0) + 1
                if it == args.shape_log_batches - 1:
                    def summ(d):
                        ks = sorted(d)
                        return {"n_distinct": len(ks), "min_hw": list(min(ks, key=lambda x: x[0] * x[1])),
                                "max_hw": list(max(ks, key=lambda x: x[0] * x[1])),
                                "counts": {f"{h}x{w}": c for (h, w), c in sorted(d.items())}}
                    log(logf, event="train_shapes", n_batches=args.shape_log_batches,
                        batch_tensor_hw=summ(shapes), image_hw=summ(img_hws))
            txt = text_inputs(tok, px.shape[0], dev)
            tgts = [{k: v.to(dev) for k, v in t.items()} for t in tgts]
            with torch.autocast("cuda", dtype=torch.bfloat16):
                out = model(pixel_values=px.to(dev), pixel_mask=mask.to(dev), labels=tgts, **txt)
            loss = out.loss / args.accum
            if not torch.isfinite(loss):
                log(logf, event="nonfinite", ep=ep, it=it)
                opt.zero_grad(set_to_none=True)
                it += 1
                continue
            loss.backward()
            it += 1
            run.append(float(out.loss))
            if it % args.accum == 0:
                set_lr(step)
                torch.nn.utils.clip_grad_norm_([p for g in opt.param_groups for p in g["params"]], args.clip)
                opt.step()
                opt.zero_grad(set_to_none=True)
                step += 1
            if it % 50 == 0:
                log(logf, event="iter", ep=ep, it=it, loss=float(np.mean(run[-50:])),
                    lr=opt.param_groups[0]["lr"], mem_gb=torch.cuda.max_memory_allocated() / 2**30)
            if args.max_iters and it >= args.max_iters:
                break
        log(logf, event="epoch", ep=ep, loss=float(np.mean(run)) if run else None, hours=(time.time() - t0) / 3600)
        if args.max_iters and it >= args.max_iters:
            dump = predict_split(model, tok, args.data / "valid", args.eval_short, eval_max, 0.01, dev)
            log(logf, event="smoke_val", **coco_map(dump, args.data / "valid"))
            (args.out / "smoke_valid.json").write_text(json.dumps(dump))
            break
        if ep % args.eval_every == 0 or ep == args.epochs:
            dump = predict_split(model, tok, args.data / "valid", args.eval_short, eval_max, 0.01, dev)
            m = coco_map(dump, args.data / "valid")
            log(logf, event="val", ep=ep, **m, hours=(time.time() - t0) / 3600)
            if m["map"] > best:
                best, best_ep, bad = m["map"], ep, 0
                model.save_pretrained(args.out / "best")
                tok.save_pretrained(args.out / "best")
                (args.out / "best" / "selection.json").write_text(json.dumps(
                    {"epoch": ep, "val_coco_map": m, "arm": args.arm, "trainable": n_train, "total": n_total,
                     "train_hours_so_far": (time.time() - t0) / 3600, "args": {k: str(v) for k, v in vars(args).items()}}))
            else:
                bad += 1
                if bad >= args.patience:
                    log(logf, event="early_stop", ep=ep)
                    break
    log(logf, event="done", best_map=best, best_ep=best_ep, hours=(time.time() - t0) / 3600)


if __name__ == "__main__":
    main()
