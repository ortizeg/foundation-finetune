"""Fine-tune LLMDet-large on merged5 (custom loop over the HF port).

  python train.py --arm peft --out /workspace/runs/peft
  python train.py --arm full --out /workspace/runs/full

Arms (PRD section 3):
  peft: Swin-L image backbone and BERT text encoder frozen (and kept in eval mode);
        train the neck/input projections, the fusion encoder, the decoder, query
        embeddings and the heads.
  full: everything trainable; backbone + text encoder at 0.1x lr, Swin drop-path.

Selection is on val only: val mAP@50:95 (pycocotools, monitoring) every epoch; the
best epoch's weights are saved to <out>/best and early stopping uses patience.
"""

from __future__ import annotations

import argparse
import json
import math
import random
import re
import time
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torch.utils.data import DataLoader, Dataset

from llmdet_common import CLASSES, decode, label_map, load, pil_to_u8, to_pixels, tokenize

DATA = Path("/workspace/data/merged5")
# Swin stage 4 of the image backbone (round 2, E4 `mid` arm): the stage-4 blocks, the
# patch-merging layer that feeds them (HF Swin keeps it at the end of stage 3 as
# layers.2.downsample), and the stage-4 output norm.
STAGE4 = re.compile(r"^model\.backbone\..*(encoder\.layers\.3\.|encoder\.layers\.2\.downsample\."
                    r"|hidden_states_norms\.stage4\.)")


class CocoSplit(Dataset):
    def __init__(self, split: str, train: bool, root: Path = DATA) -> None:
        d = json.loads((root / split / "_annotations.coco.json").read_text())
        self.root, self.split, self.train = root, split, train
        self.images = d["images"]
        self.anns: dict[int, list] = {}
        for a in d["annotations"]:
            self.anns.setdefault(a["image_id"], []).append(a)

    def __len__(self) -> int:
        return len(self.images)

    def __getitem__(self, i: int):
        im = self.images[i]
        img = Image.open(self.root / self.split / im["file_name"]).convert("RGB")
        w, h = img.size
        boxes, labels = [], []
        for a in self.anns.get(im["id"], []):
            x, y, bw, bh = a["bbox"]
            if bw < 1 or bh < 1:
                continue
            boxes.append([(x + bw / 2) / w, (y + bh / 2) / h, bw / w, bh / h])
            labels.append(a["category_id"])
        boxes_t = torch.tensor(boxes, dtype=torch.float32).reshape(-1, 4)
        if self.train and random.random() < 0.5:
            img = img.transpose(Image.FLIP_LEFT_RIGHT)
            boxes_t[:, 0] = 1.0 - boxes_t[:, 0]
        return pil_to_u8(img), {"class_labels": torch.tensor(labels, dtype=torch.long),
                                "boxes": boxes_t}, im["file_name"], (w, h)


def collate(b):
    return [x[0] for x in b], [x[1] for x in b], [x[2] for x in b], [x[3] for x in b]


def set_trainable(model, arm: str) -> tuple[int, int, list]:
    frozen_prefixes = ("model.backbone.", "model.text_backbone.")
    groups: dict[str, list] = {"base": [], "slow": []}
    for n, p in model.named_parameters():
        is_bb = n.startswith(frozen_prefixes)
        if arm == "mid" and is_bb and STAGE4.match(n):
            p.requires_grad_(True)
            groups["slow"].append(p)
            continue
        if arm in ("peft", "mid") and is_bb:
            p.requires_grad_(False)
            continue
        p.requires_grad_(True)
        groups["slow" if is_bb else "base"].append(p)
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total = sum(p.numel() for p in model.parameters())
    return trainable, total, groups


def frozen_eval(model, arm: str) -> None:
    if arm in ("peft", "mid"):
        model.model.backbone.eval()
        model.model.text_backbone.eval()


@torch.no_grad()
def predict_split(model, processor, split: str, short: int, long_cap: int, device: str,
                  thr: float = 0.01, topk: int = 300) -> dict:
    model.eval()
    ds = CocoSplit(split, train=False)
    tok = tokenize(processor, 1, device)
    lmap = label_map(tok["input_ids"][0].cpu())
    dump = {}
    for i in range(len(ds)):
        img, _, fname, (w, h) = ds[i]
        px = to_pixels(img.to(device), short, long_cap)[None]
        with torch.autocast("cuda", dtype=torch.bfloat16):
            out = model(pixel_values=px, pixel_mask=torch.ones_like(px[:, 0], dtype=torch.long),
                        **tok)
        if i == 0:
            print(f"SHAPE predict {split} pixel_values={tuple(px.shape)} orig={w}x{h}", flush=True)
        dump[fname] = decode(out.logits[0], out.pred_boxes[0], lmap, w, h, thr, topk)
    return dump


def coco_map(dump: dict, split: str) -> dict:
    """Monitoring only (selection signal); reporting uses common/score.sh."""
    from pycocotools.coco import COCO
    from pycocotools.cocoeval import COCOeval

    gt = COCO(str(DATA / split / "_annotations.coco.json"))
    fid = {im["file_name"]: im["id"] for im in gt.dataset["images"]}
    res = []
    for f, dets in dump.items():
        for d in dets:
            x1, y1, x2, y2 = d["bbox_xyxy"]
            res.append({"image_id": fid[f], "category_id": d["class_id"],
                        "bbox": [x1, y1, x2 - x1, y2 - y1], "score": d["confidence"]})
    if not res:
        return {"map": 0.0, "map50": 0.0}
    ev = COCOeval(gt, gt.loadRes(res), "bbox")
    ev.params.maxDets = [1, 100, 300]
    ev.evaluate()
    ev.accumulate()
    prec = ev.eval["precision"][:, :, :, 0, -1]  # (iou, recall, class) at maxDets=300

    def _mean(a):
        return float(a[a > -1].mean()) if (a > -1).any() else 0.0

    per = {c: _mean(prec[0, :, k]) for k, c in enumerate(CLASSES)}
    return {"map": _mean(prec), "map50": _mean(prec[0]), "ap50": per}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--arm", choices=["peft", "mid", "full"], required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--epochs", type=int, default=36)
    ap.add_argument("--patience", type=int, default=10)
    ap.add_argument("--batch", type=int, default=4)
    ap.add_argument("--accum", type=int, default=1)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--slow-mult", type=float, default=0.1)
    ap.add_argument("--wd", type=float, default=1e-4)
    ap.add_argument("--drop-path", type=float, default=0.2)
    ap.add_argument("--clip", type=float, default=0.1)
    ap.add_argument("--warmup", type=int, default=200)
    ap.add_argument("--scales", default="480,512,544,576,608,640,672,704,736,768,800")
    ap.add_argument("--test-short", type=int, default=800)
    ap.add_argument("--long-cap", type=int, default=1333)
    ap.add_argument("--max-iters", type=int, default=0, help="smoke test")
    ap.add_argument("--eval-limit", type=int, default=0)
    ap.add_argument("--grad-ckpt", action="store_true")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--min-epochs", type=int, default=0,
                    help="patience may not stop before this epoch (E3 step floor)")
    ap.add_argument("--train-root", type=Path, default=DATA,
                    help="dir holding train/_annotations.coco.json (E3 subsets)")
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    device = "cuda"

    model, processor = load()
    model.config.auxiliary_loss = True
    if args.arm == "full" and args.drop_path > 0:
        # Swin drop-path is read per layer at construction; set the modules directly.
        # HF Swin builds nn.Identity when the config rate is 0, so install modules.
        from transformers.models.swin.modeling_swin import SwinDropPath

        blocks = [m for m in model.model.backbone.modules() if type(m).__name__ == "SwinLayer"]
        for k, m in enumerate(blocks):
            m.drop_path = SwinDropPath(args.drop_path * k / max(1, len(blocks) - 1))
        print(f"drop-path linear 0..{args.drop_path} on {len(blocks)} swin blocks", flush=True)
    if args.grad_ckpt:
        model.gradient_checkpointing_enable()
    trainable, total, groups = set_trainable(model, args.arm)
    if args.arm == "mid":
        n4 = sum(p.numel() for n, p in model.named_parameters() if STAGE4.match(n))
        assert n4 > 0, "no Swin stage-4 params matched"
        print(f"mid: Swin stage 4 trainable {n4:,} params at lr x{args.slow_mult}", flush=True)
    print(f"arm={args.arm} trainable={trainable:,} total={total:,} "
          f"({100 * trainable / total:.1f}%)", flush=True)
    param_groups = [{"params": groups["base"], "lr": args.lr}]
    if groups["slow"]:
        param_groups.append({"params": groups["slow"], "lr": args.lr * args.slow_mult})
    opt = torch.optim.AdamW(param_groups, weight_decay=args.wd)
    base_lrs = [g["lr"] for g in opt.param_groups]

    ds = CocoSplit("train", train=True, root=args.train_root)
    dl = DataLoader(ds, batch_size=args.batch, shuffle=True, num_workers=6, collate_fn=collate,
                    drop_last=True, persistent_workers=True)
    steps_per_epoch = len(dl) // args.accum
    total_steps = steps_per_epoch * args.epochs
    scales = [int(s) for s in args.scales.split(",")]
    tok = tokenize(processor, args.batch, device)

    history, best, best_ep, step, it = [], -1.0, -1, 0, 0
    shapes: dict[str, int] = {}  # E6: distinct train tensor shapes over the first 200 batches
    shape_stats = None
    t_start = time.time()
    for ep in range(1, args.epochs + 1):
        model.train()
        frozen_eval(model, args.arm)
        t0, run = time.time(), 0.0
        for imgs, targets, _, _ in dl:
            short = random.choice(scales)
            px = torch.stack([to_pixels(im.to(device, non_blocking=True), short, args.long_cap)
                              for im in imgs])
            if it == 0:
                print(f"SHAPE train batch pixel_values={tuple(px.shape)} short={short} "
                      f"long_cap={args.long_cap}", flush=True)
            if it < 200:
                k = "x".join(str(v) for v in px.shape[2:])
                shapes[k] = shapes.get(k, 0) + 1
                if it == min(199, len(dl) * args.epochs - 1):
                    hw = sorted((tuple(int(v) for v in k.split("x")) for k in shapes),
                                key=lambda t: t[0] * t[1])
                    shape_stats = {"n_batches": it + 1, "n_distinct": len(shapes),
                                   "min_hw": list(hw[0]), "max_hw": list(hw[-1]),
                                   "counts": dict(sorted(shapes.items()))}
                    print("SHAPESTATS", json.dumps(shape_stats), flush=True)
            tg = [{k: v.to(device) for k, v in t.items()} for t in targets]
            with torch.autocast("cuda", dtype=torch.bfloat16):
                out = model(pixel_values=px,
                            pixel_mask=torch.ones_like(px[:, 0], dtype=torch.long),
                            labels=tg, **tok)
            loss = out.loss / args.accum
            loss.backward()
            it += 1
            run += float(out.loss)
            if it % args.accum:
                continue
            lr_f = (min(1.0, (step + 1) / args.warmup)
                    * 0.5 * (1 + math.cos(math.pi * min(step, total_steps) / total_steps)))
            for g, b in zip(opt.param_groups, base_lrs, strict=True):
                g["lr"] = b * max(lr_f, 0.01)
            torch.nn.utils.clip_grad_norm_([p for g in param_groups for p in g["params"]],
                                           args.clip)
            opt.step()
            opt.zero_grad(set_to_none=True)
            step += 1
            if step % 20 == 0:
                print(f"ep {ep} step {step}/{total_steps} loss {float(out.loss):.4f} "
                      f"lr {opt.param_groups[0]['lr']:.2e} mem {torch.cuda.max_memory_allocated() / 2**30:.1f}G",
                      flush=True)
            if args.max_iters and step >= args.max_iters:
                break
        mean_loss = run / max(1, it - (ep - 1) * len(dl))
        dump = predict_split(model, processor, "valid", args.test_short, args.long_cap, device)
        if args.eval_limit:
            dump = dict(list(dump.items())[: args.eval_limit])
        m = coco_map(dump, "valid") if not args.eval_limit else {"map": -1, "map50": -1}
        rec = {"epoch": ep, "loss": mean_loss, "val_map": m["map"], "val_map50": m["map50"],
               "val_ap50": m.get("ap50"), "epoch_s": time.time() - t0}
        history.append(rec)
        print("EPOCH", json.dumps(rec), flush=True)
        if m["map"] > best:
            best, best_ep = m["map"], ep
            model.save_pretrained(args.out / "best")
            (args.out / "best_valid_dump.json").write_text(json.dumps(dump))
        (args.out / "history.json").write_text(json.dumps(
            {"args": {k: str(v) for k, v in vars(args).items()}, "trainable": trainable,
             "total": total, "steps_per_epoch": steps_per_epoch, "opt_steps": step,
             "n_train_images": len(ds), "best_epoch": best_ep, "best_val_map": best,
             "train_hours": (time.time() - t_start) / 3600, "train_shape_stats": shape_stats,
             "history": history}, indent=2))
        if args.max_iters or (ep - best_ep >= args.patience and ep >= args.min_epochs):
            break
    print(f"DONE best_epoch={best_ep} best_val_map={best:.4f}", flush=True)


if __name__ == "__main__":
    main()
