"""Fine-tune OWLv2 (large, patch14, 960) on merged5 with the OWL-ViT/DETR set loss.

  python train.py --arm peft --out /workspace/runs/peft
  python train.py --arm full --out /workspace/runs/full

peft: everything frozen except the detector's final layer_norm, class_head, box_head
      and objectness_head (trains on cached frozen-backbone tokens).
full: peft + the whole vision tower (low lr, gradient checkpointing, bf16 autocast).
mid (round 2, E4): peft + the LAST --mid-layers (6) of the 24 ViT encoder layers and the
      vision post-LN at --lr-backbone; the frozen prefix's hidden states are cached once
      (cache.py --prefix-layers 18), the trainable suffix runs bf16 autocast + checkpointing.
The text tower is frozen in both arms; the 5 prompt embeddings are computed once.
Selection: best val mAP@50:95 (pycocotools, monitoring only) over evals.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).parent))
import owl  # noqa: E402


def count(model):
    tot = sum(p.numel() for p in model.parameters())
    tr = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return tr, tot


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--arm", choices=["peft", "mid", "full"], required=True)
    ap.add_argument("--data", type=Path, default=Path("/workspace/data/merged5"))
    ap.add_argument("--cache", type=Path, default=Path("/workspace/cache"))
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--epochs", type=int, default=40)
    ap.add_argument("--bs", type=int, default=8)
    ap.add_argument("--lr-head", type=float, default=1e-4)
    ap.add_argument("--lr-backbone", type=float, default=5e-6)
    ap.add_argument("--wd-head", type=float, default=1e-4)
    ap.add_argument("--wd-backbone", type=float, default=0.05)
    ap.add_argument("--warmup-frac", type=float, default=0.05)
    ap.add_argument("--eval-every", type=int, default=1)
    ap.add_argument("--max-steps", type=int, default=0, help="smoke test: stop after N steps")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--mid-layers", type=int, default=6, help="mid: trainable last N encoder layers")
    ap.add_argument("--mid-chunk", type=int, default=4, help="mid: images per checkpointed suffix chunk")
    ap.add_argument("--tokens-on-cpu", action="store_true", help="peft: keep cached train tokens in pinned RAM")
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(a.seed)
    rng = np.random.default_rng(a.seed)
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    dev = "cuda"

    proc, model = owl.load()
    qemb = owl.text_queries(proc, model).detach()
    model.requires_grad_(False)
    for m in owl.HEAD_MODULES:
        getattr(model, m).requires_grad_(True)
    if a.arm == "full":
        model.owlv2.vision_model.requires_grad_(True)
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    vm = model.owlv2.vision_model
    n_layers = len(vm.encoder.layers)
    n_frozen = n_layers - a.mid_layers
    if a.arm == "mid":
        for layer in vm.encoder.layers[n_frozen:]:
            layer.requires_grad_(True)
        vm.post_layernorm.requires_grad_(True)
    tr, tot = count(model)
    print(f"arm={a.arm} trainable={tr} total={tot} frac={tr / tot:.4f}", flush=True)

    train = owl.load_split(a.data / "train" / "_annotations.coco.json")
    valid = owl.load_split(a.data / "valid" / "_annotations.coco.json")
    n = len(train)
    valid_gt = a.data / "valid" / "_annotations.coco.json"

    if a.arm == "peft":
        tok_mm = np.load(a.cache / "train_tok.npy", mmap_mode="r")
        tdev = "cpu" if a.tokens_on_cpu else dev
        train_src = torch.empty(tok_mm.shape, dtype=torch.float16, device=tdev,
                                pin_memory=a.tokens_on_cpu)
        for i in range(0, len(tok_mm), 32):
            train_src[i:i + 32] = torch.from_numpy(np.ascontiguousarray(tok_mm[i:i + 32])).to(tdev)
        vt = np.load(a.cache / "valid_tok.npy", mmap_mode="r")
        valid_src = torch.from_numpy(np.ascontiguousarray(vt)).to(dev)
        del tok_mm
    elif a.arm == "mid":
        hm = np.load(a.cache / f"train_h{n_frozen}.npy", mmap_mode="r")
        train_src = torch.empty(hm.shape, dtype=torch.float16, pin_memory=True)
        for i in range(0, len(hm), 32):
            train_src[i:i + 32] = torch.from_numpy(np.ascontiguousarray(hm[i:i + 32]))
        valid_src = torch.from_numpy(np.ascontiguousarray(
            np.load(a.cache / f"valid_h{n_frozen}.npy", mmap_mode="r"))).to(dev)
        del hm
    else:
        train_src = np.load(a.cache / "train_pix.npy", mmap_mode="r")
        valid_src = np.load(a.cache / "valid_pix.npy", mmap_mode="r")
    print(f"data loaded: train rows {len(train_src)}, valid rows {len(valid_src)}", flush=True)

    head_params = [p for m in owl.HEAD_MODULES for p in getattr(model, m).parameters()]
    groups = [{"params": head_params, "lr": a.lr_head, "weight_decay": a.wd_head}]
    if a.arm == "full":
        groups.append({"params": [p for p in model.owlv2.vision_model.parameters()],
                       "lr": a.lr_backbone, "weight_decay": a.wd_backbone})
    if a.arm == "mid":
        groups.append({"params": [p for p in vm.parameters() if p.requires_grad],
                       "lr": a.lr_backbone, "weight_decay": a.wd_backbone})
    opt = torch.optim.AdamW(groups, betas=(0.9, 0.999))
    steps_per_epoch = math.ceil(n / a.bs)
    total_steps = steps_per_epoch * a.epochs
    warm = max(1, int(a.warmup_frac * total_steps))
    base = [g["lr"] for g in opt.param_groups]

    def lr_at(s):
        if s < warm:
            return (s + 1) / warm
        return 0.5 * (1 + math.cos(math.pi * (s - warm) / max(1, total_steps - warm)))

    def tokens_for(src, rows, train_mode):
        if a.arm == "peft":
            return src[torch.as_tensor(rows, device=src.device)].to(dev, non_blocking=True)
        if a.arm == "mid":
            h = src[torch.as_tensor(rows, device=src.device)].to(dev, non_blocking=True).float()
            if train_mode:
                # Per-chunk checkpointed suffix: backward recomputes one chunk's attention at a
                # time (eager fp32 softmax over 5185 tokens OOMs at 8 images on 48 GB). The heads
                # and the loss still see the whole batch, so this is exactly batch --bs.
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    return torch.cat([owl.vision_suffix(model, c, n_frozen, checkpoint=True)
                                      for c in h.split(a.mid_chunk)])
            return owl.vision_suffix(model, h, n_frozen)
        x = torch.from_numpy(np.ascontiguousarray(src[np.sort(rows)])).to(dev).float()
        order = np.argsort(np.argsort(rows))  # undo the sort used for memmap reads
        x = x[torch.as_tensor(order, device=dev)]
        if train_mode:
            with torch.autocast("cuda", dtype=torch.bfloat16):
                return owl.backbone_tokens(model, x)
        return owl.backbone_tokens(model, x)

    @torch.no_grad()
    def evaluate():
        model.eval()
        dumps = {None: {}, 0.5: {}}
        for i in range(0, len(valid), 4):
            rows = np.arange(i, min(i + 4, len(valid)))
            t = tokens_for(valid_src, rows, False)
            lg, bx, _ = owl.heads(model, t, qemb)
            for j, r in enumerate(rows):
                f, w, h, *_ = valid[r]
                for k in dumps:
                    dumps[k][f] = owl.decode(lg[j], bx[j], w, h, nms_iou=k)
        model.train()
        return {k: owl.coco_map(v, valid_gt) for k, v in dumps.items()}

    hist = []
    m0 = evaluate()
    print(f"epoch 0 (pretrained) val mAP nonms={m0[None]:.4f} nms0.5={m0[0.5]:.4f}", flush=True)
    hist.append({"epoch": 0, "map_nonms": m0[None], "map_nms05": m0[0.5]})
    best, best_ep = -1.0, 0
    step = 0
    t0 = time.time()
    model.train()
    done = False
    for ep in range(1, a.epochs + 1):
        perm = rng.permutation(n)
        agg: dict[str, float] = {}
        nb = 0
        for bi in range(0, n, a.bs):
            idx = perm[bi:bi + a.bs]
            flip = rng.random(len(idx)) < 0.5
            rows = idx + flip * n
            targets = []
            for i, fl in zip(idx, flip):
                f, w, h, lab, bx = train[i]
                b = owl.flip_targets(bx, w, h) if fl else bx
                targets.append((torch.as_tensor(lab, device=dev), torch.as_tensor(b, device=dev)))
            for g, b0 in zip(opt.param_groups, base):
                g["lr"] = b0 * lr_at(step)
            t = tokens_for(train_src, rows, True)
            lg, bx, ob = owl.heads(model, t, qemb)
            loss, parts = owl.criterion(lg, bx, ob, targets)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_([p for g in groups for p in g["params"]], 1.0)
            opt.step()
            step += 1
            nb += 1
            for k, v in {"loss": float(loss), **parts}.items():
                agg[k] = agg.get(k, 0.0) + v
            if a.max_steps and step >= a.max_steps:
                done = True
                break
        msg = " ".join(f"{k}={v / nb:.4f}" for k, v in agg.items())
        print(f"epoch {ep} step {step} {msg} elapsed={(time.time() - t0) / 60:.1f}m", flush=True)
        if ep % a.eval_every == 0 or ep == a.epochs or done:
            m = evaluate()
            hist.append({"epoch": ep, "map_nonms": m[None], "map_nms05": m[0.5], **{k: v / nb for k, v in agg.items()}})
            print(f"epoch {ep} val mAP nonms={m[None]:.4f} nms0.5={m[0.5]:.4f}", flush=True)
            score = max(m[None], m[0.5])
            if score > best:
                best, best_ep = score, ep
                if a.arm == "mid":
                    sd = {k: v.detach().cpu().clone() for k, v in model.named_parameters() if v.requires_grad}
                elif a.arm == "peft":
                    sd = {f"{mn}.{k}": v.detach().cpu().clone() for mn in owl.HEAD_MODULES
                          for k, v in getattr(model, mn).state_dict().items()}
                else:
                    sd = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
                torch.save({"state": sd, "epoch": ep, "val": m, "nms": 0.5 if m[0.5] > m[None] else None},
                           a.out / "best.pt")
                print(f"  new best {best:.4f} @ epoch {ep}", flush=True)
        (a.out / "history.json").write_text(json.dumps(hist, indent=1))
        if done:
            break

    # export the selected checkpoint as a plain HF model dir
    ck = torch.load(a.out / "best.pt", map_location="cpu")
    model.load_state_dict(ck["state"], strict=False)
    model.gradient_checkpointing_disable()
    hf = a.out / "hf"
    model.save_pretrained(hf)
    proc.save_pretrained(hf)
    summary = {"arm": a.arm, "trainable_params": tr, "total_params": tot, "best_epoch": best_ep,
               "best_val_map_monitor": best, "nms_iou": ck["nms"], "epochs": a.epochs, "bs": a.bs,
               "lr_head": a.lr_head, "lr_backbone": a.lr_backbone if a.arm != "peft" else None,
               "wd_head": a.wd_head, "wd_backbone": a.wd_backbone if a.arm != "peft" else None,
               "mid_layers": a.mid_layers if a.arm == "mid" else None,
               "prompts": owl.PROMPTS, "base_model": owl.MODEL_ID, "steps": step,
               "train_minutes": (time.time() - t0) / 60, "seed": a.seed,
               "loss": {"cls_focal": owl.W_CLS, "l1": owl.W_L1, "giou": owl.W_GIOU, "objectness_focal": owl.W_OBJ}}
    (hf / "ffm_owlv2.json").write_text(json.dumps(summary, indent=1))
    (a.out / "summary.json").write_text(json.dumps(summary, indent=1))
    print("DONE", json.dumps(summary), flush=True)


if __name__ == "__main__":
    main()
