import json, math, sys
from pathlib import Path
import numpy as np
R = Path(sys.argv[1])
def V(v, src, note=None):
    d = {"value": v, "source": src}
    if note: d["note"] = note
    return d
NULL = lambda why: {"value": None, "source": None, "note": why}
def meta(p): return json.loads((R / p / "meta.json").read_text())
def hms(s):
    h, m, x = map(int, s.split(":")); return round(h + m / 60 + x / 3600, 3)

def yolo_steps(epochs, batch, nbs=64, warmup_epochs=3, n=464):
    # Ultralytics 8.x BaseTrainer accumulation rule
    nb = math.ceil(n / batch); nw = max(round(warmup_epochs * nb), 100)
    acc = max(round(nbs / batch), 1); last = -1; steps = 0
    for ep in range(epochs):
        for i in range(nb):
            ni = i + nb * ep
            if ni <= nw:
                acc = max(1, int(np.interp(ni, [0, nw], [1, nbs / batch]).round()))
            if ni - last >= acc:
                steps += 1; last = ni
    return steps, nb

rows = []
def row(slug, arm, **kw):
    r = {"slug": slug, "arm": arm}; r.update(kw); rows.append(r)

# ---------------- DEIMv2
for arm in ["full", "peft", "l_full", "l_peft"]:
    m = meta(f"deimv2/{arm}")
    ep_run = sum(1 for _ in open(R / f"deimv2/{arm}/epoch_log.jsonl"))
    big = arm.startswith("l_"); full = arm.endswith("full")
    bb_lr = 1.25e-5 if big else 2.5e-5
    row("deimv2", arm,
        seed=V(0, "meta"), gpu=V(m["gpu"], "meta"), image_size=V(m["image_size"], "meta"),
        max_epochs=V(120, "meta", "schedule string"), epochs_run=V(ep_run, "log", "epoch_log.jsonl lines (epochs 0-119)"),
        selected_epoch=V(m["selected_epoch"], "meta"),
        steps_per_epoch=V(29, "log", "train.log 'Epoch: [N] [k/29]'"),
        optimizer_steps=V(ep_run * 29, "derived"),
        effective_batch=V(16, "meta"),
        train_hours=V(hms(m["train_wall"]), "meta", f"train_wall {m['train_wall']} (= train.log 'Training time')"),
        box_shared=V(True, "meta", "both arms of this size concurrent on one GPU"),
        early_stop_rule=V("none: fixed 120 epochs, best val mAP@50:95 checkpoint kept", "meta"),
        arm_definition=V(m["arm_definition"], "meta"),
        trainable_params=V(m["trainable_params"], "meta"), total_params=V(m["total_params"], "meta"),
        lr=V({"head": 5e-4, "backbone": bb_lr if full else None}, "meta",
             "optimizer: " + m["optimizer"] + ("" if full else " (backbone frozen in peft)")),
        full_type=V("b" if full else "peft", "derived", "backbone group at 1/20 (M) or 1/40 (L) of head lr" if full else None))

# ---------------- Florence-2
for arm in ["full", "peft", "lora_all64"]:
    m = meta(f"florence2/{arm}")
    lr = {"lm_connector": m["lr"], "vision": m.get("vision_lr")} if arm == "full" else {"lora_connector": m["lr"], "vision": None}
    shared = V(False, "log", "peft 05:39-06:14 then full 06:14-06:48 UTC, sequential") if arm != "lora_all64" else V(False, "plan", "own A6000 instance 61041553")
    row("florence2", arm, seed=V(m["seed"], "meta"), gpu=V(m["gpu"], "meta"), image_size=V(m["image_size"], "meta"),
        max_epochs=V(m["max_epochs"], "meta"), epochs_run=V(m["epochs_run"], "meta"), selected_epoch=V(m["selected_epoch"], "meta"),
        steps_per_epoch=V(m["optimizer_steps"] // m["epochs_run"], "derived"), optimizer_steps=V(m["optimizer_steps"], "meta"),
        effective_batch=V(m["batch_size"], "meta"), train_hours=V(m["train_hours"], "meta"), box_shared=shared,
        early_stop_rule=V("val every 2 epochs, stop after 4 evals without improvement", "meta"),
        arm_definition=V(m["arm_definition"], "meta"), trainable_params=V(m["trainable_params"], "meta"), total_params=V(m["total_params"], "meta"),
        lr=V(lr, "meta"), full_type=V("b" if arm == "full" else "peft", "derived", "DaViT at 3e-6 vs 1.5e-5 for the rest" if arm == "full" else None))

# ---------------- LLMDet
for arm in ["full", "peft", "peft_s1", "peft_s2"]:
    m = meta(f"llmdet/{arm}"); full = arm == "full"
    steps = {"full": V(2320, "log", "'ep 20 step 2320/2320'"), "peft": V(18 * 116, "derived", "18 epochs x 116; last logged step 2080 at ep 18 (logged every 20)"),
             "peft_s1": V(2320, "log"), "peft_s2": V(2320, "log")}[arm]
    shared = {"full": V(True, "meta", "concurrent with peft seed 0"), "peft": V(True, "meta", "concurrent with full"),
              "peft_s1": V(True, "meta", "partly concurrent with full seed 0"), "peft_s2": V(False, "meta", "alone on its own A100")}[arm]
    row("llmdet", arm, seed=V(m["seed"], "meta"), gpu=V(m["gpu"], "meta"),
        image_size=V("train short side 480-800 multi-scale, test short side 800, long cap 1333", "meta"),
        max_epochs=V(m["epochs_max"], "meta"), epochs_run=V(m["epochs_run"], "meta"), selected_epoch=V(m["selected_epoch"], "meta"),
        steps_per_epoch=V(116, "log", "'step x/2320' over 20 epochs"), optimizer_steps=steps,
        effective_batch=V(4, "meta", "2 x accum 2"), train_hours=V(m["train_hours"], "meta"), box_shared=shared,
        early_stop_rule=V(m["early_stop_rule"], "meta"), arm_definition=V(m["arm_definition"], "meta"),
        trainable_params=V(m["trainable_params"], "meta"), total_params=V(m["total_params"], "meta"),
        lr=V({"head": 1e-4, "backbone_text": 1e-5 if full else None}, "meta", m["optimizer"]),
        full_type=V("b" if full else "peft", "derived", "Swin-L + BERT at 0.1x" if full else None))

# ---------------- MM-GDINO
for arm in ["full", "peft", "peft_s1", "peft_s2"]:
    m = meta(f"mmgdino/{arm}"); full = arm == "full"
    L = [json.loads(l) for l in open(R / f"mmgdino/{arm}/train_log.jsonl")]
    a = [l for l in L if l["event"] == "params"][0]["args"]
    ep_run = [l for l in L if l["event"] == "epoch"][-1]["ep"]
    spe = (464 // int(a["bs"])) // int(a["accum"])
    shared = {"full": V(False, "log", "peft run ended (t=1794899586) before full started (t=1794899672)"),
              "peft": V(False, "log", "finished before full run A started"),
              "peft_s1": V(False, "plan", "alone on its own A6000"), "peft_s2": V(False, "plan", "alone on its own A6000")}[arm]
    row("mmgdino", arm, seed=V(m["seed"], "meta"), gpu=V(m["gpu"], "meta"),
        image_size=V("train short side 672-896 multi-scale (long cap 1600); eval short side 800", "meta"),
        max_epochs=V(m["epochs_max"], "meta"), epochs_run=V(ep_run, "log", "last 'epoch' event in train_log.jsonl"),
        selected_epoch=V(m["selected_epoch"], "meta"),
        steps_per_epoch=V(spe, "derived", f"train.py: len(dl, bs={a['bs']}, drop_last) // accum {a['accum']} (args from train_log.jsonl)"),
        optimizer_steps=V(spe * ep_run, "derived", "no nonfinite-skip events in log"),
        effective_batch=V(m["batch_size"], "meta", f"bs {a['bs']} x accum {a['accum']}"),
        train_hours=V(m["train_hours"], "meta", m.get("train_hours_note")), box_shared=shared,
        early_stop_rule=V(m["early_stopping"], "meta"), arm_definition=V(m["arm_definition"], "meta"),
        trainable_params=V(m["trainable_params"], "meta"), total_params=V(m["total_params"], "meta"),
        lr=V({"head": m["lr"], "backbone_text": m["lr"] * m["backbone_text_lr_mult"] if full else None}, "meta"),
        full_type=V("b" if full else "peft", "derived", "Swin-B + BERT at 0.1x (run A, selected)" if full else None))

# ---------------- OWLv2
for arm in ["full", "peft"]:
    m = meta(f"owlv2/{arm}"); full = arm == "full"
    row("owlv2", arm, seed=V(0, "meta"), gpu=V(m["gpu"], "meta"), image_size=V("1008x1008", "meta"),
        max_epochs=V(m["epochs"], "meta", "fixed schedule"), epochs_run=V(m["epochs"], "meta" if not full else "log"),
        selected_epoch=V(m["selected_epoch"], "meta"),
        steps_per_epoch=V(116 if full else 58, "log" if full else "derived", "train.log 'epoch 12 step 1392'" if full else "summary.json steps 3480 / 60 epochs"),
        optimizer_steps=V(1392 if full else 3480, "log", "train.log" if full else "summary.json"),
        effective_batch=V(m["batch_size"], "meta"), train_hours=V(m["train_hours"], "meta"),
        box_shared=V(True, "meta", "~1.5 h sharing GPU with peft sweeps" if full else "shared GPU with the full arm"),
        early_stop_rule=V("none: fixed epochs, best val checkpoint (eval every epoch)" if full else "none: fixed 60 epochs, eval every 2, best val checkpoint", "plan"),
        arm_definition=V(m["arm_definition"], "meta"), trainable_params=V(m["trainable_params"], "meta"), total_params=V(m["total_params"], "meta"),
        lr=V(m["lr"], "meta"), full_type=V("c" if full else "peft", "derived", "text tower frozen; vision tower at 5e-6 vs heads 1e-4" if full else None))
for s in ["full_seed1", "peft_seed1", "peft_seed2"]:
    d = json.loads((R / f"owlv2/seeds/{s}/summary.json").read_text()); full = d["arm"] == "full"
    mm = meta(f"owlv2/{d['arm']}")
    row("owlv2", f"seeds/{s}", seed=V(d["seed"], "log", "summary.json"), gpu=V("RTX A6000 48GB (vast.ai, same ffm-owlv2 box)", "plan"),
        image_size=V("1008x1008", "derived", "same recipe as seed 0 meta"),
        max_epochs=V(d["epochs"], "log", "summary.json"), epochs_run=V(d["epochs"], "log", "summary.json; fixed schedule"),
        selected_epoch=V(d["best_epoch"], "log", "summary.json"),
        steps_per_epoch=V(d["steps"] // d["epochs"], "derived"), optimizer_steps=V(d["steps"], "log", "summary.json"),
        effective_batch=V(d["bs"], "log", "summary.json"), train_hours=V(round(d["train_minutes"] / 60, 3), "log", "summary.json train_minutes"),
        box_shared=NULL("same box as other owlv2 runs; overlap with other runs not recorded"),
        early_stop_rule=V("none: fixed epochs, best val checkpoint", "plan"),
        arm_definition=V(mm["arm_definition"], "meta", "seed-0 meta, same recipe"),
        trainable_params=V(d["trainable_params"], "log", "summary.json"), total_params=V(d["total_params"], "log", "summary.json"),
        lr=V({"heads": d["lr_head"], "vision_tower": d["lr_backbone"]}, "log", "summary.json"),
        full_type=V("c" if full else "peft", "derived"))

# ---------------- PaliGemma2
for arm in ["full", "peft"]:
    m = meta(f"paligemma2/{arm}")
    row("paligemma2", arm, seed=V(0, "meta"), gpu=V(m["gpu"], "meta"), image_size=V("448x448", "meta"),
        max_epochs=V(m["max_epochs"], "meta"), epochs_run=V(m["epochs_run"], "meta"), selected_epoch=V(m["selected_epoch"], "meta"),
        steps_per_epoch=V(58, "log", "'step 870/870' over 15 epochs"), optimizer_steps=V(870, "log"),
        effective_batch=V(8, "meta", "4 x accum 2"), train_hours=V(m["train_hours"], "meta"),
        box_shared=V(False, "plan", "arms ran sequentially (full OOMed concurrently, rerun alone)"),
        early_stop_rule=V(m["selection"], "meta"), arm_definition=V(m["arm_definition"], "meta"),
        trainable_params=V(m["trainable_params"], "meta"), total_params=V(m["total_params"], "meta"),
        lr=V({"trainable": m["lr"]}, "meta"), full_type=V("c" if arm == "full" else "peft", "derived", "SigLIP frozen" if arm == "full" else None))

# ---------------- Qwen3-VL
for arm in ["full", "peft", "peft_4b"]:
    m = meta(f"qwen3vl/{arm}")
    tot = {"full": 232, "peft": 290, "peft_4b": 290}[arm]
    shared = V(True, "meta", "peft 8B and peft_4b concurrent") if arm != "full" else NULL("plan lists full separately from the concurrent peft pair; whether it overlapped is not stated")
    row("qwen3vl", arm, seed=V(0, "meta"), gpu=V(m["gpu"], "meta"), image_size=V("native 1920x1080 -> 1920x1088", "meta"),
        max_epochs=V(m["epochs"], "meta", "fixed schedule"), epochs_run=V(m["epochs"], "meta"), selected_epoch=V(m["selected_epoch"], "meta"),
        steps_per_epoch=V(58, "meta"), optimizer_steps=V(tot, "log", f"'step {tot}/{tot}'"),
        effective_batch=V(8, "meta", "1 x accum 8"), train_hours=V(m["train_hours_wallclock"], "meta", "selected run only" if arm == "full" else None),
        box_shared=shared, early_stop_rule=V("none: fixed epochs, checkpoint each epoch, best val selected", "plan"),
        arm_definition=V(m["arm_definition"], "meta"), trainable_params=V(m["trainable_params"], "meta"), total_params=V(m["total_params"], "meta"),
        lr=V({"trainable": m["lr"]}, "meta"), full_type=V("c" if arm == "full" else "peft", "derived", "vision tower + mergers frozen (and 4B, not 8B)" if arm == "full" else None))

# ---------------- SAM 3
for arm in ["full", "peft"]:
    m = meta(f"sam3/{arm}"); full = arm == "full"
    row("sam3", arm, seed=V(0, "meta"), gpu=V(m["gpu"], "meta"), image_size=V("1008x1008 (train random resize 480-1008 + pad)", "meta"),
        max_epochs=V(m["epochs_max"], "meta"), epochs_run=V(m["epochs_run"], "meta"), selected_epoch=V(m["selected_epoch"], "meta"),
        steps_per_epoch=V(232, "log", "'Train Epoch: [N][k/232]'"), optimizer_steps=V(232 * m["epochs_run"], "derived"),
        effective_batch=V(2, "meta"), train_hours=V(m["train_hours"], "meta"), box_shared=V(True, "meta", "both arms concurrent on one A100"),
        early_stop_rule=V(m["early_stop_rule"], "meta"), arm_definition=V(m["arm_definition"], "meta"),
        trainable_params=V(m["trainable_params"], "meta"), total_params=V(m["total_params"], "meta"),
        lr=V({"transformer_heads": 8e-5, "vision_backbone": 2.5e-5 if full else None, "vision_layer_decay": 0.9 if full else None, "text_backbone": 5e-6 if full else None}, "meta", "recipe string; trunk and text frozen in peft"),
        full_type=V("b" if full else "peft", "derived", "ViT trunk 2.5e-5 with layer decay 0.9, text 5e-6, rest 8e-5" if full else None))

# ---------------- SmolVLM2
for arm in ["full", "peft"]:
    m = meta(f"smolvlm2/{arm}")
    last = 240 if arm == "full" else 260
    row("smolvlm2", arm, seed=V(0, "meta"), gpu=V(m["gpu"], "meta"), image_size=NULL("not in meta.json, logs or plan as a pixel size"),
        max_epochs=V(m["max_epochs"], "meta"), epochs_run=V(m["epochs_run"], "meta", "manual stop; run was mid-epoch 9"),
        selected_epoch=V(m["selected_epoch"], "meta"),
        steps_per_epoch=V(29, "log", "'step x/348' over 12 epochs"),
        optimizer_steps=V(last, "log", f"last logged step (every 10) was {last}, in epoch 9; true count {last}-{last+9}"),
        effective_batch=V(16, "meta", "4 x accum 4"), train_hours=V(m["train_hours"], "meta"),
        box_shared=V(True, "meta", "both arms concurrent on one A6000"),
        early_stop_rule=V("manual stop: 4 val passes all < 0.002 (designed rule: val every 2 epochs, patience 3)", "meta+plan"),
        arm_definition=V(m["arm_definition"], "meta"), trainable_params=V(m["trainable_params"], "meta"), total_params=V(m["total_params"], "meta"),
        lr=V({"trainable": m["lr"]}, "meta"), full_type=V("c" if arm == "full" else "peft", "derived", "SigLIP frozen" if arm == "full" else None))

# ---------------- YOLOE / YOLO-World
for arm in ["yoloe_full", "yoloe_full_640", "yoloe_peft", "yoloe_peft_640", "yoloworld_full", "yoloworld_peft"]:
    m = meta(f"yoloe/{arm}"); full = "full" in arm
    st, nb = yolo_steps(m["epochs_run"], m["batch"])
    ft = ("a" if arm.startswith("yoloe") else "c") if full else "peft"
    row("yoloe", arm, seed=V(0, "meta"), gpu=V(m["gpu"], "meta"), image_size=V(m["image_size"], "meta"),
        max_epochs=V(m["epochs_max"], "meta"), epochs_run=V(m["epochs_run"], "meta"), selected_epoch=V(m["selected_epoch"], "meta"),
        steps_per_epoch=V(round(st / m["epochs_run"], 2), "derived", f"{nb} batches of {m['batch']}/epoch, accumulate to nbs 64 (mean incl. warmup)"),
        optimizer_steps=V(st, "derived", "simulated Ultralytics accumulation rule (warmup ramps accumulate 1 -> 64/batch over max(3 ep, 100 it))"),
        effective_batch=V(64, "meta", f"nominal (nbs 64); per-step batch {m['batch']}"),
        train_hours=V(m["train_hours"], "meta"), box_shared=NULL("9 runs on one RTX 4090 box; overlap not recorded"),
        early_stop_rule=V("patience 20 epochs on val fitness" if full else "patience 15 epochs on val fitness", "plan" if not full else "plan+log"),
        arm_definition=V(m["arm_definition"], "meta"), trainable_params=V(m["trainable_params"], "meta"), total_params=V(m["total_params"], "meta"),
        lr=V({"lr0": m["lr0"]}, "meta", "uniform, linear decay to 1%"),
        full_type=V(ft, "derived", {"a": "nothing frozen, single lr0", "c": "CLIP text encoder frozen"}.get(ft)))

# checks: every scored arm covered
scored = sorted(str(p.parent.relative_to(R)) for p in R.glob("*/*/test.json")) + sorted(str(p.parent.relative_to(R)) for p in R.glob("owlv2/seeds/*/test.json"))
have = {f"{r['slug']}/{r['arm']}" for r in rows}
assert set(scored) == have, (set(scored) ^ have)
LAB = {"a": "all weights, uniform recipe", "b": "all weights, pretrained parts at reduced lr (discriminative / layer-wise decay)",
       "c": "partial: part of the foundation still frozen", "peft": "peft"}
for r in rows: r["full_type"]["label"] = LAB[r["full_type"]["value"]]
out = {"description": "One row per scored arm. Every field is {value, source, note?}; source in meta/log/plan/derived; null value = not recoverable.",
       "full_type_legend": LAB, "rows": rows}
(R / "TRAINING_SUMMARY.json").write_text(json.dumps(out, indent=1))
print(len(rows))
