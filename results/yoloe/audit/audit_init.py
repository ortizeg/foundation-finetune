"""Audit yoloe peft: rebuild the probe's epoch-0 init exactly as YOLOEPETrainer does,
compare it with best.pt, and save the init model as a predictable checkpoint."""
import json
import sys
from pathlib import Path

import torch

S = Path(sys.argv[1])
FF = Path(sys.argv[2])  # foundation-finetune repo
sys.path.insert(0, str(FF / "models/yoloe"))
from common_cfg import MODELS  # noqa: E402

names = MODELS["yoloe"]["names"]
data = S / "data_yoloe.yaml"
data.write_text(f"path: {S/'merged5/yolo'}\ntrain: images/train\nval: images/valid\ntest: images/test\nnames:\n"
                + "\n".join(f"  {i}: {n}" for i, n in enumerate(names)) + "\n")

from ultralytics import YOLO, YOLOE  # noqa: E402
from ultralytics.models.yolo.yoloe import YOLOEPETrainer  # noqa: E402

base = YOLOE("yoloe-26x.yaml").load("yoloe-26x-seg.pt")
tr = YOLOEPETrainer(overrides=dict(model="yoloe-26x.yaml", data=str(data), device="cpu", imgsz=1280, epochs=1,
                                   project=str(S / "runs"), name="init", exist_ok=True))
init = tr.get_model(cfg=base.model.yaml, weights=base.model).eval()
print("init text_model", getattr(init, "text_model", None))
print("init names", init.names)
head = init.model[-1]
print("head fused", head.is_fused, "nc", head.nc)

out = {}
best_ckpts = {"peft1280": S / "ffm-yoloe-yoloe-peft/best.pt", "peft640": S / "ffm-yoloe-yoloe-peft-640/best.pt"}
isd = {k: v.float() for k, v in init.state_dict().items()}
for tag, p in best_ckpts.items():
    ck = torch.load(p, map_location="cpu", weights_only=False)
    m = (ck.get("ema") or ck["model"]).float()
    print(tag, "ckpt names", m.names, "epoch", ck.get("epoch"), "train_args lr0", ck.get("train_args", {}).get("lr0"))
    bsd = m.state_dict()
    missing = sorted(set(isd) ^ set(bsd))
    changed = []
    for k in isd:
        if k not in bsd:
            continue
        a, b = isd[k], bsd[k].float()
        if a.shape != b.shape:
            changed.append((k, "SHAPE", list(a.shape), list(b.shape)))
            continue
        d = (a - b).abs().max().item()
        if d > 1e-3 * max(1.0, a.abs().max().item()):
            rel = ((a - b).norm() / (a.norm() + 1e-12)).item()
            cos = torch.nn.functional.cosine_similarity(a.flatten(), b.flatten(), dim=0).item() if a.numel() > 1 else None
            changed.append((k, round(rel, 4), None if cos is None else round(cos, 4)))
    # per-class cosine of the probed classifier rows vs their text-derived init
    rows = {}
    for br in ("cv3", "one2one_cv3"):
        for i in range(3):
            k = f"model.{len(init.model)-1}.{br}.{i}.2.weight"
            a, b = isd[k].flatten(1), bsd[k].float().flatten(1)
            rows[k] = [round(torch.nn.functional.cosine_similarity(a[c], b[c], dim=0).item(), 3) for c in range(a.shape[0])]
    out[tag] = {"key_set_diff": missing[:20], "n_changed": len(changed), "changed": changed, "row_cosine_vs_text_init": rows}
    print(tag, json.dumps(out[tag], indent=1))

# random-init control: how similar would a random 1x1 conv be to the text init? (sanity for the cosines)
k = f"model.{len(init.model)-1}.cv3.0.2.weight"
r = torch.randn_like(isd[k]).flatten(1)
out["random_row_cosine_control"] = [round(torch.nn.functional.cosine_similarity(isd[k].flatten(1)[c], r[c], dim=0).item(), 3) for c in range(r.shape[0])]
(S / "init_vs_best.json").write_text(json.dumps(out, indent=1))

# Save the init model in a best.pt-shaped checkpoint so predict.py can load it unchanged.
ck = torch.load(best_ckpts["peft1280"], map_location="cpu", weights_only=False)
ck["model"] = init.half() if False else init
ck["ema"] = None
torch.save(ck, S / "init_probe_epoch0.pt")
print("saved init checkpoint")
