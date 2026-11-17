"""OWLv2 peft audit: oracle, trainable/grad checks, weight diff vs base."""
import json
import sys
from pathlib import Path

import numpy as np
import torch

FF = Path("/Users/ortizeg/1Projects/⛹️‍♂️ Next Play/code/foundation-finetune")
sys.path.insert(0, str(FF / "models/owlv2"))
import owl  # noqa: E402

S = Path(sys.argv[1])
data = S / "merged5"
out = {}

# 1. format oracle: GT -> training encoding (load_split) -> exact decode() -> pixels
items = owl.load_split(data / "valid/_annotations.coco.json")
dump = {}
for f, w, h, lab, bx in items:
    n = len(lab)
    lg = torch.full((5184, 5), -20.0)
    for i, c in enumerate(lab):
        lg[i, c] = 5.0
    b = torch.full((5184, 4), 0.5); b[:n] = torch.as_tensor(bx)
    dump[f] = owl.decode(lg, b, w, h)
(S / "oracle_valid.json").write_text(json.dumps(dump))
# also flip round-trip: flip twice must be identity, flip once must match mirrored pixel boxes
f, w, h, lab, bx = items[0]
fb = owl.flip_targets(bx, w, h)
out["flip_twice_maxerr"] = float(np.abs(owl.flip_targets(fb, w, h) - bx).max())
px = bx * max(w, h)
fpx = fb * max(w, h)
out["flip_cx_check_maxerr_px"] = float(np.abs((w - px[:, 0]) - fpx[:, 0]).max())

# 2. trainable params exactly as train.py, and gradient reaches every head param
proc, model = owl.load(device="cpu")
model.requires_grad_(False)
for m in owl.HEAD_MODULES:
    getattr(model, m).requires_grad_(True)
tr = sum(p.numel() for p in model.parameters() if p.requires_grad)
out["trainable"] = tr
out["trainable_names"] = sorted({n.rsplit(".", 1)[0] for n, p in model.named_parameters() if p.requires_grad})
qemb = owl.text_queries(proc, model)
torch.manual_seed(0)
tok = torch.randn(2, 72 * 72, 1024)
lg, bx, ob = owl.heads(model, tok, qemb)
tg = [(torch.tensor([0, 2, 3]), torch.tensor([[.3, .3, .05, .1], [.6, .4, .05, .12], [.9, .2, .02, .02]])),
      (torch.tensor([1]), torch.tensor([[.5, .5, .01, .01]]))]
loss, parts = owl.criterion(lg, bx, ob, tg)
loss.backward()
out["grad_norms"] = {n: float(p.grad.norm()) if p.grad is not None else None
                     for n, p in model.named_parameters() if p.requires_grad}
out["box_bias_requires_grad"] = bool(getattr(model.box_bias, "requires_grad", False))
out["box_bias_center0_sigmoid"] = torch.sigmoid(model.box_bias[0]).tolist()
out["box_bias_last_sigmoid"] = torch.sigmoid(model.box_bias[-1]).tolist()

# 3. checkpoint vs base: heads changed, vision/text tower identical
from safetensors.torch import load_file  # noqa: E402

ft = load_file(str(S / "peft_hf/model.safetensors"))
base = model.state_dict()
diff = {}
for k, v in ft.items():
    if k not in base:
        diff.setdefault("missing_in_base", []).append(k)
        continue
    d = float((v.float() - base[k].float()).abs().max())
    grp = k.split(".")[0] if not k.startswith("owlv2.") else ".".join(k.split(".")[:3])
    diff[grp] = max(diff.get(grp, 0.0), d)
out["max_abs_weight_change_by_group"] = diff
print(json.dumps(out, indent=1))
