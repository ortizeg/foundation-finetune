"""python iou_corr.py [arm prefix, default yolox_e1]. Per GT: among same-class candidates with IoU>=0.5, Spearman(IoU, score) for obj, cls, obj*cls."""
import sys
from pathlib import Path
import numpy as np
from scipy.stats import spearmanr
G = Path("/Users/ortizeg/1Projects/⛹️‍♂️ Next Play/code/foundation-finetune/models/yolox/gap")
sys.path.insert(0, str(G))
from diag import CLASSES, iou_mat, load_gt  # noqa: E402
from post import load_raw  # noqa: E402
ARM = sys.argv[1] if len(sys.argv) > 1 else "yolox_e1"
gt = load_gt("test")
res = {c: {"obj": [], "cls": [], "prod": []} for c in range(5)}
for s in range(3):
    orig, _, _ = load_raw(f"{ARM}_s{s}", "test")
    for k, c in orig.items():
        g = gt[k]
        gb, gc = (g["boxes"], g["cls"]) if isinstance(g, dict) else g
        lab = c[:, 5:].argmax(1)
        for j in range(len(gb)):
            m = lab == gc[j]
            if m.sum() < 5: continue
            iou = iou_mat(gb[j:j+1], c[m, :4])[0]
            sel = iou >= 0.5
            if sel.sum() < 5: continue
            o, p = c[m][sel, 4], c[m][sel, 5:].max(1)
            for n, v in (("obj", o), ("cls", p), ("prod", o * p)):
                r = spearmanr(iou[sel], v).statistic
                if np.isfinite(r): res[gc[j]][n].append(r)
for c in range(5):
    print(f"{CLASSES[c]:8s} n={len(res[c]['obj']):4d} " + " ".join(f"{n} {np.mean(v):+.3f}" for n, v in res[c].items()))  # noqa: T201
