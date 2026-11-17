"""draw.py S dump split outdir prefix n  -> GT (green, thin) + preds conf>=0.3 (class colours, thick)."""
import json
import sys
from pathlib import Path

from PIL import Image, ImageDraw

S, dump, split, outdir, prefix, n = Path(sys.argv[1]), sys.argv[2], sys.argv[3], Path(sys.argv[4]), sys.argv[5], int(sys.argv[6])
outdir.mkdir(parents=True, exist_ok=True)
coco = json.loads((S / "merged5" / split / "_annotations.coco.json").read_text())
byname = {im["file_name"]: im for im in coco["images"]}
anns = {}
for a in coco["annotations"]:
    anns.setdefault(a["image_id"], []).append(a)
d = json.loads(Path(dump).read_text())
names = sorted(d)
pick = [names[int(i * len(names) / n)] for i in range(n)]
COL = ["red", "orange", "blue", "magenta", "cyan"]
CLS = ["player", "ball", "referee", "rim", "number"]
for j, fn in enumerate(pick):
    im = byname[fn]
    img = Image.open(S / "merged5" / split / fn).convert("RGB")
    dr = ImageDraw.Draw(img)
    for a in anns.get(im["id"], []):
        x, y, w, h = a["bbox"]
        dr.rectangle([x, y, x + w, y + h], outline="lime", width=1)
    k = 0
    for p in d[fn]:
        if p["confidence"] < 0.3:
            continue
        k += 1
        x1, y1, x2, y2 = p["bbox_xyxy"]
        dr.rectangle([x1, y1, x2, y2], outline=COL[p["class_id"]], width=3)
        dr.text((x1 + 2, max(0, y1 - 11)), f"{CLS[p['class_id']]} {p['confidence']:.2f}", fill=COL[p["class_id"]])
    dr.text((5, 5), f"{fn[:60]}  GT={len(anns.get(im['id'], []))} lime  preds>=0.3: {k}  (red player, orange ball, blue ref, magenta rim, cyan number)", fill="yellow")
    img.save(outdir / f"{prefix}_{j}.png")
    print(outdir / f"{prefix}_{j}.png", "gt", len(anns.get(im["id"], [])), "pred>=0.3", k)
