import json
import sys
from pathlib import Path

from PIL import Image, ImageDraw

S = Path(sys.argv[1])
OUT = Path("/Users/ortizeg/1Projects/⛹️‍♂️ Next Play/code/foundation-finetune/results/owlv2/audit")
OUT.mkdir(parents=True, exist_ok=True)
VAL = Path("/Users/ortizeg/1Projects/⛹️‍♂️ Next Play/code/foundation-finetune/results/owlv2/peft/valid.json")
NAMES = ["player", "ball", "referee", "rim", "number"]
COL = ["#00ff00", "#ff8800", "#ffff00", "#ff00ff", "#00ffff"]


def draw(split, dump, files, tag):
    gt = json.loads((S / "merged5" / split / "_annotations.coco.json").read_text())
    fid = {im["file_name"]: im["id"] for im in gt["images"]}
    for j, f in enumerate(files):
        im = Image.open(S / "merged5" / split / f).convert("RGB")
        d = ImageDraw.Draw(im)
        for a in gt["annotations"]:
            if a["image_id"] == fid[f]:
                x, y, w, h = a["bbox"]
                d.rectangle([x, y, x + w, y + h], outline="red", width=4)
        for p in dump[f]:
            if p["confidence"] < 0.3:
                continue
            c = p["class_id"]
            d.rectangle(p["bbox_xyxy"], outline=COL[c], width=2)
            d.text((p["bbox_xyxy"][0] + 2, p["bbox_xyxy"][1] + 2), f"{NAMES[c]} {p['confidence']:.2f}", fill=COL[c])
        im.save(OUT / f"{tag}_{j}.png")
        print(OUT / f"{tag}_{j}.png", f)


val = json.loads(VAL.read_text())
vf = sorted(val)
draw("valid", val, [vf[5], vf[45], vf[85]], "val_peft")
tr = json.loads((S / "train_sub.json").read_text())
tf = sorted(tr)
draw("train", tr, [tf[10], tf[40]], "train_peft")
