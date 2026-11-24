"""Format oracle: merged5 val GT -> the YOLO txt labels Ultralytics trains on -> back to
original pixels exactly as Ultralytics does (xywhn * [w,h,w,h]) -> dump. Also writes the
merged5 train COCO filtered to a dump's images."""
import json
import sys
from pathlib import Path

S = Path(sys.argv[1])
M5 = S / "merged5"
coco = json.loads((M5 / "valid/_annotations.coco.json").read_text())
dump = {}
for im in coco["images"]:
    w, h = im["width"], im["height"]
    lab = M5 / "yolo/labels/valid" / (Path(im["file_name"]).stem + ".txt")
    boxes = []
    if lab.exists():
        for line in lab.read_text().splitlines():
            c, cx, cy, bw, bh = line.split()[:5]
            cx, cy, bw, bh = float(cx) * w, float(cy) * h, float(bw) * w, float(bh) * h
            boxes.append({"bbox_xyxy": [cx - bw / 2, cy - bh / 2, cx + bw / 2, cy + bh / 2],
                          "class_id": int(c), "confidence": 1.0})
    dump[im["file_name"]] = boxes
(S / "dumps/oracle_valid.json").write_text(json.dumps(dump))
print("oracle images", len(dump), "boxes", sum(map(len, dump.values())), "gt anns", len(coco["annotations"]))

# filtered train GT for the 60-image train dump
tr = json.loads((M5 / "train/_annotations.coco.json").read_text())
names = set(json.loads((S / "dumps/train60_names.json").read_text()))
ims = [im for im in tr["images"] if im["file_name"] in names]
ids = {im["id"] for im in ims}
tr2 = dict(tr, images=ims, annotations=[a for a in tr["annotations"] if a["image_id"] in ids])
(S / "train60_gt.json").write_text(json.dumps(tr2))
print("train60 gt images", len(ims), "anns", len(tr2["annotations"]))
