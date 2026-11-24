import json, sys
from PIL import Image, ImageDraw
dump=json.load(open(sys.argv[1])); recs=[json.loads(l) for l in open(sys.argv[2])]; out=sys.argv[3]
C=["player","ball","referee","rim","number"]; col=["yellow","orange","cyan","magenta","lime"]
for k,idx in enumerate([0,40,80]):
    r=recs[idx]; im=Image.open(r["image"]).convert("RGB"); d=ImageDraw.Draw(im)
    for g in r["boxes"]: d.rectangle(g["bbox_xyxy"],outline="white",width=2)
    for p in dump[r["file_name"]]:
        if p["confidence"]<0.0: continue
        d.rectangle(p["bbox_xyxy"],outline=col[p["class_id"]],width=2)
        d.text((p["bbox_xyxy"][0],p["bbox_xyxy"][1]-10),f'{C[p["class_id"]]} {p["confidence"]:.2f}',fill=col[p["class_id"]])
    im.save(f"{out}/val_peft_{k}.png"); print(f"{out}/val_peft_{k}.png", len(r["boxes"]), len(dump[r["file_name"]]), sum(p["confidence"]>=0.3 for p in dump[r["file_name"]]))
