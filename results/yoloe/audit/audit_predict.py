"""Run foundation-finetune's own yoloe predict code on chosen images.
usage: audit_predict.py S FF weights split imgsz out [n_train]"""
import json
import sys
import time
from pathlib import Path

S, FF = Path(sys.argv[1]), Path(sys.argv[2])
weights, split, imgsz, out = sys.argv[3], sys.argv[4], int(sys.argv[5]), Path(sys.argv[6])
n = int(sys.argv[7]) if len(sys.argv) > 7 else 0
sys.path.insert(0, str(FF / "models/yoloe"))
from predict import load_model, predict_image  # noqa: E402

M5 = S / "merged5"
coco = json.loads((M5 / split / "_annotations.coco.json").read_text())
images = sorted(coco["images"], key=lambda im: im["file_name"])
if n:
    step = len(images) / n
    images = [images[int(i * step)] for i in range(n)]
model = load_model(weights)
print("names", model.names, flush=True)
dump, t0 = {}, time.time()
for im in images:
    dump[im["file_name"]] = predict_image(model, str(M5 / split / im["file_name"]), 0.001, imgsz=imgsz)
out.write_text(json.dumps(dump))
print("wrote", out, len(dump), "imgs", sum(map(len, dump.values())), "boxes", f"{time.time()-t0:.0f}s", flush=True)
