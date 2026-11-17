"""Same path as models/owlv2/predict.py (Predictor), on MPS/CPU, for a subset of a split."""
import json
import sys
import time
from pathlib import Path

import torch
from PIL import Image

FF = Path("/Users/ortizeg/1Projects/⛹️‍♂️ Next Play/code/foundation-finetune")
sys.path.insert(0, str(FF / "models/owlv2"))
import owl  # noqa: E402

S = Path(sys.argv[1])
split, every, out_name = sys.argv[2], int(sys.argv[3]), sys.argv[4]
model_dir = sys.argv[5] if len(sys.argv) > 5 else str(S / "peft_hf")
dev = "mps" if torch.backends.mps.is_available() else "cpu"
from transformers import Owlv2ForObjectDetection, Owlv2Processor  # noqa: E402

proc = Owlv2Processor.from_pretrained(model_dir)
model = Owlv2ForObjectDetection.from_pretrained(model_dir, torch_dtype=torch.float32).to(dev).eval()
qemb = owl.text_queries(proc, model)
items = owl.load_split(S / "merged5" / split / "_annotations.coco.json")[::every]
dump = {}
t0 = time.time()
with torch.no_grad():
    for i, (f, w, h, *_r) in enumerate(items):
        im = Image.open(S / "merged5" / split / f).convert("RGB")
        pv = proc(images=im, return_tensors="pt")["pixel_values"].to(dev)
        tok = owl.backbone_tokens(model, pv)
        lg, bx, _ = owl.heads(model, tok, qemb)
        dump[f] = owl.decode(lg[0].cpu(), bx[0].cpu(), w, h, thr=0.01, topk=300, nms_iou=None)
        if i % 10 == 0:
            print(f"{i}/{len(items)} {time.time() - t0:.0f}s", flush=True)
(S / out_name).write_text(json.dumps(dump))
# GT filtered to the predicted images
gt = json.loads((S / "merged5" / split / "_annotations.coco.json").read_text())
ids = {im["id"] for im in gt["images"] if im["file_name"] in dump}
gt["images"] = [im for im in gt["images"] if im["id"] in ids]
gt["annotations"] = [a for a in gt["annotations"] if a["image_id"] in ids]
(S / (out_name.replace(".json", "_gt.json"))).write_text(json.dumps(gt))
print("done", len(dump), sum(len(v) for v in dump.values()))
