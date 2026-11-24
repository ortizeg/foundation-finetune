"""Audit: train-fit + teacher-forced loss for paligemma2 arms. Runs on the box."""
import json, os, sys, random, torch
sys.path.insert(0, "/workspace/ffm/models/paligemma2")
from huggingface_hub import snapshot_download
from pg_common import PREFIX, encode_suffix
from predict import load_model, predict_records, load_jsonl, coco_map
from PIL import Image
tok = open("/root/.hf_token").read().strip(); os.environ["HF_TOKEN"] = tok
D = "/workspace/data/merged5"; OUT = "/workspace/audit"; os.makedirs(OUT, exist_ok=True)
train = load_jsonl(f"{D}/jsonl/train.jsonl"); valid = load_jsonl(f"{D}/jsonl/valid.jsonl")
random.seed(0); sub = sorted(random.sample(train, 60), key=lambda r: r["file_name"])
json.dump([r["file_name"] for r in sub], open(f"{OUT}/train_subset.json", "w"))
for arm in sys.argv[1:]:
    ck = snapshot_download(f"ortizeg/ffm-paligemma2-{arm}", token=tok)
    model, proc = load_model(ck, arm, "google/paligemma2-3b-pt-448")
    n_tr = sum(p.numel() for p in model.parameters()); print(arm, "params", n_tr, flush=True)
    for name, recs in (("train60", sub), ("valid", valid)):
        dump = predict_records(model, proc, recs, bs=8)
        json.dump(dump, open(f"{OUT}/{arm}_{name}.json", "w"))
        ann = f"{D}/{'train' if name=='train60' else 'valid'}/_annotations.coco.json"
        print(arm, name, json.dumps(coco_map(dump, ann, [r["file_name"] for r in recs])), flush=True)
        # teacher-forced per-token loss (no aug)
        tot, n = 0.0, 0
        with torch.inference_mode():
            for i in range(0, len(recs), 1):  # bs 1: full-vocab logits OOM'd at bs 4 on 24 GB
                ch = recs[i:i+1]
                ims = [Image.open(r["image"]).convert("RGB") for r in ch]
                b = proc(text=["<image>"+PREFIX]*len(ch), images=ims,
                         suffix=[encode_suffix(r["boxes"], r["width"], r["height"]) for r in ch],
                         return_tensors="pt", padding="longest").to("cuda")
                b["pixel_values"] = b["pixel_values"].to(torch.bfloat16)
                logits = model(**{k: v for k, v in b.items() if k != "labels"}).logits
                lab = b["labels"][:, 1:]; m = lab != -100
                lg = logits[:, :-1][m].float(); del logits  # upcast only supervised positions
                l = torch.nn.functional.cross_entropy(lg, lab[m], reduction="sum")
                tot += l.item(); n += (lab != -100).sum().item()
        print(arm, name, "teacher-forced loss/token %.4f" % (tot / n), flush=True)
    del model; torch.cuda.empty_cache()
print("AUDIT DONE", flush=True)
