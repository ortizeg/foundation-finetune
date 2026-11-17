import json, os, sys, random, time, torch
sys.path.insert(0, sys.argv[1])
import predict as P
from huggingface_hub import snapshot_download
from transformers import PaliGemmaForConditionalGeneration, PaliGemmaProcessor
from peft import PeftModel
from pg_common import PREFIX, encode_suffix
from PIL import Image
D, OUT = sys.argv[2], sys.argv[3]
tok = os.environ["HF_TOKEN"]
dev = "mps"
base = PaliGemmaForConditionalGeneration.from_pretrained(snapshot_download("google/paligemma2-3b-pt-448", token=tok), torch_dtype=torch.bfloat16)
ck = snapshot_download("ortizeg/ffm-paligemma2-peft", token=tok)
model = PeftModel.from_pretrained(base, ck).merge_and_unload().to(dev).eval()
proc = PaliGemmaProcessor.from_pretrained(ck)
P.DEV = dev
train = P.load_jsonl(f"{D}/jsonl/train.jsonl"); valid = P.load_jsonl(f"{D}/jsonl/valid.jsonl")
random.seed(0); sub = sorted(random.sample(train, 60), key=lambda r: r["file_name"])
vsub = valid[:24]
for name, recs in (("train60", sub), ("valid24", vsub)):
    t = time.time()
    dump = P.predict_records(model, proc, recs, bs=4)
    json.dump(dump, open(f"{OUT}/peft_{name}.json", "w"))
    print(name, "predicted in %.0fs" % (time.time() - t), flush=True)
    tot = n = 0
    with torch.inference_mode():
        for i in range(0, len(recs), 2):
            ch = recs[i:i+2]
            b = proc(text=["<image>"+PREFIX]*len(ch), images=[Image.open(r["image"]).convert("RGB") for r in ch],
                     suffix=[encode_suffix(r["boxes"], r["width"], r["height"]) for r in ch], return_tensors="pt", padding="longest").to(dev)
            b["pixel_values"] = b["pixel_values"].to(torch.bfloat16)
            lab = b.pop("labels")
            lg = model(**b).logits[:, :-1].float(); lab = lab[:, 1:]
            tot += torch.nn.functional.cross_entropy(lg.reshape(-1, lg.shape[-1]), lab.reshape(-1), ignore_index=-100, reduction="sum").item()
            n += (lab != -100).sum().item()
    print(name, "teacher-forced loss/token %.4f" % (tot / n), flush=True)
