import json, sys
sys.path.insert(0, sys.argv[1])
from pg_common import PREFIX, encode_suffix, parse_tokens
from transformers import PaliGemmaProcessor
from PIL import Image
proc = PaliGemmaProcessor.from_pretrained("hf-internal-testing/tiny-random-PaliGemmaForConditionalGeneration")
tok = proc.tokenizer
recs=[json.loads(l) for l in open(sys.argv[2])]
s = encode_suffix(recs[0]["boxes"], recs[0]["width"], recs[0]["height"])
ids = tok(s, add_special_tokens=False)["input_ids"]
print("suffix:", s[:120]); print("tokens:", tok.convert_ids_to_tokens(ids)[:20]); print("n tokens", len(ids), "objects", len(recs[0]["boxes"]))
mx=0
dump={}
for r in recs:
    s = encode_suffix(r["boxes"], r["width"], r["height"])
    ids = tok(s, add_special_tokens=False)["input_ids"]; mx=max(mx,len(ids)+1)
    toks=[t or "" for t in tok.convert_ids_to_tokens(ids)]
    dump[r["file_name"]] = parse_tokens(toks,[0.0]*len(toks), r["width"], r["height"])
print("max suffix tokens (+eos):", mx)
json.dump(dump, open(sys.argv[3],"w"))
# masking check
im = Image.open(recs[0]["image"]).convert("RGB")
b = proc(text=["<image>"+PREFIX]*2, images=[im,im], suffix=[encode_suffix(recs[0]["boxes"],1920,1080), encode_suffix(recs[0]["boxes"][:2],1920,1080)], return_tensors="pt", padding="longest")
print("keys", list(b.keys()))
L=b["labels"][1]; ii=b["input_ids"][1]
first=(L!=-100).nonzero()[0].item()
print("first supervised pos", first, "of", len(L), "| prompt tail decoded:", repr(tok.decode(ii[first-8:first])), "| first label toks:", tok.convert_ids_to_tokens(L[first:first+7].tolist()))
lab=L[L!=-100].tolist(); print("row1 supervised tail:", tok.convert_ids_to_tokens(lab[-4:]), "n supervised", len(lab), "pad count", (ii==tok.pad_token_id).sum().item(), "padding side", tok.padding_side)
