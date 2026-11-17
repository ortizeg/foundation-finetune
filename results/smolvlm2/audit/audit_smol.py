"""SmolVLM2 audit (run locally on Apple MPS, bf16, no 4-bit): train-fit predict + teacher-forced loss.

Uses models/smolvlm2/smol_common.py unchanged (prompt, target, collator, generate_dets, parse).
Deviation from the box runs: peft adapter is applied to a bf16 (not NF4) base, full arm runs in
bf16 (not fp32), no CUDA autocast. Both are numerics-only differences.

  python audit_smol.py predict <peft|full> <ckpt_dir> <jsonl> <limit> <out.json> [bs]
  python audit_smol.py ablate  <arm> <ckpt_dir> <train.jsonl> <n> <out.json>
  python audit_smol.py tfloss  <peft|full|zeroshot> <ckpt_dir> <train.jsonl> <valid.jsonl> <n> <out.json>
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import torch
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "models" / "smolvlm2"))
from smol_common import MODEL_ID, PROMPT, DetCollator, load_jsonl, make_target, predict_split  # noqa: E402


def load(arm: str, ckpt: str):
    from transformers import AutoModelForImageTextToText, AutoProcessor

    proc = AutoProcessor.from_pretrained(MODEL_ID)
    model = AutoModelForImageTextToText.from_pretrained(MODEL_ID, dtype=torch.bfloat16, _attn_implementation="sdpa")
    if arm == "peft":
        from peft import PeftModel

        model = PeftModel.from_pretrained(model, ckpt)
    elif arm == "full":
        from safetensors.torch import load_file

        sd = load_file(str(Path(ckpt) / "trainable.safetensors"))
        res = model.load_state_dict(sd, strict=False)
        assert not res.unexpected_keys, res.unexpected_keys
        print("full: loaded", len(sd), "tensors; missing (frozen, expected vision only):",  # noqa: T201
              sorted({k.split(".")[1] if k.startswith("model.") else k for k in res.missing_keys}))
    return model.to("mps").eval(), proc


@torch.no_grad()
def tfloss(model, proc, recs, swap=False):
    """Mean NLL over answer tokens, split into digit tokens (coordinates) and the rest."""
    coll = DetCollator(proc)
    tok = proc.tokenizer
    digit = torch.tensor([all(c.isdigit() for c in tok.decode([i]).strip()) and tok.decode([i]).strip() != ""
                          for i in range(len(tok))])
    tot = {"digit": [0.0, 0], "other": [0.0, 0]}
    for j, r in enumerate(recs):
        img_rec = recs[(j + 1) % len(recs)] if swap else r  # swap: another frame's image, this frame's target
        b = coll([(Image.open(img_rec["image"]).convert("RGB"), PROMPT, make_target(r))])
        b = {k: v.to("mps") for k, v in b.items()}
        b["pixel_values"] = b["pixel_values"].to(torch.bfloat16)
        logits = model(**{k: v for k, v in b.items() if k != "labels"}).logits.float()
        lab = b["labels"][0, 1:]
        lp = torch.log_softmax(logits[0, :-1], -1)
        m = lab != -100
        nll = -lp[m].gather(1, lab[m][:, None]).squeeze(1).cpu()
        isd = digit[lab[m].cpu()]
        tot["digit"][0] += float(nll[isd].sum()); tot["digit"][1] += int(isd.sum())
        tot["other"][0] += float(nll[~isd].sum()); tot["other"][1] += int((~isd).sum())
    return {k: v[0] / max(v[1], 1) for k, v in tot.items()} | {"n_digit_tokens": tot["digit"][1]}


def main() -> None:
    mode, arm, ckpt = sys.argv[1:4]
    t = time.time()
    model, proc = load(arm, ckpt)
    if mode == "predict":
        recs = load_jsonl(Path(sys.argv[4]))[: int(sys.argv[5])]
        bs = int(sys.argv[7]) if len(sys.argv) > 7 else 4
        dump, texts = predict_split(model, proc, recs, batch_size=bs, autocast_bf16=False)
        out = Path(sys.argv[6])
        out.write_text(json.dumps(dump))
        out.with_name(out.stem + "_texts.json").write_text(json.dumps(texts))
        print(f"{arm}: {len(recs)} imgs {sum(map(len, dump.values()))} dets {(time.time() - t) / 60:.1f} min")  # noqa: T201
    elif mode == "ablate":  # matched vs mismatched image on the same targets
        recs = load_jsonl(Path(sys.argv[4]))[: int(sys.argv[5])]
        res = {"matched": tfloss(model, proc, recs), "swapped_image": tfloss(model, proc, recs, swap=True)}
        Path(sys.argv[6]).write_text(json.dumps(res, indent=1))
        print(arm, res, f"{(time.time() - t) / 60:.1f} min")  # noqa: T201
    else:
        n = int(sys.argv[6])
        res = {s: tfloss(model, proc, load_jsonl(Path(p))[:n]) for s, p in (("train", sys.argv[4]), ("valid", sys.argv[5]))}
        Path(sys.argv[7]).write_text(json.dumps(res, indent=1))
        print(arm, res, f"{(time.time() - t) / 60:.1f} min")  # noqa: T201


if __name__ == "__main__":
    main()
