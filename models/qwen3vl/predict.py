"""Predict a split with vLLM (greedy) and write dumps with log-prob confidences.

One engine load serves the base model and any number of LoRA checkpoints:

  python predict.py --model Qwen/Qwen3-VL-8B-Instruct --split valid \
      --lora /workspace/ckpt/peft8b/epoch_1 --lora /workspace/ckpt/peft8b/epoch_2 \
      --out-dir /workspace/preds/peft8b
  python predict.py --model /workspace/ckpt/full4b/epoch_3 --split valid --out-dir ...

Writes <out-dir>/<tag>_<split>.json (dump) and <tag>_<split>_raw.jsonl (text).
Tag is the LoRA dir's name ('epoch_k') or 'base'.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

from PIL import Image
from transformers import AutoProcessor
from vllm import LLM, SamplingParams
from vllm.lora.request import LoRARequest

sys.path.insert(0, str(Path(__file__).parent))
from qfmt import PROMPT, parse_with_confidence  # noqa: E402


def token_ends(tok, ids: list[int]) -> list[int]:
    ends, prev = [], 0
    for i in range(len(ids)):
        n = len(tok.decode(ids[: i + 1], skip_special_tokens=True))
        ends.append(max(n, prev))
        prev = ends[-1]
    return ends


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--model", required=True)
    p.add_argument("--split", required=True)
    p.add_argument("--data", default="/workspace/data/merged5/jsonl")
    p.add_argument("--lora", action="append", default=[])
    p.add_argument("--include-base", action="store_true")
    p.add_argument("--out-dir", required=True)
    p.add_argument("--limit", type=int, default=0)
    p.add_argument("--max-tokens", type=int, default=2048)
    p.add_argument("--max-pixels", type=int, default=2_100_000)
    p.add_argument("--gpu-mem", type=float, default=0.85)
    args = p.parse_args()

    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    recs = [json.loads(line) for line in open(Path(args.data) / f"{args.split}.jsonl")]
    if args.limit:
        recs = recs[: args.limit]

    processor = AutoProcessor.from_pretrained(args.model)
    tok = processor.tokenizer
    msgs = [{"role": "user", "content": [{"type": "image"}, {"type": "text", "text": PROMPT}]}]
    prompt = processor.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)

    llm = LLM(model=args.model, dtype="bfloat16", max_model_len=8192, seed=0,
              limit_mm_per_prompt={"image": 1}, gpu_memory_utilization=args.gpu_mem,
              enable_lora=bool(args.lora), max_lora_rank=16, max_loras=1,
              mm_processor_kwargs={"size": {"shortest_edge": 65536, "longest_edge": args.max_pixels}})
    sp = SamplingParams(temperature=0.0, max_tokens=args.max_tokens, logprobs=1, seed=0)
    inputs = [{"prompt": prompt, "multi_modal_data": {"image": Image.open(r["image"]).convert("RGB")}}
              for r in recs]

    runs: list[tuple[str, LoRARequest | None]] = []
    if args.include_base or not args.lora:
        runs.append(("base", None))
    for i, lp in enumerate(args.lora, start=1):
        runs.append((Path(lp).name, LoRARequest(Path(lp).name, i, lp)))

    for tag, lreq in runs:
        t0 = time.time()
        outs = llm.generate(inputs, sp, lora_request=lreq)
        dump, raws, n_trunc = {}, [], 0
        for r, o in zip(recs, outs, strict=True):
            c = o.outputs[0]
            ids = list(c.token_ids)
            lps = [c.logprobs[i][t].logprob for i, t in enumerate(ids)] if c.logprobs else None
            ends = token_ends(tok, ids) if lps else None
            text = tok.decode(ids, skip_special_tokens=True)
            dump[r["file_name"]] = parse_with_confidence(text, ends, lps, r["width"], r["height"])
            n_trunc += c.finish_reason == "length"
            raws.append({"file_name": r["file_name"], "text": text, "prompt_tokens": len(o.prompt_token_ids),
                         "finish": c.finish_reason, "n_boxes": len(dump[r["file_name"]])})
        (out / f"{tag}_{args.split}.json").write_text(json.dumps(dump))
        with open(out / f"{tag}_{args.split}_raw.jsonl", "w") as f:
            for x in raws:
                f.write(json.dumps(x) + "\n")
        nb = sum(len(v) for v in dump.values())
        print(f"{tag} {args.split}: {len(recs)} images, {nb} boxes, truncated {n_trunc}, "
              f"prompt_tokens {raws[0]['prompt_tokens']}, {time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
