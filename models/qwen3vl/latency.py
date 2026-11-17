"""T4 latency for a fine-tuned Qwen3-VL arm (common/latency.py protocol).

HF transformers generate (greedy, max_new_tokens 2048), fp16, batch 1, native
resolution; confidence = exp(mean token log-prob) per box, conf >= 0.25 kept.
A LoRA arm is merged into the base before timing (no adapter overhead).

  python latency.py --model ortizeg/ffm-qwen3vl-full --name "Qwen3-VL-4B (full FT)" --out latency_t4.json
  python latency.py --model Qwen/Qwen3-VL-8B-Instruct --lora ortizeg/ffm-qwen3vl-peft --quant4 ...
"""

from __future__ import annotations

import argparse
import json
import sys
import tempfile
import time
from pathlib import Path

import torch
from PIL import Image
from transformers import AutoProcessor, Qwen3VLForConditionalGeneration

HERE = Path(__file__).parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent.parent))
from common.latency import time_predictor  # noqa: E402
from qfmt import PROMPT, parse_with_confidence  # noqa: E402


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--model", required=True)
    p.add_argument("--lora", default=None)
    p.add_argument("--quant4", action="store_true", help="bnb NF4 (for >16 GB at fp16)")
    p.add_argument("--name", required=True)
    p.add_argument("--test-dir", default="/workspace/data/merged5/test")
    p.add_argument("--out", required=True)
    p.add_argument("--passes", type=int, default=3)
    p.add_argument("--warmup", type=int, default=10)
    p.add_argument("--runs", type=int, default=2)
    p.add_argument("--limit", type=int, default=0, help="time only the first N test images")
    p.add_argument("--max-pixels", type=int, default=2_100_000)
    p.add_argument("--notes", default="")
    args = p.parse_args()

    processor = AutoProcessor.from_pretrained(args.lora or args.model)
    size = dict(processor.image_processor.size)
    size["longest_edge"] = args.max_pixels
    processor.image_processor.size = size
    kw: dict = {"dtype": torch.float16, "attn_implementation": "sdpa", "device_map": "cuda"}
    if args.quant4:
        from transformers import BitsAndBytesConfig

        kw["quantization_config"] = BitsAndBytesConfig(
            load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_compute_dtype=torch.float16,
            llm_int8_skip_modules=["visual", "lm_head"])
    model = Qwen3VLForConditionalGeneration.from_pretrained(args.model, **kw)
    if args.lora:
        from peft import PeftModel

        model = PeftModel.from_pretrained(model, args.lora)
        if not args.quant4:
            model = model.merge_and_unload()
    model.eval()
    tok = processor.tokenizer
    stats: list[tuple[int, float]] = []  # (output tokens, seconds) per call

    def predict(image: Image.Image, conf: float) -> list[dict]:
        t0 = time.perf_counter()
        msgs = [{"role": "user", "content": [{"type": "image", "image": image},
                                             {"type": "text", "text": PROMPT}]}]
        inputs = processor.apply_chat_template(msgs, tokenize=True, add_generation_prompt=True,
                                               return_dict=True, return_tensors="pt").to("cuda")
        with torch.no_grad():
            out = model.generate(**inputs, max_new_tokens=2048, do_sample=False,
                                 output_scores=True, return_dict_in_generate=True)
        ids = out.sequences[0, inputs["input_ids"].shape[1]:]
        lps = model.compute_transition_scores(out.sequences, out.scores, normalize_logits=True)[0]
        ids_l, lps_l = ids.tolist(), lps.float().tolist()
        ends, prev = [], 0
        for i in range(len(ids_l)):
            n = max(len(tok.decode(ids_l[: i + 1], skip_special_tokens=True)), prev)
            ends.append(n)
            prev = n
        text = tok.decode(ids_l, skip_special_tokens=True)
        boxes = parse_with_confidence(text, ends, lps_l, image.width, image.height)
        torch.cuda.synchronize()
        stats.append((len(ids_l), time.perf_counter() - t0))
        print(f"call {len(stats)}: {len(ids_l)} tokens {stats[-1][1]:.1f}s", flush=True)
        return [b for b in boxes if b["confidence"] >= conf]

    # sanity: the fp16 model still produces boxes
    first = sorted(Path(args.test_dir).glob("*.jpg"))[0]
    print("sanity boxes:", len(predict(Image.open(first).convert("RGB"), 0.0)), flush=True)
    test_dir = Path(args.test_dir)
    if args.limit:
        sub = Path(tempfile.mkdtemp())
        for f in sorted(test_dir.glob("*.jpg"))[: args.limit]:
            (sub / f.name).symlink_to(f.resolve())
        test_dir = sub
    stats.clear()
    res = time_predictor(predict, test_dir, model_name=args.name, dtype="nf4" if args.quant4 else "fp16",
                         passes=args.passes, warmup=args.warmup, runs=args.runs, notes=args.notes)
    toks = [t for t, _ in stats]
    res["output_tokens_per_call"] = {"mean": sum(toks) / len(toks), "min": min(toks), "max": max(toks),
                                     "n_calls": len(toks)}
    res["subset"] = {"limit": args.limit or None, "warmup": args.warmup, "passes": args.passes,
                     "runs": args.runs}
    Path(args.out).write_text(json.dumps(res, indent=2))
    print(json.dumps(res, indent=2), flush=True)


if __name__ == "__main__":
    main()
