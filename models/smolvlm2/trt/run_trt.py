"""SmolVLM2 on TensorRT: val dump, token parity vs PyTorch, end-to-end latency.

    python run_trt.py --adapter /workspace/ckpt/smol_peft --engines /workspace/trt/smol \
        --out /workspace/trt/smol/out --mode val|latency|parity

Same processor, prompt, greedy decoding (max 1024 new tokens), box parsing and
confidence as smol_common.generate_dets.
"""

from __future__ import annotations

import argparse
import json
import math
import statistics
import sys
import time
from pathlib import Path

import torch
from PIL import Image
from transformers import AutoConfig, AutoProcessor

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(HERE.parents[2]))
from common.latency import time_predictor  # noqa: E402
from common.trt_gen import Engine  # noqa: E402
from smol_common import MODEL_ID, PROMPT, _user_msg, parse_boxes  # noqa: E402

MAX_NEW = 1024
NEG = -65000.0


class Pipeline:
    def __init__(self, base: str, engines: Path) -> None:
        self.proc = AutoProcessor.from_pretrained(base)
        self.tok = self.proc.tokenizer
        cfg = AutoConfig.from_pretrained(base)
        self.cfg, t = cfg, cfg.text_config
        self.embed = torch.load(engines / "embed_tokens.pt").half()
        self.vision = Engine(engines / "vision.plan")
        self.text = Engine(engines / "text.plan")
        self.layers, self.heads, self.head_dim = (t.num_hidden_layers, t.num_key_value_heads,
                                                  t.head_dim)
        theta = getattr(t, "rope_theta", None) or t.rope_parameters["rope_theta"]
        self.inv_freq = 1.0 / (theta ** (torch.arange(
            0, t.head_dim, 2, dtype=torch.float32, device="cuda") / t.head_dim))
        eot = self.tok.convert_tokens_to_ids("<end_of_utterance>")
        self.eos = {i for i in (self.tok.eos_token_id, self.tok.pad_token_id, eot) if i is not None}
        self.prompt = self.proc.apply_chat_template([_user_msg(PROMPT)],
                                                    add_generation_prompt=True, tokenize=False)
        self.cache_len = 0
        self.stats: dict[str, list[float]] = {}
        self.calls: list[dict] = []
        self.last_ids: list[int] = []

    def _alloc(self, length: int) -> None:
        shape = (self.layers, self.heads, length, self.head_dim)
        self.cache_len = length
        self.cache_k = torch.zeros(shape, dtype=torch.float16, device="cuda")
        self.cache_v = torch.zeros(shape, dtype=torch.float16, device="cuda")
        self.dummy = self.cache_k[:, :, :1].clone()

    def rope(self, pos: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        f = pos[:, None].float() * self.inv_freq
        e = torch.cat((f, f), dim=-1)[None]
        return e.cos().half(), e.sin().half()

    def _mark(self, name: str, t0: float) -> float:
        torch.cuda.synchronize()
        t1 = time.perf_counter()
        self.stats.setdefault(name, []).append((t1 - t0) * 1000)
        return t1

    @torch.no_grad()
    def __call__(self, image: Image.Image, conf: float) -> list[dict]:
        t_start = t = time.perf_counter()
        inp = self.proc(text=[self.prompt], images=[[image]], return_tensors="pt")
        pv = inp["pixel_values"][0].to("cuda", torch.float16)
        assert bool(inp["pixel_attention_mask"].all()), "engine assumes unpadded tiles"
        ids = inp["input_ids"][0]
        t = self._mark("preprocess_ms", t)
        img = self.vision(pixel_values=pv)["image_embeds"]
        t = self._mark("vision_ms", t)

        q = ids.numel()
        if self.cache_len != q + MAX_NEW:
            self._alloc(q + MAX_NEW)
        n_cache = self.cache_len
        embeds = self.embed[ids].cuda()[None]
        is_image = (ids == self.cfg.image_token_id).cuda()
        embeds[0, is_image] = img
        cos, sin = self.rope(torch.arange(q, device="cuda"))
        mask = torch.zeros((1, 1, q, 1 + q), dtype=torch.float16, device="cuda")
        mask[..., 0] = NEG
        mask[0, 0, :, 1:] = torch.triu(torch.full((q, q), NEG, dtype=torch.float16,
                                                  device="cuda"), diagonal=1)
        out = self.text(inputs_embeds=embeds, cos=cos, sin=sin, cache_k=self.dummy,
                        cache_v=self.dummy, mask=mask)
        self.cache_k.zero_()
        self.cache_v.zero_()
        self.cache_k[:, :, :q] = out["new_k"]
        self.cache_v[:, :, :q] = out["new_v"]
        logits = out["logits"][0].float()
        t = self._mark("prefill_ms", t)

        step = torch.full((1, 1, 1, n_cache + 1), NEG, dtype=torch.float16, device="cuda")
        step[..., :q] = 0
        step[..., n_cache] = 0
        new_ids: list[int] = []
        lps: list[float] = []
        past = q
        while True:
            token = int(logits.argmax())
            lps.append(float(logits[token] - torch.logsumexp(logits, dim=0)))
            new_ids.append(token)
            if token in self.eos or len(new_ids) >= MAX_NEW:
                break
            cos, sin = self.rope(torch.tensor([past], device="cuda"))
            out = self.text(inputs_embeds=self.embed[token].cuda()[None, None], cos=cos, sin=sin,
                            cache_k=self.cache_k, cache_v=self.cache_v, mask=step)
            self.cache_k[:, :, past] = out["new_k"][:, :, 0]
            self.cache_v[:, :, past] = out["new_v"][:, :, 0]
            step[..., past] = 0
            past += 1
            logits = out["logits"][0].float()
        t = self._mark("decode_ms", t)

        self.last_ids = new_ids
        n = next((k for k, x in enumerate(new_ids) if x in self.eos), len(new_ids))
        kept = new_ids[:n]
        ends, prev = [], 0
        for k in range(n):
            prev = len(self.tok.decode(kept[: k + 1], skip_special_tokens=True))
            ends.append(prev)
        text = self.tok.decode(kept, skip_special_tokens=True)
        starts = [0, *ends[:-1]]
        w, h = image.size
        dets = []
        for cid, (x1, y1, x2, y2), cs, ce in parse_boxes(text):
            toks = [k for k in range(n) if ends[k] > starts[k] and starts[k] < ce and ends[k] > cs]
            c = math.exp(sum(lps[k] for k in toks) / len(toks)) if toks else 0.0
            if c < conf:
                continue
            dets.append({"bbox_xyxy": [max(0.0, x1 / 1000 * w), max(0.0, y1 / 1000 * h),
                                       min(float(w), x2 / 1000 * w),
                                       min(float(h), y2 / 1000 * h)],
                         "class_id": cid, "confidence": c})
        dets = sorted(dets, key=lambda d: -d["confidence"])[:300]
        self._mark("postprocess_ms", t)
        self.calls.append({"tokens": len(new_ids), "hit_limit": new_ids[-1] not in self.eos,
                           "seconds": time.perf_counter() - t_start, "boxes": len(dets)})
        return dets


def parity(pipe: Pipeline, base: str, adapter: str, recs: list[dict], out: Path) -> None:
    """First 128 greedy tokens of the PyTorch fp16 model against the engines."""
    from peft import PeftModel
    from transformers import AutoModelForImageTextToText

    wanted = []
    for r in recs:
        im = Image.open(r["image"]).convert("RGB")
        pipe(im, 0.0)
        wanted.append((r, pipe.last_ids[:128]))
    del pipe.text, pipe.vision
    torch.cuda.empty_cache()
    m = AutoModelForImageTextToText.from_pretrained(base, dtype=torch.float16,
                                                    _attn_implementation="sdpa")
    m = PeftModel.from_pretrained(m, adapter).merge_and_unload().cuda().eval()
    rows = []
    for r, got in wanted:
        enc = pipe.proc(text=[pipe.prompt], images=[[Image.open(r["image"]).convert("RGB")]],
                        return_tensors="pt").to("cuda")
        enc["pixel_values"] = enc["pixel_values"].half()
        with torch.no_grad():
            seq = m.generate(**enc, max_new_tokens=128, do_sample=False)
        ref = seq[0, enc["input_ids"].shape[1]:].tolist()
        same = next((i for i, (x, y) in enumerate(zip(ref, got, strict=False)) if x != y),
                    min(len(ref), len(got)))
        rows.append({"file": r["file_name"], "torch_tokens": len(ref), "trt_tokens": len(got),
                     "common_prefix": same, "identical": ref == got})
        print(rows[-1], flush=True)  # noqa: T201
    (out / "parity.json").write_text(json.dumps(rows, indent=2))


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--base", default=MODEL_ID)
    p.add_argument("--adapter", required=True)
    p.add_argument("--engines", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--mode", choices=["val", "latency", "parity"], required=True)
    p.add_argument("--data", type=Path, default=Path("/workspace/data/merged5"))
    p.add_argument("--limit", type=int, default=0)
    p.add_argument("--passes", type=int, default=1)
    p.add_argument("--warmup", type=int, default=3)
    a = p.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    pipe = Pipeline(a.base, a.engines)
    recs = [json.loads(s) for s in (a.data / "jsonl" / "valid.jsonl").read_text().splitlines()]
    if a.mode == "parity":
        parity(pipe, a.base, a.adapter, recs[: a.limit or 5], a.out)
        return
    if a.mode == "val":
        dump = {}
        for r in recs[: a.limit or None]:
            dump[r["file_name"]] = pipe(Image.open(r["image"]).convert("RGB"), 0.0)
            print(len(dump), pipe.calls[-1], flush=True)  # noqa: T201
            (a.out / "valid.json").write_text(json.dumps(dump))
        (a.out / "valid_calls.json").write_text(json.dumps(pipe.calls))
        return
    res = time_predictor(pipe, a.data / "test", model_name="SmolVLM2-2.2B-Instruct, TensorRT",
                         dtype="fp16", passes=a.passes, warmup=a.warmup,
                         notes="TensorRT vision engine + one text engine (dynamic query and "
                               "cache length), greedy loop in Python")
    res["protocol"]["runtime"] = "TensorRT 10.3 fp16 (Python greedy loop)"
    res["output_tokens_per_call"] = {
        "mean": statistics.fmean(c["tokens"] for c in pipe.calls),
        "max": max(c["tokens"] for c in pipe.calls), "n_calls": len(pipe.calls),
        "hit_limit": sum(c["hit_limit"] for c in pipe.calls)}
    res["stage_median_ms"] = {k: statistics.median(v) for k, v in pipe.stats.items()}
    (a.out / "latency_trt_t4.json").write_text(json.dumps(res, indent=2))
    print(json.dumps({k: res[k] for k in ("reported_median_ms", "stable_within_10pct", "runs",
                                          "stage_median_ms", "output_tokens_per_call")}), flush=True)  # noqa: T201


if __name__ == "__main__":
    main()
