"""PaliGemma 2 on TensorRT: val dump and end-to-end latency.

    python run_trt.py --adapter /workspace/ckpt/pg_peft448 --engines /workspace/trt/pg448 \
        --out /workspace/trt/pg448/out --mode val|latency [--limit N]

Same processor, prompt, greedy decoding (max 320 new tokens), parser and
confidence as models/paligemma2/predict.py.
"""

from __future__ import annotations

import argparse
import json
import statistics
import sys
import time
from pathlib import Path

import torch
from PIL import Image
from transformers import AutoConfig, PaliGemmaProcessor

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(HERE.parents[2]))
from common.latency import time_predictor  # noqa: E402
from common.trt_gen import Engine  # noqa: E402
from pg_common import PREFIX, parse_tokens  # noqa: E402

MAX_NEW = 320
WINDOW = 4096
NEG = -65000.0
RESIDUAL_SCALE = 8.0


class Pipeline:
    def __init__(self, base: str, adapter: str, engines: Path) -> None:
        self.proc = PaliGemmaProcessor.from_pretrained(adapter)
        cfg = AutoConfig.from_pretrained(base)
        self.cfg, t = cfg, cfg.text_config
        scale = torch.tensor(t.hidden_size**0.5, dtype=torch.float16)  # as Gemma2Model
        self.embed = torch.load(engines / "embed_tokens.pt").half() * (scale / RESIDUAL_SCALE)
        self.vision = Engine(engines / "vision.plan")
        self.text = Engine(engines / "text.plan")
        self.head_dim = t.head_dim
        self.layers, self.kv = t.num_hidden_layers, t.num_key_value_heads
        self.inv_freq = 1.0 / (t.rope_theta ** (torch.arange(
            0, t.head_dim, 2, dtype=torch.float32, device="cuda") / t.head_dim))
        self.cache_len = 0
        self.stats: dict[str, list[float]] = {}
        self.calls: list[dict] = []

    def _alloc(self, length: int) -> None:
        shape = (self.layers, self.kv, length, self.head_dim)
        self.cache_len = length
        self.cache_k = torch.zeros(shape, dtype=torch.float16, device="cuda")
        self.cache_v = torch.zeros(shape, dtype=torch.float16, device="cuda")
        self.dummy = torch.zeros((self.layers, self.kv, 1, self.head_dim), dtype=torch.float16,
                                 device="cuda")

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
        inp = self.proc(text=["<image>" + PREFIX], images=[image], return_tensors="pt")
        pv = inp["pixel_values"].to("cuda", torch.float16)
        ids = inp["input_ids"][0]
        t = self._mark("preprocess_ms", t)
        img = self.vision(pixel_values=pv)["image_embeds"]
        t = self._mark("vision_ms", t)

        q = ids.numel()
        if self.cache_len != q + MAX_NEW:
            self._alloc(q + MAX_NEW)
        n_cache = self.cache_len
        is_image = ids == self.cfg.image_token_index
        embeds = self.embed[torch.where(is_image, 0, ids)].cuda()[None]
        embeds[0, is_image.cuda()] = img[0]
        cos, sin = self.rope(torch.arange(1, q + 1, device="cuda"))  # positions are 1-indexed
        # Prefix: every position sees the whole prefix (one dummy cache slot, masked).
        mask = torch.zeros((1, 1, q, 1 + q), dtype=torch.float16, device="cuda")
        mask[..., 0] = NEG
        sliding = mask.clone()
        row = torch.arange(q, device="cuda")[:, None]
        sliding[0, 0, :, 1:] = torch.where(row - row.T >= WINDOW, NEG, 0.0)
        out = self.text(inputs_embeds=embeds, cos=cos, sin=sin, cache_k=self.dummy,
                        cache_v=self.dummy, mask=mask, mask_sliding=sliding)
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
        eos, pad = self.proc.tokenizer.eos_token_id, self.proc.tokenizer.pad_token_id
        past = q
        while True:
            token = int(logits.argmax())
            lps.append(float(logits[token] - torch.logsumexp(logits, dim=0)))
            new_ids.append(token)
            if token == eos or len(new_ids) >= MAX_NEW:
                break
            position = past + 1  # 1-indexed position of this token
            cos, sin = self.rope(torch.tensor([position], device="cuda"))
            slide = step.clone()
            slide[..., : max(0, past - WINDOW + 1)] = NEG
            out = self.text(inputs_embeds=self.embed[token].cuda()[None, None], cos=cos, sin=sin,
                            cache_k=self.cache_k, cache_v=self.cache_v, mask=step,
                            mask_sliding=slide)
            self.cache_k[:, :, past] = out["new_k"][:, :, 0]
            self.cache_v[:, :, past] = out["new_v"][:, :, 0]
            step[..., past] = 0
            past += 1
            logits = out["logits"][0].float()
        t = self._mark("decode_ms", t)
        stop = next((i for i, x in enumerate(new_ids) if x in (eos, pad)), len(new_ids))
        toks = [x or "" for x in self.proc.tokenizer.convert_ids_to_tokens(new_ids[:stop])]
        boxes = parse_tokens(toks, lps[:stop], image.width, image.height)
        self._mark("postprocess_ms", t)
        self.calls.append({"tokens": len(new_ids), "hit_limit": new_ids[-1] != eos,
                           "seconds": time.perf_counter() - t_start, "boxes": len(boxes)})
        return [b for b in boxes if b["confidence"] >= conf]


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--base", required=True)
    p.add_argument("--adapter", required=True)
    p.add_argument("--engines", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--mode", choices=["val", "latency"], required=True)
    p.add_argument("--data", type=Path, default=Path("/workspace/data/merged5"))
    p.add_argument("--limit", type=int, default=0)
    p.add_argument("--passes", type=int, default=3)
    p.add_argument("--warmup", type=int, default=10)
    p.add_argument("--name", default="PaliGemma 2, TensorRT")
    a = p.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    pipe = Pipeline(a.base, a.adapter, a.engines)
    if a.mode == "val":
        recs = [json.loads(s) for s in (a.data / "jsonl" / "valid.jsonl").read_text().splitlines()]
        dump = {}
        for r in recs[: a.limit or None]:
            dump[r["file_name"]] = pipe(Image.open(r["image"]).convert("RGB"), 0.0)
            print(len(dump), pipe.calls[-1], flush=True)  # noqa: T201
            (a.out / "valid.json").write_text(json.dumps(dump))
        (a.out / "valid_calls.json").write_text(json.dumps(pipe.calls))
        return
    res = time_predictor(pipe, a.data / "test", model_name=a.name, dtype="fp16",
                         passes=a.passes, warmup=a.warmup,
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
