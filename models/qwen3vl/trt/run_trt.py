"""Qwen3-VL-4B on TensorRT: val dump and end-to-end latency.

    python run_trt.py --ckpt /workspace/ckpt/qwen3vl --engines /workspace/trt/qwen3vl \
        --out /workspace/trt/qwen3vl/out --mode val|latency [--limit N]

Same processor, prompt, greedy decoding (max 2048 new tokens, capped by the static
cache), parser and confidence as models/qwen3vl/latency.py. Vocabulary
embeddings stay in host memory; only the rows needed are copied to the GPU.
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
from transformers import AutoConfig, AutoProcessor

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(HERE.parents[2]))
from common.latency import time_predictor  # noqa: E402
from common.trt_gen import Engine  # noqa: E402
from qfmt import PROMPT, parse_with_confidence  # noqa: E402

MAX_PIXELS = 2_100_000
MAX_NEW = 2048
NEG = -65000.0


class Pipeline:
    def __init__(self, ckpt: str, engines: Path) -> None:
        self.processor = AutoProcessor.from_pretrained(ckpt)
        self.processor.image_processor.size = {**dict(self.processor.image_processor.size),
                                               "longest_edge": MAX_PIXELS}
        self.tok = self.processor.tokenizer
        self.cfg = AutoConfig.from_pretrained(ckpt)
        t = self.cfg.text_config
        self.embed = torch.load(engines / "embed_tokens.pt").half()
        self.vision = Engine(engines / "vision.plan")
        self.text = Engine(engines / "text.plan")
        self.cache_len = self.text.engine.get_tensor_shape("cache_k")[2]
        shape = (t.num_hidden_layers, t.num_key_value_heads, self.cache_len, t.head_dim)
        self.cache_k = torch.zeros(shape, dtype=torch.float16, device="cuda")
        self.cache_v = torch.zeros(shape, dtype=torch.float16, device="cuda")
        rope = t.rope_parameters
        theta, d = rope["rope_theta"], t.head_dim
        self.inv_freq = 1.0 / (theta ** (torch.arange(0, d, 2, dtype=torch.float32,
                                                      device="cuda") / d))
        self.section = rope["mrope_section"]
        self.eos = {151645, 151643}
        self.step_mask = torch.empty((1, 1, 1, self.cache_len + 1), dtype=torch.float16,
                                     device="cuda")
        self.zero_deep = torch.zeros((3, 1, t.hidden_size), dtype=torch.float16, device="cuda")
        self.stats: dict[str, list[float]] = {}
        self.calls: list[dict] = []

    def rope(self, pos: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """pos [3, Q] (t, h, w) -> interleaved-MRoPE cos/sin [1, Q, head_dim]."""
        freqs = pos[..., None].float() * self.inv_freq  # [3, Q, d/2]
        mixed = freqs[0].clone()
        for axis, offset in ((1, 1), (2, 2)):
            idx = slice(offset, self.section[axis] * 3, 3)
            mixed[:, idx] = freqs[axis][:, idx]
        full = torch.cat((mixed, mixed), dim=-1)[None]
        return full.cos().half(), full.sin().half()

    def positions(self, ids: torch.Tensor, grid: list[int]) -> tuple[torch.Tensor, int]:
        """3-D positions of a one-image prompt, and the next text position."""
        merge = self.cfg.vision_config.spatial_merge_size
        h, w = grid[1] // merge, grid[2] // merge
        where = (ids == self.cfg.image_token_id).nonzero()[:, 0]
        start, n = int(where[0]), where.numel()
        assert n == h * w and int(where[-1]) == start + n - 1, "expected one contiguous image"
        pos = torch.zeros((3, ids.numel()), dtype=torch.long)
        pos[:, :start] = torch.arange(start)
        pos[0, start : start + n] = start
        pos[1, start : start + n] = start + torch.arange(h).repeat_interleave(w)
        pos[2, start : start + n] = start + torch.arange(w).repeat(h)
        after = start + max(h, w)
        tail = ids.numel() - start - n
        pos[:, start + n :] = after + torch.arange(tail)
        return pos, after + tail

    def _mark(self, name: str, t0: float) -> float:
        torch.cuda.synchronize()
        t1 = time.perf_counter()
        self.stats.setdefault(name, []).append((t1 - t0) * 1000)
        return t1

    @torch.no_grad()
    def __call__(self, image: Image.Image, conf: float) -> list[dict]:
        t_start = t = time.perf_counter()
        msgs = [{"role": "user", "content": [{"type": "image", "image": image},
                                             {"type": "text", "text": PROMPT}]}]
        inputs = self.processor.apply_chat_template(
            msgs, tokenize=True, add_generation_prompt=True, return_dict=True,
            return_tensors="pt")
        pv = inputs["pixel_values"].to("cuda", torch.float16)
        ids = inputs["input_ids"][0]
        grid = inputs["image_grid_thw"][0].tolist()
        t = self._mark("preprocess_ms", t)
        vis = self.vision(pixel_values=pv)
        t = self._mark("vision_ms", t)

        q = ids.numel()
        image_pos = (ids == self.cfg.image_token_id).nonzero()[:, 0].cuda()
        embeds = self.embed[ids].cuda()[None]
        embeds[0, image_pos] = vis["image_embeds"]
        deep = torch.zeros((3, q, embeds.shape[-1]), dtype=torch.float16, device="cuda")
        deep[:, image_pos] = vis["deepstack"]
        pos, next_pos = self.positions(ids, grid)
        cos, sin = self.rope(pos.cuda())
        L = self.cache_len
        mask = torch.full((1, 1, q, L + q), NEG, dtype=torch.float16, device="cuda")
        mask[0, 0, :, L:] = torch.triu(mask[0, 0, :, L:], diagonal=1)
        self.cache_k.zero_()
        self.cache_v.zero_()
        out = self.text(inputs_embeds=embeds, deepstack=deep, cos=cos, sin=sin,
                        cache_k=self.cache_k, cache_v=self.cache_v, mask=mask)
        self.cache_k[:, :, :q] = out["new_k"]
        self.cache_v[:, :, :q] = out["new_v"]
        self.step_mask.fill_(NEG)
        self.step_mask[..., :q] = 0
        self.step_mask[..., L] = 0
        logits = out["logits"][0].float()
        t = self._mark("prefill_ms", t)

        new_ids: list[int] = []
        lps: list[float] = []
        past = q
        limit = min(MAX_NEW, L - q)
        step_pos = torch.empty((3, 1), dtype=torch.long, device="cuda")
        while True:
            token = int(logits.argmax())
            lps.append(float(logits[token] - torch.logsumexp(logits, dim=0)))
            new_ids.append(token)
            if token in self.eos or len(new_ids) >= limit:
                break
            step_pos.fill_(next_pos + len(new_ids) - 1)
            cos, sin = self.rope(step_pos)
            out = self.text(inputs_embeds=self.embed[token].cuda()[None, None],
                            deepstack=self.zero_deep, cos=cos, sin=sin, cache_k=self.cache_k,
                            cache_v=self.cache_v, mask=self.step_mask)
            self.cache_k[:, :, past] = out["new_k"][:, :, 0]
            self.cache_v[:, :, past] = out["new_v"][:, :, 0]
            self.step_mask[..., past] = 0
            past += 1
            logits = out["logits"][0].float()
        t = self._mark("decode_ms", t)

        ends, prev = [], 0
        for i in range(len(new_ids)):
            n = max(len(self.tok.decode(new_ids[: i + 1], skip_special_tokens=True)), prev)
            ends.append(n)
            prev = n
        text = self.tok.decode(new_ids, skip_special_tokens=True)
        boxes = parse_with_confidence(text, ends, lps, image.width, image.height)
        self._mark("postprocess_ms", t)
        self.calls.append({"tokens": len(new_ids), "hit_limit": new_ids[-1] not in self.eos,
                           "seconds": time.perf_counter() - t_start, "boxes": len(boxes)})
        return [b for b in boxes if b["confidence"] >= conf]


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--ckpt", required=True)
    p.add_argument("--engines", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--mode", choices=["val", "latency"], required=True)
    p.add_argument("--data", type=Path, default=Path("/workspace/data/merged5"))
    p.add_argument("--limit", type=int, default=0)
    p.add_argument("--passes", type=int, default=1)
    p.add_argument("--warmup", type=int, default=3)
    a = p.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    pipe = Pipeline(a.ckpt, a.engines)
    if a.mode == "val":
        recs = [json.loads(s) for s in (a.data / "jsonl" / "valid.jsonl").read_text().splitlines()]
        dump = {}
        for r in recs[: a.limit or None]:
            dump[r["file_name"]] = pipe(Image.open(r["image"]).convert("RGB"), 0.0)
            print(len(dump), pipe.calls[-1], flush=True)  # noqa: T201
            (a.out / "valid.json").write_text(json.dumps(dump))
        (a.out / "valid_calls.json").write_text(json.dumps(pipe.calls))
        return
    res = time_predictor(pipe, a.data / "test", model_name="Qwen3-VL-4B full, TensorRT",
                         dtype="fp16", passes=a.passes, warmup=a.warmup,
                         notes="TensorRT vision engine + one text engine (dynamic query length, "
                               f"static {pipe.cache_len}-position KV cache), greedy loop in Python")
    res["protocol"]["runtime"] = "TensorRT 10.3 fp16 (Python greedy loop)"
    timed = pipe.calls
    res["output_tokens_per_call"] = {
        "mean": statistics.fmean(c["tokens"] for c in timed),
        "min": min(c["tokens"] for c in timed), "max": max(c["tokens"] for c in timed),
        "n_calls": len(timed), "hit_limit": sum(c["hit_limit"] for c in timed)}
    res["stage_median_ms"] = {k: statistics.median(v) for k, v in pipe.stats.items()}
    res["calls"] = timed
    (a.out / "latency_trt_t4.json").write_text(json.dumps(res, indent=2))
    print(json.dumps({k: res[k] for k in ("reported_median_ms", "stable_within_10pct", "runs",
                                          "stage_median_ms", "output_tokens_per_call")}), flush=True)  # noqa: T201


if __name__ == "__main__":
    main()
