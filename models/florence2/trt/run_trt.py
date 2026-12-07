"""Florence-2 on TensorRT: val dump, token parity vs PyTorch, end-to-end latency.

    python run_trt.py --ckpt /workspace/ckpt/florence2 --engines /workspace/trt/florence2 \
        --out /workspace/trt/florence2/out [--limit 3] [--skip-latency]

PIL in -> merged5 boxes out, same processor, greedy rules (forced BOS/EOS,
no_repeat_ngram_size=3), parser and confidence as ff2.predict_batch. The one
difference: token log-probs are collected inside the generation loop instead of
by a second teacher-forced pass (the same quantity).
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

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(HERE.parents[2]))
import ff2  # noqa: E402
from common.latency import time_predictor  # noqa: E402
from common.trt_gen import Engine, NoRepeatNgram  # noqa: E402

START, BOS, EOS, MAX_NEW, MAX_LEN = 2, 0, 2, 400, 401


class Pipeline:
    def __init__(self, engines: Path, processor) -> None:
        self.processor = processor
        self.enc = Engine(engines / "encoder.plan")
        self.dec = Engine(engines / "decoder.plan")
        self.decoder = ff2.Decoder(processor)
        shape = tuple(self.dec.engine.get_tensor_shape("cache_k"))
        kw = {"dtype": self.dec.dtype("cache_k"), "device": "cuda"}
        self.cache_k = torch.zeros(shape, **kw)
        self.cache_v = torch.zeros(shape, **kw)
        self.mask = torch.empty((1, MAX_LEN), dtype=self.dec.dtype("mask"), device="cuda")
        self.token = torch.empty((1, 1), dtype=torch.int64, device="cuda")
        self.position = torch.empty((1,), dtype=torch.int64, device="cuda")
        self.stats: dict[str, list[float]] = {}
        self.profile = False
        self.last_ids: list[int] = []

    def _mark(self, name: str, t0: float) -> float:
        if not self.profile:
            return t0
        torch.cuda.synchronize()
        t1 = time.perf_counter()
        self.stats.setdefault(name, []).append((t1 - t0) * 1000)
        return t1

    @torch.no_grad()
    def __call__(self, image: Image.Image, conf: float) -> list[dict]:
        t = time.perf_counter()
        enc = self.processor(text=[ff2.TASK], images=[image], return_tensors="pt")
        pv = enc["pixel_values"].to("cuda", self.enc.dtype("pixel_values"))
        ids = enc["input_ids"].to("cuda")
        t = self._mark("preprocess_ms", t)
        cross = self.enc(pixel_values=pv, input_ids=ids)
        t = self._mark("encoder_ms", t)
        self.cache_k.zero_()
        self.cache_v.zero_()
        self.mask.fill_(-1e4)
        ngram = NoRepeatNgram(3, [START])
        tok, logps = START, []
        out_ids: list[int] = []
        for pos in range(MAX_NEW):
            self.token.fill_(tok)
            self.position.fill_(pos)
            out = self.dec(token=self.token, position=self.position, cache_k=self.cache_k,
                           cache_v=self.cache_v, mask=self.mask, cross_k=cross["cross_k"],
                           cross_v=cross["cross_v"])
            logits = out["logits"][0].float()
            if pos == 0:
                tok = BOS
            elif pos == MAX_NEW - 1:
                tok = EOS
            else:
                banned = ngram.banned()
                if banned:
                    scores = logits.clone()
                    scores[banned] = float("-inf")
                    tok = int(scores.argmax())
                else:
                    tok = int(logits.argmax())
            logps.append(logits[tok] - torch.logsumexp(logits, dim=0))
            self.cache_k[:, :, pos] = out["new_k"][:, :, 0]
            self.cache_v[:, :, pos] = out["new_v"][:, :, 0]
            self.mask[0, pos] = 0
            ngram.add(tok)
            out_ids.append(tok)
            if tok == EOS:
                break
        t = self._mark("decode_ms", t)
        if self.profile:
            self.stats.setdefault("output_tokens", []).append(len(out_ids))
        self.last_ids = out_ids
        dets = self.decoder.boxes(out_ids, torch.stack(logps).tolist(), image.width, image.height)
        torch.cuda.synchronize()
        self._mark("postprocess_ms", t)
        return [d for d in dets if d["confidence"] >= conf]


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--ckpt", type=Path, required=True)
    p.add_argument("--engines", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--data", type=Path, default=Path("/workspace/data/merged5"))
    p.add_argument("--limit", type=int, default=0)
    p.add_argument("--parity", type=int, default=8)
    p.add_argument("--skip-latency", action="store_true")
    a = p.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    model, processor = ff2.load_ckpt(a.ckpt, dtype=torch.float16)
    recs = ff2.read_jsonl(a.data / "jsonl" / "valid.jsonl")
    if a.limit:
        recs = recs[: a.limit]
    pipe = Pipeline(a.engines, processor)

    # Token parity against HF generate (fp16, greedy) on the first val images.
    model.cuda().eval()
    parity = []
    for r in recs[: a.parity]:
        im = Image.open(r["image"]).convert("RGB")
        enc = processor(text=[ff2.TASK], images=[im], return_tensors="pt").to("cuda")
        with torch.no_grad():
            seq = model.generate(input_ids=enc["input_ids"],
                                 pixel_values=enc["pixel_values"].half(),
                                 max_new_tokens=MAX_NEW, num_beams=1, do_sample=False,
                                 early_stopping=False)[0].tolist()[1:]
        pipe(im, 0.0)
        same = next((i for i, (x, y) in enumerate(zip(seq, pipe.last_ids, strict=False))
                     if x != y), min(len(seq), len(pipe.last_ids)))
        parity.append({"file": r["file_name"], "torch_tokens": len(seq),
                       "trt_tokens": len(pipe.last_ids), "common_prefix": same,
                       "identical": seq == pipe.last_ids})
        print(parity[-1], flush=True)  # noqa: T201
    if parity:
        (a.out / "parity.json").write_text(json.dumps(parity, indent=2))
    del model
    torch.cuda.empty_cache()

    dump = {r["file_name"]: sorted(pipe(Image.open(r["image"]).convert("RGB"), 0.0),
                                   key=lambda d: -d["confidence"])[:300] for r in recs}
    (a.out / "valid.json").write_text(json.dumps(dump))
    mon = ff2.coco_map(dump, a.data / "valid" / "_annotations.coco.json") \
        if (a.data / "valid" / "_annotations.coco.json").exists() else None
    print("val dumped; monitor", mon, flush=True)  # noqa: T201
    if a.skip_latency:
        return
    res = time_predictor(pipe, a.data / "test", model_name="Florence-2-large full, TensorRT",
                         dtype="fp16", notes="TensorRT encoder + decoder-step engines, greedy "
                         "loop in Python, static 401-token self-attention cache")
    res["protocol"]["runtime"] = "TensorRT 10.3 fp16 (Python greedy loop)"
    pipe.profile = True
    for path in sorted((a.data / "test").glob("*.jpg")):
        pipe(Image.open(path).convert("RGB"), 0.25)
    res["stage_median_ms"] = {k: statistics.median(v) for k, v in pipe.stats.items()
                              if k != "output_tokens"}
    res["output_tokens_mean"] = statistics.fmean(pipe.stats["output_tokens"])
    (a.out / "latency_trt_t4.json").write_text(json.dumps(res, indent=2))
    print(json.dumps({k: res[k] for k in ("reported_median_ms", "stable_within_10pct", "runs",
                                          "stage_median_ms", "output_tokens_mean")}), flush=True)  # noqa: T201


if __name__ == "__main__":
    main()
