"""Shared pieces for SmolVLM2 detection fine-tuning: prompt, target, collator, generation, parsing.

The collator is a port of classifier-training's ``VLMCollator`` (Q1 2026 jersey-OCR
recipe): chat template, processor on image+text, prompt tokens masked to -100. The task
changes from OCR to detection: the answer is a JSON list of
``{"label": <class>, "bbox": [x1, y1, x2, y2]}`` in 0-1000 normalised ints.

Confidence of a generated box = exp(mean token log-prob) over the tokens that overlap
the box's ``{...}`` span in the generated text.
"""

from __future__ import annotations

import json
import math
import re
from pathlib import Path
from typing import Any

import torch
from PIL import Image

MODEL_ID = "HuggingFaceTB/SmolVLM2-2.2B-Instruct"
CLASSES = ["player", "ball", "referee", "rim", "number"]
NAME_TO_ID = {c: i for i, c in enumerate(CLASSES)}
# Tolerant aliases, only relevant for zero-shot output.
NAME_TO_ID.update({"person": 0, "basketball": 1, "hoop": 3, "basket": 3, "jersey number": 4})

PROMPT = (
    "Detect all instances of: player, ball, referee, rim, number. "
    'Return a JSON array where each element is {"label": <class>, "bbox": [x1, y1, x2, y2]} '
    "with integer coordinates normalised to 0-1000. Return ONLY the JSON array."
)
IGNORE_INDEX = -100

_BOX_RE = re.compile(
    r'\{\s*"label"\s*:\s*"([^"]+)"\s*,\s*"bbox"\s*:\s*\[\s*(-?\d+(?:\.\d+)?)\s*,\s*(-?\d+(?:\.\d+)?)'
    r"\s*,\s*(-?\d+(?:\.\d+)?)\s*,\s*(-?\d+(?:\.\d+)?)\s*\]\s*\}"
)


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def make_target(rec: dict[str, Any]) -> str:
    """Canonical answer string: boxes sorted by class id, then x1, then y1."""
    boxes = sorted(rec["boxes"], key=lambda b: (b["class_id"], b["bbox_1000"][0], b["bbox_1000"][1]))
    return json.dumps([{"label": b["label"], "bbox": [int(v) for v in b["bbox_1000"]]} for b in boxes])


def _user_msg(prompt: str) -> dict[str, Any]:
    return {"role": "user", "content": [{"type": "image"}, {"type": "text", "text": prompt}]}


class DetCollator:
    """Port of classifier-training VLMCollator: labels = input_ids with prompt + pad masked."""

    def __init__(self, processor: Any) -> None:
        self.processor = processor

    def __call__(self, batch: list[tuple[Image.Image, str, str]]) -> dict[str, Any]:
        images, full_texts, prompt_texts = [], [], []
        for image, prompt, answer in batch:
            images.append([image])
            full_texts.append(self.processor.apply_chat_template(
                [_user_msg(prompt), {"role": "assistant", "content": [{"type": "text", "text": answer}]}],
                tokenize=False))
            prompt_texts.append(self.processor.apply_chat_template(
                [_user_msg(prompt)], add_generation_prompt=True, tokenize=False))
        tok = self.processor.tokenizer
        tok.padding_side = "right"
        inputs = self.processor(text=full_texts, images=images, return_tensors="pt", padding=True)
        prompt_inputs = self.processor(text=prompt_texts, images=images, return_tensors="pt", padding=True)
        labels = inputs["input_ids"].clone()
        for i in range(len(batch)):
            plen = int(prompt_inputs["attention_mask"][i].sum().item())
            labels[i, :plen] = IGNORE_INDEX
            labels[i, inputs["attention_mask"][i] == 0] = IGNORE_INDEX
        inputs["labels"] = labels
        return dict(inputs)


def parse_boxes(text: str) -> list[tuple[int, list[float], int, int]]:
    """Return (class_id, [x1,y1,x2,y2] in 0-1000, char_start, char_end) per well-formed box."""
    out = []
    for m in _BOX_RE.finditer(text):
        cid = NAME_TO_ID.get(m.group(1).strip().lower())
        if cid is None:
            continue
        x1, y1, x2, y2 = (float(m.group(k)) for k in range(2, 6))
        x1, x2 = sorted((x1, x2))
        y1, y2 = sorted((y1, y2))
        if x2 - x1 < 1 or y2 - y1 < 1:
            continue
        out.append((cid, [x1, y1, x2, y2], m.start(), m.end()))
    return out


def _vision_dtype(model: Any) -> torch.dtype:
    for n, p in model.named_parameters():
        if "vision_model" in n and "patch_embedding" in n:
            return p.dtype
    return next(model.parameters()).dtype


@torch.no_grad()
def generate_dets(model: Any, processor: Any, images: list[Image.Image], *, max_new_tokens: int = 1024,
                  conf: float = 0.0, return_text: bool = False,
                  autocast_bf16: bool = True) -> list[Any]:
    """Greedy batched generation -> per-image list of dump-format dets in original pixels."""
    tok = processor.tokenizer
    tok.padding_side = "left"
    prompt = processor.apply_chat_template([_user_msg(PROMPT)], add_generation_prompt=True, tokenize=False)
    inputs = processor(text=[prompt] * len(images), images=[[im] for im in images],
                       return_tensors="pt", padding=True)
    dev = next(p for p in model.parameters() if p.device.type != "meta").device
    inputs = {k: v.to(dev) for k, v in inputs.items()}
    vis_dtype = _vision_dtype(model)
    if "pixel_values" in inputs:
        inputs["pixel_values"] = inputs["pixel_values"].to(vis_dtype)
    use_ac = dev.type == "cuda" and autocast_bf16
    with torch.autocast("cuda", dtype=torch.bfloat16, enabled=use_ac):
        out = model.generate(**inputs, max_new_tokens=max_new_tokens, do_sample=False, use_cache=True,
                             output_scores=True, return_dict_in_generate=True)
    plen = inputs["input_ids"].shape[1]
    seqs = out.sequences[:, plen:]
    # per-step log-prob of the chosen token
    lps = torch.stack([torch.log_softmax(s.float(), dim=-1).gather(1, seqs[:, t:t + 1]).squeeze(1)
                       for t, s in enumerate(out.scores)], dim=1).cpu()
    seqs = seqs.cpu()
    eos_ids = {i for i in [tok.eos_token_id, tok.pad_token_id,
                           tok.convert_tokens_to_ids("<end_of_utterance>")] if i is not None}
    results = []
    for b, im in enumerate(images):
        ids = seqs[b].tolist()
        n = len(ids)
        for k, t in enumerate(ids):
            if t in eos_ids:
                n = k
                break
        ids = ids[:n]
        ends, prev = [], 0
        for k in range(n):  # char end offset of each token (prefix decode: robust to byte BPE)
            prev = len(tok.decode(ids[:k + 1], skip_special_tokens=True))
            ends.append(prev)
        text = tok.decode(ids, skip_special_tokens=True)
        starts = [0, *ends[:-1]]
        w, h = im.size
        dets = []
        for cid, (x1, y1, x2, y2), cs, ce in parse_boxes(text):
            toks = [k for k in range(n) if ends[k] > starts[k] and starts[k] < ce and ends[k] > cs]
            c = math.exp(float(lps[b, toks].mean())) if toks else 0.0
            if c < conf:
                continue
            dets.append({"bbox_xyxy": [max(0.0, x1 / 1000 * w), max(0.0, y1 / 1000 * h),
                                       min(float(w), x2 / 1000 * w), min(float(h), y2 / 1000 * h)],
                         "class_id": cid, "confidence": c})
        dets = sorted(dets, key=lambda d: -d["confidence"])[:300]
        results.append((dets, text) if return_text else dets)
    return results


def predict_split(model: Any, processor: Any, recs: list[dict[str, Any]], *, batch_size: int = 8,
                  max_new_tokens: int = 1024, autocast_bf16: bool = True) -> tuple[dict[str, list], dict[str, str]]:
    dump, texts = {}, {}
    model.eval()
    for i in range(0, len(recs), batch_size):
        chunk = recs[i:i + batch_size]
        ims = [Image.open(r["image"]).convert("RGB") for r in chunk]
        for r, (dets, text) in zip(chunk, generate_dets(model, processor, ims, max_new_tokens=max_new_tokens,
                                                        return_text=True, autocast_bf16=autocast_bf16),
                                    strict=True):
            dump[r["file_name"]] = dets
            texts[r["file_name"]] = text
    return dump, texts


def coco_map(dump: dict[str, list], gt_json: Path) -> dict[str, float]:
    """Monitoring-only mAP (pycocotools). Reporting uses object-detection-eval's scorer."""
    import contextlib
    import io

    from pycocotools.coco import COCO
    from pycocotools.cocoeval import COCOeval

    with contextlib.redirect_stdout(io.StringIO()):
        gt = COCO(str(gt_json))
    fn2id = {im["file_name"]: im["id"] for im in gt.dataset["images"]}
    dets = []
    for fn, ds in dump.items():
        for d in ds:
            x1, y1, x2, y2 = d["bbox_xyxy"]
            dets.append({"image_id": fn2id[fn], "category_id": d["class_id"],
                         "bbox": [x1, y1, x2 - x1, y2 - y1], "score": d["confidence"]})
    if not dets:
        return {"map5095": 0.0, "map50": 0.0, "n_dets": 0}
    with contextlib.redirect_stdout(io.StringIO()):
        dt = gt.loadRes(dets)
        ev = COCOeval(gt, dt, "bbox")
        ev.params.maxDets = [1, 10, 300]
        ev.evaluate()
        ev.accumulate()
    # Read mAP straight from the precision array at maxDets=300 (index 2, area "all").
    # summarize() in pycocotools 2.0.x scores stats[0] at maxDets=100, which is not in
    # [1, 10, 300], so it returned -1.0 and no checkpoint was ever kept as "best".
    prec = ev.eval["precision"][:, :, :, 0, 2]  # [iou, recall, class]
    valid = prec[prec > -1]
    p50 = prec[0][prec[0] > -1]
    return {"map5095": float(valid.mean()) if valid.size else 0.0,
            "map50": float(p50.mean()) if p50.size else 0.0, "n_dets": len(dets)}


def _patch_merger(model: Any) -> None:
    """Under bf16 autocast with fp32 embeddings, SmolVLM's inputs_merger index-put fails on a
    dtype mismatch (fp32 text embeds vs bf16 connector output). Cast image features to match."""
    inner = model.model if hasattr(model.model, "inputs_merger") else model.model.model
    orig = inner.inputs_merger

    def merger(input_ids, inputs_embeds, image_hidden_states):
        return orig(input_ids, inputs_embeds, image_hidden_states.to(inputs_embeds.dtype))

    inner.inputs_merger = merger


def load_model(arm: str, *, ckpt: str | None = None, train: bool = False) -> tuple[Any, Any]:
    """arm: 'zeroshot' (bf16 base), 'peft' (Q1 QLoRA), 'full' (fp32 master weights, bf16 autocast).

    ckpt: adapter dir (peft) or trainable-state safetensors dir (full) to load.
    """
    from transformers import AutoModelForImageTextToText, AutoProcessor, BitsAndBytesConfig

    processor = AutoProcessor.from_pretrained(MODEL_ID)
    attn = "sdpa"
    if arm == "zeroshot":
        model = AutoModelForImageTextToText.from_pretrained(MODEL_ID, dtype=torch.bfloat16,
                                                            _attn_implementation=attn).to("cuda")
        return model, processor
    if arm == "peft":
        from peft import LoraConfig, PeftModel, get_peft_model

        bnb = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4",
                                 bnb_4bit_compute_dtype=torch.bfloat16, bnb_4bit_use_double_quant=True,
                                 llm_int8_skip_modules=["model.connector.modality_projection.proj", "lm_head"])
        model = AutoModelForImageTextToText.from_pretrained(MODEL_ID, quantization_config=bnb,
                                                            dtype=torch.bfloat16,
                                                            _attn_implementation=attn, device_map={"": 0})
        if ckpt:
            model = PeftModel.from_pretrained(model, ckpt, is_trainable=train)
            return model, processor
        # Q1 called prepare_model_for_kbit_training, which upcasts every non-4-bit param to fp32.
        # Under transformers 5.2 that makes the fp32 text embeddings clash with the bf16 image
        # features in SmolVLM's inputs_merger, so do its other two steps by hand and keep bf16.
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        model.enable_input_require_grads()
        model.config.use_cache = False
        cfg = LoraConfig(r=16, lora_alpha=32, lora_dropout=0.05, task_type="CAUSAL_LM",
                         target_modules=r".*text_model.*\.(q_proj|k_proj|v_proj|o_proj)",
                         modules_to_save=["connector"])
        model = get_peft_model(model, cfg)
        return model, processor
    if arm == "full":
        model = AutoModelForImageTextToText.from_pretrained(MODEL_ID, dtype=torch.float32,
                                                            _attn_implementation=attn).to("cuda")
        for n, p in model.named_parameters():
            p.requires_grad = "vision_model" not in n
        _patch_merger(model)
        if ckpt:
            from safetensors.torch import load_file

            sd = load_file(str(Path(ckpt) / "trainable.safetensors"))
            missing = model.load_state_dict({k: v.float() for k, v in sd.items()}, strict=False)
            assert not missing.unexpected_keys, missing.unexpected_keys
        if train:
            model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
            model.config.use_cache = False
        return model, processor
    raise ValueError(arm)


def param_counts(model: Any) -> dict[str, int]:
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total = 0
    for p in model.parameters():
        n = p.numel()
        # bnb 4-bit packs two params per uint8 element
        if p.dtype == torch.uint8:
            n *= 2
        total += n
    return {"trainable": trainable, "total": total}
