"""Florence-2-large fine-tuning helpers for the merged5 basketball set.

Shared by ``train.py``, ``predict.py`` and ``latency.py``. Runs on the vast.ai box
(transformers==4.49.0, the original ``microsoft/Florence-2-large`` remote code, the
same checkpoint the zero-shot row in object-detection-eval used).

Target format is Florence-2's own ``<OD>`` output:
``player<loc_x1><loc_y1><loc_x2><loc_y2>ball<loc_..>...`` with 1000-bin floor
quantised coordinates (Florence's ``BoxQuantizer``), boxes in raster order.

Confidence: every generated sequence is re-scored with one teacher-forced forward
pass, and each box gets ``exp(mean log p)`` over its label tokens and its 4 loc
tokens. This is independent of the decoding strategy (greedy or beam).
"""

from __future__ import annotations

import json
import random
import re
from pathlib import Path
from typing import Any
from unittest.mock import patch

import torch
from loguru import logger
from PIL import Image, ImageEnhance

CLASSES = ["player", "ball", "referee", "rim", "number"]
NAME_TO_ID = {n: i for i, n in enumerate(CLASSES)}
MODEL_ID = "microsoft/Florence-2-large"
REVISION = "21a599d414c4d928c9032694c424fb94458e3594"
TASK = "<OD>"
LOC_RE = re.compile(r"^<loc_(\d+)>$")


# ----------------------------------------------------------------------------- model
from transformers.dynamic_module_utils import get_imports as _ORIG_GET_IMPORTS  # noqa: E402


def _fixed_get_imports(filename: str | Path) -> list[str]:
    """Drop the flash_attn import Florence-2's remote code declares but never needs."""
    imports = _ORIG_GET_IMPORTS(filename)
    return [i for i in imports if i != "flash_attn"]


def load_base(model_id: str = MODEL_ID, revision: str | None = REVISION,
              dtype: torch.dtype = torch.float32) -> tuple[Any, Any]:
    """Load the Florence-2 model + processor (remote code, flash_attn import patched)."""
    from transformers import AutoModelForCausalLM, AutoProcessor

    with patch("transformers.dynamic_module_utils.get_imports", _fixed_get_imports):
        model = AutoModelForCausalLM.from_pretrained(
            model_id, trust_remote_code=True, torch_dtype=dtype, revision=revision,
            attn_implementation="eager",
        )
    processor = AutoProcessor.from_pretrained(model_id, trust_remote_code=True, revision=revision)
    return model, processor


LORA_TARGET = r".*language_model.*\.(self_attn|encoder_attn)\.(q_proj|k_proj|v_proj|out_proj)$"
CONNECTOR_KEYS = ("image_projection", "image_proj_norm", "image_pos_embed", "visual_temporal_embed")


def connector_state(model: Any) -> dict[str, torch.Tensor]:
    """The vision-to-language connector params (trainable in the peft arm)."""
    return {k: v.detach().cpu() for k, v in model.named_parameters()
            if any(c in k for c in CONNECTOR_KEYS)}


def load_peft(ckpt: Path, dtype: torch.dtype = torch.float32, merge: bool = True) -> tuple[Any, Any]:
    """Base model + LoRA adapter + connector weights from a peft-arm checkpoint dir."""
    from peft import PeftModel

    model, processor = load_base(dtype=torch.float32)
    model = PeftModel.from_pretrained(model, str(ckpt))
    conn = torch.load(ckpt / "connector.pt", map_location="cpu")
    named = dict(model.named_parameters())
    for k, v in conn.items():
        named[k].data.copy_(v)
    if merge:
        model = model.merge_and_unload()
    return model.to(dtype), processor


def load_full(ckpt: Path, dtype: torch.dtype = torch.float32) -> tuple[Any, Any]:
    """Full-arm checkpoint: base architecture with the fine-tuned state dict."""
    from safetensors.torch import load_file

    model, processor = load_base(dtype=torch.float32)
    sd = load_file(str(ckpt / "model.safetensors"))
    missing, unexpected = model.load_state_dict(sd, strict=False)
    if unexpected or [m for m in missing if "lm_head" not in m]:
        raise RuntimeError(f"bad full ckpt: missing={missing[:5]} unexpected={unexpected[:5]}")
    model.tie_weights()
    return model.to(dtype), processor


def set_size(processor: Any, size: int) -> None:
    """Square input resolution (Florence-2 only supports square feature maps; native 768)."""
    processor.image_processor.size = {"height": size, "width": size}
    processor.image_processor.crop_size = {"height": size, "width": size}


def load_ckpt(ckpt: Path, dtype: torch.dtype = torch.float32) -> tuple[Any, Any]:
    """Load either arm's checkpoint directory (input size from its ff2.json, default 768)."""
    ckpt = Path(ckpt)
    if (ckpt / "adapter_config.json").exists():
        model, processor = load_peft(ckpt, dtype)
    else:
        model, processor = load_full(ckpt, dtype)
    meta = ckpt / "ff2.json"
    size = json.loads(meta.read_text())["size"] if meta.exists() else 768
    set_size(processor, size)
    return model, processor


# ----------------------------------------------------------------------------- data
def read_jsonl(path: Path) -> list[dict[str, Any]]:
    """One record per image (from common/prepare_data.py)."""
    return [json.loads(line) for line in Path(path).read_text().splitlines() if line.strip()]


def quantize(v: float, size: float) -> int:
    """Florence-2 BoxQuantizer 'floor' mode, 1000 bins."""
    return max(0, min(999, int(v / size * 1000)))


def target_text(boxes: list[dict[str, Any]], w: int, h: int) -> str:
    """Encode boxes as Florence-2 ``<OD>`` output, raster order (top-left first)."""
    items = []
    for b in boxes:
        x1, y1, x2, y2 = b["bbox_xyxy"]
        q = (quantize(x1, w), quantize(y1, h), quantize(x2, w), quantize(y2, h))
        items.append((q[1], q[0], b["label"], q))
    items.sort(key=lambda t: (t[0], t[1]))
    return "".join(f"{lab}" + "".join(f"<loc_{v}>" for v in q) for _, _, lab, q in items)


class ODDataset(torch.utils.data.Dataset):
    """merged5 jsonl -> (PIL image, target text); horizontal flip + light colour jitter."""

    def __init__(self, records: list[dict[str, Any]], augment: bool) -> None:
        self.records = records
        self.augment = augment

    def __len__(self) -> int:
        return len(self.records)

    def __getitem__(self, i: int) -> tuple[Image.Image, str]:
        r = self.records[i]
        img = Image.open(r["image"]).convert("RGB")
        w, h = r["width"], r["height"]
        boxes = r["boxes"]
        if self.augment:
            if random.random() < 0.5:
                img = img.transpose(Image.Transpose.FLIP_LEFT_RIGHT)
                boxes = [{**b, "bbox_xyxy": [w - b["bbox_xyxy"][2], b["bbox_xyxy"][1],
                                              w - b["bbox_xyxy"][0], b["bbox_xyxy"][3]]}
                         for b in boxes]
            img = ImageEnhance.Brightness(img).enhance(random.uniform(0.8, 1.2))
            img = ImageEnhance.Contrast(img).enhance(random.uniform(0.8, 1.2))
        return img, target_text(boxes, w, h)


class Collator:
    """Batch images + task prompt through the processor; targets -> labels (pad=-100)."""

    def __init__(self, processor: Any) -> None:
        self.processor = processor

    def __call__(self, batch: list[tuple[Image.Image, str]]) -> dict[str, torch.Tensor]:
        images, texts = zip(*batch, strict=True)
        enc = self.processor(text=[TASK] * len(images), images=list(images), return_tensors="pt")
        tok = self.processor.tokenizer(list(texts), return_tensors="pt", padding=True,
                                       return_token_type_ids=False, max_length=1024,
                                       truncation=True)
        labels = tok.input_ids.masked_fill(tok.attention_mask == 0, -100)
        return {"input_ids": enc["input_ids"], "pixel_values": enc["pixel_values"],
                "labels": labels}


# ----------------------------------------------------------------------------- predict
class Decoder:
    """Turns generated token ids (+ per-token log-probs) into merged5 boxes."""

    def __init__(self, processor: Any) -> None:
        tok = processor.tokenizer
        self.tok = tok
        self.loc_ids: dict[int, int] = {}
        for t, i in tok.get_vocab().items():
            m = LOC_RE.match(t)
            if m:
                self.loc_ids[i] = int(m.group(1))
        self.special = set(tok.all_special_ids) - set(self.loc_ids)  # loc tokens are "special"

    def boxes(self, ids: list[int], logp: list[float], w: int, h: int) -> list[dict[str, Any]]:
        """Walk the sequence: label tokens, then one or more groups of 4 loc tokens (boxes)."""
        out = []
        label_ids: list[int] = []
        label_lp: list[float] = []
        locs: list[int] = []
        loc_lp: list[float] = []
        after_box = False
        for t, lp in zip(ids, logp, strict=True):
            if t in self.special:
                if t == self.tok.eos_token_id:
                    break
                continue
            if t in self.loc_ids:
                locs.append(self.loc_ids[t])
                loc_lp.append(lp)
                if len(locs) == 4:
                    name = self.tok.decode(label_ids).strip().lower()
                    cid = NAME_TO_ID.get(name)
                    if cid is not None and label_ids:
                        x1, y1, x2, y2 = ((locs[0] + 0.5) * w / 1000, (locs[1] + 0.5) * h / 1000,
                                          (locs[2] + 0.5) * w / 1000, (locs[3] + 0.5) * h / 1000)
                        lps = label_lp + loc_lp
                        conf = float(torch.tensor(lps).mean().exp())
                        if x2 > x1 and y2 > y1:
                            out.append({"bbox_xyxy": [x1, y1, x2, y2], "class_id": cid,
                                        "confidence": conf})
                    # Florence may emit several boxes after one label: keep the label
                    locs, loc_lp, after_box = [], [], True
            else:
                if locs or after_box:  # a new label (drop any incomplete box fragment)
                    label_ids, label_lp, locs, loc_lp, after_box = [], [], [], [], False
                label_ids.append(t)
                label_lp.append(lp)
        return out


@torch.no_grad()
def predict_batch(model: Any, processor: Any, decoder: Decoder, images: list[Image.Image],
                  num_beams: int = 1, max_new_tokens: int = 400,
                  dtype: torch.dtype = torch.bfloat16) -> list[list[dict[str, Any]]]:
    """Generate, re-score with a teacher-forced pass, parse to boxes in original pixels."""
    dev = next(model.parameters()).device
    enc = processor(text=[TASK] * len(images), images=images, return_tensors="pt").to(dev)
    pv = enc["pixel_values"].to(dtype)
    use_ac = dtype != next(model.parameters()).dtype
    with torch.autocast("cuda", dtype=dtype, enabled=use_ac and dev.type == "cuda"):
        seq = model.generate(input_ids=enc["input_ids"], pixel_values=pv,
                             max_new_tokens=max_new_tokens, num_beams=num_beams,
                             do_sample=False, early_stopping=False)
        out = model(input_ids=enc["input_ids"], pixel_values=pv, decoder_input_ids=seq[:, :-1])
    logp = torch.log_softmax(out.logits.float(), dim=-1).gather(-1, seq[:, 1:, None])[..., 0]
    res = []
    for b, im in enumerate(images):
        w, h = im.size
        res.append(decoder.boxes(seq[b, 1:].tolist(), logp[b].tolist(), w, h))
    return res


def predict_split(model: Any, processor: Any, records: list[dict[str, Any]], batch: int = 16,
                  num_beams: int = 1, dtype: torch.dtype = torch.bfloat16,
                  ) -> dict[str, list[dict[str, Any]]]:
    """Predict every image of a split into the PRD dump format."""
    decoder = Decoder(processor)
    model.eval()
    dump: dict[str, list[dict[str, Any]]] = {}
    for s in range(0, len(records), batch):
        chunk = records[s:s + batch]
        ims = [Image.open(r["image"]).convert("RGB") for r in chunk]
        for r, dets in zip(chunk, predict_batch(model, processor, decoder, ims, num_beams,
                                                dtype=dtype), strict=True):
            dump[r["file_name"]] = sorted(dets, key=lambda d: -d["confidence"])[:300]
    return dump


def coco_map(dump: dict[str, list[dict[str, Any]]], coco_gt_path: Path) -> dict[str, float]:
    """Monitoring-only mAP via pycocotools (reporting uses common/score.sh)."""
    import contextlib
    import io

    from pycocotools.coco import COCO
    from pycocotools.cocoeval import COCOeval

    with contextlib.redirect_stdout(io.StringIO()):
        gt = COCO(str(coco_gt_path))
    fn2id = {im["file_name"]: im["id"] for im in gt.dataset["images"]}
    dets = []
    for fn, ds in dump.items():
        for d in ds:
            x1, y1, x2, y2 = d["bbox_xyxy"]
            dets.append({"image_id": fn2id[fn], "category_id": d["class_id"],
                         "bbox": [x1, y1, x2 - x1, y2 - y1], "score": d["confidence"]})
    if not dets:
        return {"map": 0.0, "map50": 0.0}
    with contextlib.redirect_stdout(io.StringIO()):
        dt = gt.loadRes(dets)
        ev = COCOeval(gt, dt, "bbox")
        ev.evaluate()
        ev.accumulate()
        ev.summarize()
    return {"map": float(ev.stats[0]), "map50": float(ev.stats[1])}


def log_params(model: Any) -> tuple[int, int]:
    """Trainable / total parameter counts."""
    tr = sum(p.numel() for p in model.parameters() if p.requires_grad)
    tot = sum(p.numel() for p in model.parameters())
    logger.info(f"trainable {tr:,} / total {tot:,} ({100 * tr / tot:.2f}%)")
    return tr, tot
