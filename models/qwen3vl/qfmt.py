"""Prompt, target format, response parsing and box confidence for Qwen3-VL.

The prompt and label vocabulary are the zero-shot row's, verbatim
(object-detection-eval `vlm_zeroshot.yaml` row `qwen3_vl` +
`inference/vlm/qwen3_vl.py`), so the report can show zero-shot -> fine-tuned for
the same prompt. Vocabulary index == merged5 class id.

Target format is what Qwen3-VL emits zero-shot for this prompt: a ```json fenced
list of {"bbox_2d": [x1, y1, x2, y2], "label": "..."} with 0-1000 relative ints.
"""

from __future__ import annotations

import math
import re

VOCAB = [
    "basketball player",
    "orange basketball",
    "referee",
    "basketball hoop and backboard",
    "jersey number on a uniform",
]
PROMPT = (
    'Locate every instance that belongs to the following categories: "'
    + ", ".join(VOCAB)
    + '". Report bbox coordinates in JSON format.'
)


def format_target(boxes: list[dict]) -> str:
    """Boxes (jsonl records with class_id, bbox_1000) -> assistant text.

    Order: class (vocab order), then left-to-right, then top-to-bottom.
    """
    rows = sorted(boxes, key=lambda b: (b["class_id"], b["bbox_1000"][0], b["bbox_1000"][1]))
    lines = []
    for b in rows:
        x1, y1, x2, y2 = (min(1000, max(0, int(v))) for v in b["bbox_1000"])
        lines.append(f'\t{{"bbox_2d": [{x1}, {y1}, {x2}, {y2}], "label": "{VOCAB[b["class_id"]]}"}}')
    return "```json\n[\n" + ",\n".join(lines) + "\n]\n```"


_NUM = r"\s*(-?\d+(?:\.\d+)?)\s*"
_BOX_RE = re.compile(
    r'\{\s*"bbox_2d"\s*:\s*\[' + _NUM + "," + _NUM + "," + _NUM + "," + _NUM
    + r'\]\s*,\s*"label"\s*:\s*"([^"]*)"\s*\}'
)


def resolve_label(label: str) -> int | None:
    """Exact (case-insensitive) match, else shortest substring match (zero-shot rule)."""
    lab = label.lower().strip()
    names = [v.lower() for v in VOCAB]
    if lab in names:
        return names.index(lab)
    cands = [(len(n), i) for i, n in enumerate(names) if lab in n or n in lab]
    return min(cands)[1] if cands else None


def parse_with_confidence(text: str, token_ends: list[int] | None, token_logprobs: list[float] | None,
                          width: int, height: int, max_boxes: int = 300) -> list[dict]:
    """Parse the response into dump boxes in original pixels.

    Confidence = exp(mean log-prob) of the tokens overlapping the span from the
    first coordinate to the end of the label string. ``token_ends[i]`` is the
    character offset in ``text`` where token i ends. If logprobs are absent
    (should not happen) confidence falls back to 1.0 and the caller must say so.
    """
    out: list[dict] = []
    seen: set[tuple] = set()
    for m in _BOX_RE.finditer(text):
        cid = resolve_label(m.group(5))
        if cid is None:
            continue
        x1, y1, x2, y2 = (min(1000.0, max(0.0, float(m.group(k)))) for k in range(1, 5))
        if x2 <= x1 or y2 <= y1:
            continue
        key = (cid, x1, y1, x2, y2)
        if key in seen:  # repetition loops
            continue
        seen.add(key)
        conf = 1.0
        if token_ends is not None and token_logprobs is not None:
            s, e = m.start(1), m.end(5)
            lps = []
            start = 0
            for end, lp in zip(token_ends, token_logprobs, strict=True):
                if end > s and start < e:
                    lps.append(lp)
                start = end
                if start >= e:
                    break
            if lps:
                conf = math.exp(sum(lps) / len(lps))
        out.append({
            "bbox_xyxy": [x1 / 1000 * width, y1 / 1000 * height, x2 / 1000 * width, y2 / 1000 * height],
            "class_id": cid,
            "confidence": float(conf),
        })
        if len(out) >= max_boxes:
            break
    return out
