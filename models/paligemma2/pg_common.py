"""PaliGemma 2 detection format: encode targets, parse generations, score confidence.

PaliGemma's native detection output is, per object,
``<locY1><locX1><locY2><locX2> label`` with objects joined by `` ; ``. Each loc
token is one of 1024 bins over the (squashed, non-aspect-preserving) image, in
y1 x1 y2 x2 order. We encode ``bin = min(1023, floor(c * 1024))`` and decode the
bin centre ``(bin + 0.5) / 1024``.

Objects in a target are ordered by class (prompt order) then raster (y1, x1), so
the sequence is deterministic.

This module is pure python (no torch) so its format logic is unit-testable on a
laptop.
"""

from __future__ import annotations

import math
from typing import Any

CLASSES = ["player", "ball", "referee", "rim", "number"]
PREFIX = "detect " + " ; ".join(CLASSES)
NUM_BINS = 1024


def to_bin(c: float) -> int:
    """Normalised coordinate in [0, 1] -> loc bin index."""
    return max(0, min(NUM_BINS - 1, math.floor(c * NUM_BINS)))


def from_bin(b: int) -> float:
    """Loc bin index -> normalised coordinate (bin centre)."""
    return (b + 0.5) / NUM_BINS


def encode_suffix(boxes: list[dict[str, Any]], width: int, height: int) -> str:
    """jsonl boxes (``bbox_xyxy`` pixels, ``class_id``) -> PaliGemma target string."""
    items = []
    for b in boxes:
        x1, y1, x2, y2 = b["bbox_xyxy"]
        bins = (to_bin(y1 / height), to_bin(x1 / width), to_bin(y2 / height), to_bin(x2 / width))
        items.append((b["class_id"], bins))
    items.sort(key=lambda t: (t[0], t[1][0], t[1][1]))
    return " ; ".join(
        "".join(f"<loc{v:04d}>" for v in bins) + " " + CLASSES[cid] for cid, bins in items
    )


def parse_tokens(
    tokens: list[str], logprobs: list[float], width: int, height: int
) -> list[dict[str, Any]]:
    """Parse generated tokens (as strings) + their log-probs into dump boxes.

    A box is 4 consecutive ``<locNNNN>`` tokens followed by label tokens up to the
    next ``;`` / loc token / end. Confidence = exp(mean log-prob) over the 4 loc
    tokens and the label tokens (separators and whitespace-only tokens excluded).
    Unknown labels and malformed groups are dropped.
    """
    out: list[dict[str, Any]] = []
    i, n = 0, len(tokens)
    while i < n:
        if not _is_loc(tokens[i]):
            i += 1
            continue
        j = i
        while j < n and _is_loc(tokens[j]):
            j += 1
        locs = list(range(i, j))
        if len(locs) < 4:
            i = j
            continue
        locs = locs[-4:]  # if more than 4 locs in a row, the last 4 belong to the label
        k = j
        label_idx: list[int] = []
        while k < n and not _is_loc(tokens[k]) and ";" not in tokens[k]:
            if tokens[k].replace("\u2581", " ").strip() and not tokens[k].startswith("<"):
                label_idx.append(k)
            k += 1
        label = "".join(tokens[t] for t in label_idx).replace("▁", " ").strip()
        i = k
        if label not in CLASSES or not label_idx:
            continue
        y1, x1, y2, x2 = (from_bin(_loc_val(tokens[t])) for t in locs)
        if x2 <= x1 or y2 <= y1:
            continue
        lp = [logprobs[t] for t in locs + label_idx]
        out.append(
            {
                "bbox_xyxy": [x1 * width, y1 * height, x2 * width, y2 * height],
                "class_id": CLASSES.index(label),
                "confidence": float(math.exp(sum(lp) / len(lp))),
            }
        )
    return out


def _is_loc(tok: str) -> bool:
    return tok.startswith("<loc") and tok.endswith(">") and len(tok) == 9


def _loc_val(tok: str) -> int:
    return int(tok[4:8])
