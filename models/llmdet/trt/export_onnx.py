"""Export fine-tuned LLMDet (HF MMGroundingDino port) to a "to-boxes" ONNX graph.

  python models/llmdet/trt/export_onnx.py --ckpt /workspace/ckpt --out /workspace/t4/llmdet.onnx

Graph: pixel_values (1,3,750,1333) float32, already resized + ImageNet-normalised
(all basketball frames are 1920x1080 -> short 800 / cap 1333 gives 750x1333), and
orig_target_sizes (1,2) int64 [w, h]  ->  labels (1,300) int64, boxes (1,300,4) float32
xyxy in original pixels, scores (1,300) float32.

Inside the graph: Swin-L backbone, neck, text projection + fusion encoder, two-stage
proposal selection, decoder, heads, and the closed-set decode (sigmoid over the prompt's
tokens, mean over each class phrase's tokens, top-300 (query, class) pairs, cxcywh ->
xyxy, scale + clamp to the original size). The score >= 0.01 filter (predict.py) / 0.25
(latency) is applied on the host, like a conf threshold on the published detectors.

Baked in as constants: the BERT text encoder output for the fixed prompt
"player . ball . referee . rim . number ." (the text backbone is replaced by a module
that returns its precomputed last_hidden_state), the token ids/masks, and the
class<-token map. Multi-scale deformable attention uses HF's pure-PyTorch grid_sample
path (no kernels-community CUDA kernel), which exports to ONNX GridSample (opset 17).
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import torch
from torch import nn

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from llmdet_common import CLASSES, label_map, load, tokenize  # noqa: E402

H, W = 750, 1333


class _ConstText(nn.Module):
    """Stands in for the BERT text backbone: returns its output for the fixed prompt."""

    def __init__(self, hidden: torch.Tensor) -> None:
        super().__init__()
        self.register_buffer("hidden", hidden)

    def forward(self, *args, **kwargs):  # noqa: ANN002, ANN003, ARG002
        from transformers.modeling_outputs import BaseModelOutputWithPoolingAndCrossAttentions

        return BaseModelOutputWithPoolingAndCrossAttentions(last_hidden_state=self.hidden)


class ToBoxes(nn.Module):
    def __init__(self, model, tok: dict[str, torch.Tensor], topk: int = 300) -> None:
        super().__init__()
        self.model = model
        self.topk = topk
        for k, v in tok.items():
            self.register_buffer(k, v)
        lm = label_map(tok["input_ids"][0].cpu()).float()
        self.register_buffer("lmap", (lm / lm.sum(1, keepdim=True).clamp(min=1)).to(
            tok["input_ids"].device))  # (C, T)

    def forward(self, pixel_values: torch.Tensor, orig_target_sizes: torch.Tensor):
        mask = torch.ones((1, H, W), dtype=torch.long, device=pixel_values.device)
        out = self.model(pixel_values=pixel_values, pixel_mask=mask, input_ids=self.input_ids,
                         attention_mask=self.attention_mask, token_type_ids=self.token_type_ids)
        t = self.lmap.shape[1]
        prob = out.logits[0, :, :t].float().sigmoid()  # (Q, T)
        cls = prob @ self.lmap.T  # (Q, C)
        c = cls.shape[1]
        scores, idx = cls.flatten().topk(self.topk)
        qi = torch.div(idx, c, rounding_mode="floor")
        ci = idx - qi * c
        b = out.pred_boxes[0].float()[qi]
        cx, cy, bw, bh = b.unbind(-1)
        wh = orig_target_sizes[0].float()
        w, h = wh[0], wh[1]
        x1 = ((cx - bw / 2) * w).clamp(min=0)
        y1 = ((cy - bh / 2) * h).clamp(min=0)
        x2 = ((cx + bw / 2) * w).clamp(min=0)
        y2 = ((cy + bh / 2) * h).clamp(min=0)
        x1, x2 = torch.minimum(x1, w), torch.minimum(x2, w)
        y1, y2 = torch.minimum(y1, h), torch.minimum(y2, h)
        boxes = torch.stack([x1, y1, x2, y2], -1)
        return ci[None], boxes[None], scores[None]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--opset", type=int, default=17)
    a = ap.parse_args()
    model, processor = load(a.ckpt, device=a.device, use_kernels=False)
    model.eval()
    tok = tokenize(processor, 1, a.device)
    assert len(CLASSES) == 5  # noqa: PLR2004
    inner = model.model
    with torch.no_grad():
        from transformers.models import mm_grounding_dino  # noqa: F401

        mod = sys.modules[type(inner).__module__]
        masks, pos = mod.generate_masks_with_special_tokens_and_transfer_map(tok["input_ids"])
        hidden = inner.text_backbone(input_ids=tok["input_ids"], attention_mask=masks,
                                     token_type_ids=tok["token_type_ids"], position_ids=pos,
                                     return_dict=True).last_hidden_state
    inner.text_backbone = _ConstText(hidden)
    wrap = ToBoxes(model, tok).eval()
    px = torch.randn(1, 3, H, W, device=a.device)
    sz = torch.tensor([[1920, 1080]], dtype=torch.long, device=a.device)
    with torch.no_grad():
        ref = wrap(px, sz)
    a.out.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"px": px.cpu(), "labels": ref[0].cpu(), "boxes": ref[1].cpu(),
                "scores": ref[2].cpu()}, a.out.with_suffix(".ref.pt"))
    with torch.no_grad():
        torch.onnx.export(wrap, (px, sz), str(a.out), opset_version=a.opset,
                          input_names=["pixel_values", "orig_target_sizes"],
                          output_names=["labels", "boxes", "scores"], do_constant_folding=True)
    print(f"exported {a.out} ({a.out.stat().st_size / 1e6:.0f} MB); "
          f"ref top scores {ref[2][0, :5].tolist()}")


if __name__ == "__main__":
    main()
