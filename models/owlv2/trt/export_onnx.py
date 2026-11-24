"""Export a fine-tuned OWLv2 to a "to-boxes" ONNX graph for TensorRT.

  HF_TOKEN=... python export_onnx.py --model ortizeg/ffm-owlv2-full --out owlv2.onnx \
      --ref-image /workspace/data/merged5/valid/<some>.jpg

Inside the graph (static batch 1, opset 17):
  pixel_values (1,3,1008,1008) fp32, already padded/resized/normalised (pre-processing
  stays OUTSIDE, like the published detectors)
  -> OWLv2-L/14 vision tower (patch embed, 24 layers, post_layernorm, class-token merge)
  -> detector layer_norm -> class head against the 5 FIXED prompt embeddings (a (5,768)
     constant: the text tower is not in the graph) -> box head + constant box bias, sigmoid
  -> decode: sigmoid per (token, class), top-300 over all 5184x5 pairs (no NMS, as chosen on
     val), class = idx % 5, token = idx // 5, cxcywh -> xyxy, x max(W, H) from
     orig_target_sizes, clipped to [0, W] x [0, H].
Outputs: boxes (1,300,4) fp32 original pixels, scores (1,300), labels (1,300) int32.
The objectness head is not in the graph (not used for scoring).
Outside: score >= conf filter (0.01 for the val dump, 0.25 for latency).
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import torch
from PIL import Image

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(HERE))
import owl  # noqa: E402
from fast_pre import preprocess  # noqa: E402

TOPK = 300


class ToBoxes(torch.nn.Module):
    def __init__(self, model, qemb: torch.Tensor):
        super().__init__()
        self.m = model
        self.register_buffer("qemb", qemb.detach().float().clone())

    def forward(self, pixel_values: torch.Tensor, orig_target_sizes: torch.Tensor):
        tok = owl.backbone_tokens(self.m, pixel_values)
        logits, boxes, _ = owl.heads(self.m, tok, self.qemb)  # objectness is dead code here
        b, n, c = logits.shape
        s, idx = logits.sigmoid().reshape(b, n * c).topk(TOPK, dim=1)
        labels = idx % c
        t = torch.div(idx, c, rounding_mode="floor")
        bx = torch.gather(boxes, 1, t.unsqueeze(-1).expand(b, TOPK, 4))
        xyxy = owl.cxcywh_to_xyxy(bx)
        wh = orig_target_sizes.float()  # (1, 2) = [W, H]
        scale = wh.max(dim=1, keepdim=True).values.unsqueeze(-1)  # (1,1,1)
        xyxy = xyxy * scale
        lim = torch.cat([wh, wh], dim=1).unsqueeze(1)  # (1,1,4) = W,H,W,H
        xyxy = torch.minimum(torch.maximum(xyxy, torch.zeros_like(xyxy)), lim)
        return xyxy, s, labels.to(torch.int32)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--ref-image", type=Path, required=True)
    a = ap.parse_args()
    from predict import Predictor

    pred = Predictor(a.model, nms_iou=None)  # fp32 on cuda, qemb from the fixed prompts
    assert pred.nms_iou is None
    model = pred.model.eval()
    wrap = ToBoxes(model, pred.qemb).cuda().eval()
    im = Image.open(a.ref_image).convert("RGB")
    w, h = im.size
    pv = torch.from_numpy(preprocess(np.asarray(im))).cuda()
    sz = torch.tensor([[w, h]], dtype=torch.int64, device="cuda")
    with torch.no_grad():
        ref = wrap(pv, sz)
        # cross-check the in-graph decode against owl.decode (thr 0, top-300)
        lg, bxs, _ = owl.heads(model, owl.backbone_tokens(model, pv), pred.qemb)
        dec = owl.decode(lg[0], bxs[0], w, h, thr=0.0, topk=TOPK, nms_iou=None)
    s_ref = np.array([d["confidence"] for d in dec])
    print("decode check: max |score diff|", float(np.abs(s_ref - ref[1][0].cpu().numpy()).max()),
          "max |box diff|", float(np.abs(np.array([d["bbox_xyxy"] for d in dec]) - ref[0][0].cpu().numpy()).max()),
          flush=True)
    np.savez(a.out.with_suffix(".ref.npz"), pixel_values=pv.cpu().numpy(), size=np.array([w, h]),
             boxes=ref[0].cpu().numpy(), scores=ref[1].cpu().numpy(), labels=ref[2].cpu().numpy())
    with torch.no_grad():
        torch.onnx.export(wrap, (pv, sz), str(a.out), opset_version=17,
                          input_names=["pixel_values", "orig_target_sizes"],
                          output_names=["boxes", "scores", "labels"], do_constant_folding=True)
    import onnx

    m = onnx.load(str(a.out), load_external_data=False)
    print("exported", a.out, f"{a.out.stat().st_size / 1e6:.0f} MB", "nodes", len(m.graph.node),
          "ops", sorted({n.op_type for n in m.graph.node}), flush=True)


if __name__ == "__main__":
    main()
