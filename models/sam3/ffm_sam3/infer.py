"""SAM 3 inference for the merged5 protocol: one image, five text prompts, boxes out.

Mirrors upstream's ``Sam3Processor`` (resize to 1008x1008, normalise with mean/std
0.5, score = sigmoid(class logit) * sigmoid(presence logit), cxcywh -> xyxy in
original pixels), which is also what the trainer's ``PostProcessImage`` does at
val time. Two differences, both for speed and neither changing the output:

- the five prompts run as one batch of five queries against a single image
  encoding (upstream's trainer does the same with ``category_chunk_size``),
- the text features of the fixed five-class vocabulary are computed once at
  start-up and reused, as a deployment would.

Masks are not computed (segmentation head off); only boxes are scored.
"""

from __future__ import annotations

from typing import Any

import torch
from PIL import Image
from torchvision.transforms import v2

CLASSES = ["player", "ball", "referee", "rim", "number"]  # merged5, index == eval id
RESOLUTION = 1008


class Sam3BoxPredictor:
    def __init__(self, model: torch.nn.Module, prompts: list[str] | None = None,
                 dtype: torch.dtype = torch.bfloat16, device: str = "cuda"):
        from sam3.model.data_misc import FindStage

        self.model = model
        self.device = device
        self.dtype = dtype
        self.prompts = prompts or CLASSES
        n = len(self.prompts)
        self.transform = v2.Compose([
            v2.ToDtype(torch.uint8, scale=True),
            v2.Resize(size=(RESOLUTION, RESOLUTION)),
            v2.ToDtype(torch.float32, scale=True),
            v2.Normalize(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5]),
        ])
        self.find_stage = FindStage(
            img_ids=torch.zeros(n, device=device, dtype=torch.long),
            text_ids=torch.arange(n, device=device, dtype=torch.long),
            input_boxes=None, input_boxes_mask=None, input_boxes_label=None,
            input_points=None, input_points_mask=None,
        )
        with torch.inference_mode(), torch.autocast("cuda", dtype=dtype):
            self.text_out = model.backbone.forward_text(self.prompts, device=device)

    @torch.inference_mode()
    def __call__(self, image: Image.Image, conf: float = 0.01, topk: int = 300) -> list[dict[str, Any]]:
        from sam3.model import box_ops

        w, h = image.size
        x = self.transform(v2.functional.to_image(image).to(self.device)).unsqueeze(0)
        with torch.autocast("cuda", dtype=self.dtype):
            backbone_out = self.model.backbone.forward_image(x)
            backbone_out.update(self.text_out)
            out = self.model.forward_grounding(
                backbone_out=backbone_out, find_input=self.find_stage,
                geometric_prompt=self.model._get_dummy_prompt(num_prompts=len(self.prompts)),
                find_target=None,
            )
        probs = out["pred_logits"].float().sigmoid()  # [n_prompts, Q, 1]
        presence = out["presence_logit_dec"].float().sigmoid().view(-1, 1, 1)
        scores = (probs * presence).squeeze(-1)  # [n_prompts, Q]
        boxes = box_ops.box_cxcywh_to_xyxy(out["pred_boxes"].float())  # [n_prompts, Q, 4], 0-1
        boxes = boxes.clamp(0, 1) * torch.tensor([w, h, w, h], device=boxes.device, dtype=boxes.dtype)
        n, q = scores.shape
        cls = torch.arange(n, device=scores.device).view(-1, 1).expand(n, q)
        scores, boxes, cls = scores.reshape(-1), boxes.reshape(-1, 4), cls.reshape(-1)
        keep = scores >= conf
        scores, boxes, cls = scores[keep], boxes[keep], cls[keep]
        order = scores.argsort(descending=True)[:topk]
        scores, boxes, cls = scores[order].cpu(), boxes[order].cpu(), cls[order].cpu()
        if self.device == "cuda":
            torch.cuda.synchronize()
        return [
            {"bbox_xyxy": [round(float(v), 2) for v in b.tolist()],
             "class_id": int(c), "confidence": round(float(s), 5)}
            for b, c, s in zip(boxes, cls, scores)
        ]
