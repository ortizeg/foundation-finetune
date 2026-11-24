"""YOLOX-M gap ablations (docs/plans/yolox_gap.md).

The merged5 AdamW exp next to this file (the published recipe), plus five knobs settable with YOLOX's
`-o key value` opts. The defaults reproduce the published head exactly:

    iou_loss_type  "iou"  (or "giou")  regression loss (YOLOX IOUloss: iou = 1 - IoU^2, giou = 1 - GIoU)
    reg_weight     5.0                 weight on the IoU loss (YOLOX hard-codes 5.0)
    simota_topk    10                  SimOTA dynamic-k candidate count (YOLOX hard-codes 10)
    center_radius  1.5                 SimOTA centre-prior radius, in strides (YOLOX hard-codes 1.5)
    l1_from_start  0                   1: L1 box loss from epoch 0 (YOLOX turns it on only for the no-aug tail)

The SimOTA methods below are YOLOX 8d71c7f's `get_geometry_constraint` / `simota_matching` with the two
hard-coded constants read from the head instead.
"""

import importlib.util
from pathlib import Path

import torch
import torch.nn as nn

_spec = importlib.util.spec_from_file_location(
    "_yolox_merged5_base", Path(__file__).resolve().parent / "yolox_m_basketball_merged5_adamw.py"
)
_base = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_base)


def _gap_head_cls():
    from yolox.models import YOLOXHead
    from yolox.models.losses import IOUloss

    class _ScaledIOU(IOUloss):
        def __init__(self, loss_type, scale):
            super().__init__(reduction="none", loss_type=loss_type)
            self.scale = scale

        def forward(self, pred, target):
            return super().forward(pred, target) * self.scale

    class GapHead(YOLOXHead):
        def __init__(self, *a, iou_loss_type="iou", reg_weight=5.0, simota_topk=10, center_radius=1.5,
                     l1_from_start=0, **k):
            super().__init__(*a, **k)
            self.iou_loss = _ScaledIOU(iou_loss_type, reg_weight / 5.0)
            self.simota_topk = int(simota_topk)
            self.center_radius = float(center_radius)
            self.l1_from_start = bool(l1_from_start)
            self.use_l1 = self.l1_from_start

        def train(self, mode=True):
            super().train(mode)
            if self.l1_from_start:
                self.use_l1 = True
            return self

        def get_geometry_constraint(self, gt_bboxes_per_image, expanded_strides, x_shifts, y_shifts):
            s = expanded_strides[0]
            xc = ((x_shifts[0] + 0.5) * s).unsqueeze(0)
            yc = ((y_shifts[0] + 0.5) * s).unsqueeze(0)
            d = s.unsqueeze(0) * self.center_radius
            c_l = xc - (gt_bboxes_per_image[:, 0:1] - d)
            c_r = (gt_bboxes_per_image[:, 0:1] + d) - xc
            c_t = yc - (gt_bboxes_per_image[:, 1:2] - d)
            c_b = (gt_bboxes_per_image[:, 1:2] + d) - yc
            is_in_centers = torch.stack([c_l, c_t, c_r, c_b], 2).min(dim=-1).values > 0.0
            anchor_filter = is_in_centers.sum(dim=0) > 0
            return anchor_filter, is_in_centers[:, anchor_filter]

        def simota_matching(self, cost, pair_wise_ious, gt_classes, num_gt, fg_mask):
            matching_matrix = torch.zeros_like(cost, dtype=torch.uint8)
            n_candidate_k = min(self.simota_topk, pair_wise_ious.size(1))
            topk_ious, _ = torch.topk(pair_wise_ious, n_candidate_k, dim=1)
            dynamic_ks = torch.clamp(topk_ious.sum(1).int(), min=1)
            for gt_idx in range(num_gt):
                _, pos_idx = torch.topk(cost[gt_idx], k=dynamic_ks[gt_idx], largest=False)
                matching_matrix[gt_idx][pos_idx] = 1
            anchor_matching_gt = matching_matrix.sum(0)
            if anchor_matching_gt.max() > 1:
                multiple_match_mask = anchor_matching_gt > 1
                _, cost_argmin = torch.min(cost[:, multiple_match_mask], dim=0)
                matching_matrix[:, multiple_match_mask] *= 0
                matching_matrix[cost_argmin, multiple_match_mask] = 1
            fg_mask_inboxes = anchor_matching_gt > 0
            num_fg = fg_mask_inboxes.sum().item()
            fg_mask[fg_mask.clone()] = fg_mask_inboxes
            matched_gt_inds = matching_matrix[:, fg_mask_inboxes].argmax(0)
            gt_matched_classes = gt_classes[matched_gt_inds]
            pred_ious_this_matching = (matching_matrix * pair_wise_ious).sum(0)[fg_mask_inboxes]
            return num_fg, gt_matched_classes, pred_ious_this_matching, matched_gt_inds

    return GapHead


class Exp(_base.Exp):
    def __init__(self):
        super().__init__()
        self.exp_name = "yolox_m_basketball_merged5_gap"
        self.iou_loss_type = "iou"
        self.reg_weight = 5.0
        self.simota_topk = 10
        self.center_radius = 1.5
        self.l1_from_start = 0

    def get_model(self):
        from yolox.models import YOLOX, YOLOPAFPN

        def init_yolo(M):
            for m in M.modules():
                if isinstance(m, nn.BatchNorm2d):
                    m.eps = 1e-3
                    m.momentum = 0.03

        if getattr(self, "model", None) is None:
            in_channels = [256, 512, 1024]
            backbone = YOLOPAFPN(self.depth, self.width, in_channels=in_channels, act=self.act)
            head = _gap_head_cls()(
                self.num_classes, self.width, in_channels=in_channels, act=self.act,
                iou_loss_type=self.iou_loss_type, reg_weight=self.reg_weight, simota_topk=self.simota_topk,
                center_radius=self.center_radius, l1_from_start=self.l1_from_start,
            )
            self.model = YOLOX(backbone, head)
            self.model.apply(init_yolo)
            self.model.head.initialize_biases(1e-2)

        self.model.train()
        return self.model
