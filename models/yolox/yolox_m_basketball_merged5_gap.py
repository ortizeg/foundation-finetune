"""YOLOX-M gap ablations (docs/plans/yolox_gap.md).

The merged5 AdamW exp next to this file (the published recipe), plus five knobs settable with YOLOX's
`-o key value` opts. The defaults reproduce the published head exactly:

    iou_loss_type  "iou"  (or "giou")  regression loss (YOLOX IOUloss: iou = 1 - IoU^2, giou = 1 - GIoU)
    reg_weight     5.0                 weight on the IoU loss (YOLOX hard-codes 5.0)
    simota_topk    10                  SimOTA dynamic-k candidate count (YOLOX hard-codes 10)
    center_radius  1.5                 SimOTA centre-prior radius, in strides (YOLOX hard-codes 1.5)
    l1_from_start  0                   1: L1 box loss from epoch 0 (YOLOX turns it on only for the no-aug tail)
    obj_target     "binary"            objectness target/loss: "binary" (YOLOX: BCE to 1 on every SimOTA positive),
                                       "iou" (BCE to the positive's IoU with its GT, detached: IoU-aware objectness),
                                       "qfl" (Quality Focal Loss, beta 2, to the same IoU targets; negatives focal)
    assigner       "simota"            "simota" (YOLOX) or "tal": task-aligned assignment (TOOD, Feng et al. 2021,
                                       arXiv 2108.07755; topk 10, alpha 0.5, beta 6; candidates = anchor centres
                                       inside the GT, with GT sides < 16 px widened to 16 for candidate selection). Score used for
                                       alignment = sigmoid(obj) * sigmoid(cls[gt]) (YOLOX's inference score). Targets:
                                       obj (all anchors) and cls (positives) both -> the normalised alignment metric
                                       t = align * max_IoU(gt) / max_align(gt); box IoU loss weighted by t; obj, cls and
                                       box losses normalised by sum(t). Plain IoU in the
                                       metric. obj_target is ignored when assigner is "tal".

The SimOTA methods below are YOLOX 8d71c7f's `get_geometry_constraint` / `simota_matching` with the two
hard-coded constants read from the head instead.
"""

import importlib.util
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F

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
                     l1_from_start=0, obj_target="binary", assigner="simota", **k):
            super().__init__(*a, **k)
            self.iou_loss = _ScaledIOU(iou_loss_type, reg_weight / 5.0)
            self.simota_topk = int(simota_topk)
            self.center_radius = float(center_radius)
            self.l1_from_start = bool(l1_from_start)
            self.use_l1 = self.l1_from_start
            assert obj_target in ("binary", "iou", "qfl"), obj_target
            self.obj_target = obj_target
            assert assigner in ("simota", "tal"), assigner
            self.assigner = assigner

        def train(self, mode=True):
            super().train(mode)
            if self.l1_from_start:
                self.use_l1 = True
            return self

        @torch.no_grad()
        def tal_assign(self, gt_cxcywh, gt_classes, box_preds, obj_preds, cls_preds, expanded_strides, x_shifts,
                       y_shifts, topk=10, alpha=0.5, beta=6.0, stal=16.0, eps=1e-9):
            """Task-aligned assignment (TOOD, Feng et al. 2021, arXiv 2108.07755, sec. 3.2) for one image.

            Clean-room implementation of docs/plans/tal_cleanroom_spec.md. Returns (fg [A] bool, matched GT index
            per positive [num_fg] long, normalised alignment target per positive [num_fg] float).
            """
            gt = gt_cxcywh.float()
            bp = box_preds.float()
            num_gt, num_anchors = gt.shape[0], bp.shape[0]
            dev = bp.device

            # Anchor centres in input pixels.
            st = expanded_strides[0].float()
            ax = (x_shifts[0].float() + 0.5) * st
            ay = (y_shifts[0].float() + 0.5) * st

            # 1. Candidates: centre strictly inside the GT box, sides widened to at least `stal` (test only).
            half = gt[:, 2:4].clamp(min=stal) / 2
            margins = torch.stack([
                ax[None, :] - (gt[:, 0:1] - half[:, 0:1]),
                (gt[:, 0:1] + half[:, 0:1]) - ax[None, :],
                ay[None, :] - (gt[:, 1:2] - half[:, 1:2]),
                (gt[:, 1:2] + half[:, 1:2]) - ay[None, :],
            ], dim=0)  # [4, G, A]
            cand = margins.amin(dim=0) > eps  # [G, A]

            # 2. Quality: plain IoU (true GT vs predicted box) and score = sigmoid(obj) * sigmoid(cls[gt class]).
            g1 = gt[:, :2] - gt[:, 2:4] / 2
            g2 = gt[:, :2] + gt[:, 2:4] / 2
            p1 = bp[:, :2] - bp[:, 2:4] / 2
            p2 = bp[:, :2] + bp[:, 2:4] / 2
            wh = (torch.min(g2[:, None, :], p2[None, :, :]) - torch.max(g1[:, None, :], p1[None, :, :])).clamp(min=0)
            inter = wh[..., 0] * wh[..., 1]
            area_g = (gt[:, 2] * gt[:, 3]).clamp(min=0)
            area_p = (bp[:, 2] * bp[:, 3]).clamp(min=0)
            union = area_g[:, None] + area_p[None, :] - inter
            ious = inter / union.clamp(min=eps)  # [G, A]

            obj_p = obj_preds.float().sigmoid()[:, 0]  # [A]
            cls_p = cls_preds.float().sigmoid()  # [A, C]
            score = cls_p.t()[gt_classes.long()] * obj_p[None, :]  # [G, A]
            align = score.pow(alpha) * ious.pow(beta) * cand.float()  # [G, A]

            # 3. Top-k per GT over all anchors, kept only where the anchor is a candidate.
            k = min(int(topk), num_anchors)
            top_idx = align.topk(k, dim=1).indices
            pos = torch.zeros((num_gt, num_anchors), dtype=torch.bool, device=dev)
            pos.scatter_(1, top_idx, True)
            pos &= cand

            # 4. Conflicts: an anchor positive for several GTs keeps the one with the highest IoU.
            fg = pos.any(dim=0)  # [A]
            best_gt = torch.where(pos, ious, torch.full_like(ious, -1.0)).argmax(dim=0)  # [A]
            pos = (torch.arange(num_gt, device=dev)[:, None] == best_gt[None, :]) & fg[None, :]

            # 5. Normalised target t = m * max_IoU(gt) / (max_align(gt) + eps), over each GT's final positives.
            zeros = torch.zeros_like(align)
            max_align = torch.where(pos, align, zeros).amax(dim=1)  # [G]
            max_iou = torch.where(pos, ious, zeros).amax(dim=1)  # [G]

            fg_idx = fg.nonzero(as_tuple=False).squeeze(1)
            matched = best_gt[fg_idx].long()
            t = align[matched, fg_idx] * max_iou[matched] / (max_align[matched] + eps)
            return fg, matched, t

        def get_losses(self, imgs, x_shifts, y_shifts, expanded_strides, labels, outputs, origin_preds, dtype):
            """YOLOX 8d71c7f get_losses (OOM-to-CPU retry dropped), with the objectness target and loss set by
            obj_target. "binary" is the original line for line."""
            bbox_preds = outputs[:, :, :4]
            obj_preds = outputs[:, :, 4:5]
            cls_preds = outputs[:, :, 5:]
            nlabel = (labels.sum(dim=2) > 0).sum(dim=1)
            total_num_anchors = outputs.shape[1]
            x_shifts = torch.cat(x_shifts, 1)
            y_shifts = torch.cat(y_shifts, 1)
            expanded_strides = torch.cat(expanded_strides, 1)
            if self.use_l1:
                origin_preds = torch.cat(origin_preds, 1)
            cls_targets, reg_targets, l1_targets, obj_targets, fg_masks, tal_w = [], [], [], [], [], []
            num_fg, num_gts = 0.0, 0.0
            for batch_idx in range(outputs.shape[0]):
                num_gt = int(nlabel[batch_idx])
                num_gts += num_gt
                if num_gt == 0:
                    cls_target = outputs.new_zeros((0, self.num_classes))
                    reg_target = outputs.new_zeros((0, 4))
                    l1_target = outputs.new_zeros((0, 4))
                    obj_target = outputs.new_zeros((total_num_anchors, 1))
                    fg_mask = outputs.new_zeros(total_num_anchors).bool()
                else:
                    gt_bboxes_per_image = labels[batch_idx, :num_gt, 1:5]
                    gt_classes = labels[batch_idx, :num_gt, 0]
                    if self.assigner == "tal":
                        fg_mask, matched_gt_inds, t_fg = self.tal_assign(
                            gt_bboxes_per_image, gt_classes, bbox_preds[batch_idx], obj_preds[batch_idx],
                            cls_preds[batch_idx], expanded_strides, x_shifts, y_shifts)
                        gt_matched_classes = gt_classes[matched_gt_inds]
                        pred_ious_this_matching = t_fg  # cls target = one-hot * t
                        num_fg_img = int(fg_mask.sum())
                        tal_w.append(t_fg)
                    else:
                        gt_matched_classes, fg_mask, pred_ious_this_matching, matched_gt_inds, num_fg_img = \
                            self.get_assignments(batch_idx, num_gt, gt_bboxes_per_image, gt_classes,
                                                 bbox_preds[batch_idx], expanded_strides, x_shifts, y_shifts,
                                                 cls_preds, obj_preds)
                    num_fg += num_fg_img
                    cls_target = F.one_hot(gt_matched_classes.to(torch.int64), self.num_classes) \
                        * pred_ious_this_matching.unsqueeze(-1)
                    if self.obj_target == "binary" and self.assigner != "tal":
                        obj_target = fg_mask.unsqueeze(-1)
                    else:
                        obj_target = outputs.new_zeros((total_num_anchors, 1))
                        obj_target[fg_mask, 0] = pred_ious_this_matching.to(obj_target.dtype).clamp(0, 1)
                    reg_target = gt_bboxes_per_image[matched_gt_inds]
                    if self.use_l1:
                        l1_target = self.get_l1_target(outputs.new_zeros((num_fg_img, 4)),
                                                       gt_bboxes_per_image[matched_gt_inds], expanded_strides[0][fg_mask],
                                                       x_shifts=x_shifts[0][fg_mask], y_shifts=y_shifts[0][fg_mask])
                cls_targets.append(cls_target)
                reg_targets.append(reg_target)
                obj_targets.append(obj_target.to(dtype))
                fg_masks.append(fg_mask)
                if self.use_l1:
                    l1_targets.append(l1_target)
            cls_targets = torch.cat(cls_targets, 0)
            reg_targets = torch.cat(reg_targets, 0)
            obj_targets = torch.cat(obj_targets, 0)
            fg_masks = torch.cat(fg_masks, 0)
            if self.use_l1:
                l1_targets = torch.cat(l1_targets, 0)
            num_fg = max(num_fg, 1)
            op = obj_preds.view(-1, 1)
            if self.assigner == "tal":
                w = torch.cat(tal_w).to(outputs.dtype) if tal_w else outputs.new_zeros(0)
                tsum = max(float(w.sum()), 1.0)
                loss_iou = (self.iou_loss(bbox_preds.view(-1, 4)[fg_masks], reg_targets) * w).sum() / tsum
                loss_obj = self.bcewithlog_loss(op, obj_targets).sum() / tsum
                loss_cls = self.bcewithlog_loss(cls_preds.view(-1, self.num_classes)[fg_masks], cls_targets).sum() / tsum
                loss_l1 = (self.l1_loss(origin_preds.view(-1, 4)[fg_masks], l1_targets)).sum() / num_fg \
                    if self.use_l1 else 0.0
                loss = 5.0 * loss_iou + loss_obj + loss_cls + loss_l1
                return loss, 5.0 * loss_iou, loss_obj, loss_cls, loss_l1, num_fg / max(num_gts, 1)
            loss_iou = (self.iou_loss(bbox_preds.view(-1, 4)[fg_masks], reg_targets)).sum() / num_fg
            if self.obj_target == "qfl":
                loss_obj = (F.binary_cross_entropy_with_logits(op, obj_targets, reduction="none")
                            * (op.sigmoid() - obj_targets).abs().pow(2.0)).sum() / num_fg
            else:
                loss_obj = (self.bcewithlog_loss(op, obj_targets)).sum() / num_fg
            loss_cls = (self.bcewithlog_loss(cls_preds.view(-1, self.num_classes)[fg_masks], cls_targets)).sum() / num_fg
            loss_l1 = (self.l1_loss(origin_preds.view(-1, 4)[fg_masks], l1_targets)).sum() / num_fg if self.use_l1 else 0.0
            reg_weight = 5.0
            loss = reg_weight * loss_iou + loss_obj + loss_cls + loss_l1
            return loss, reg_weight * loss_iou, loss_obj, loss_cls, loss_l1, num_fg / max(num_gts, 1)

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
        self.obj_target = "binary"
        self.assigner = "simota"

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
                obj_target=self.obj_target, assigner=self.assigner,
            )
            self.model = YOLOX(backbone, head)
            self.model.apply(init_yolo)
            self.model.head.initialize_biases(1e-2)

        self.model.train()
        return self.model
