# Clean-room spec: task-aligned assignment for the YOLOX gap head

Functional spec for `GapHead.tal_assign` in `models/yolox/yolox_m_basketball_merged5_gap.py`. Written from the
TOOD paper (Feng et al. 2021, arXiv 2108.07755, §3.2 "Task-aligned Sample Assignment"). The implementer must
not consult Ultralytics code (AGPL-3.0) or earlier versions of this function in git history. Apache-2.0 sources
(the paper; MMDetection or PaddleDetection) may be consulted.

## Interface (one image; called under `torch.no_grad()`)

Inputs
- `gt_cxcywh` [G, 4]: GT boxes, centre-x, centre-y, width, height, in input pixels.
- `gt_classes` [G]: GT class ids (float tensor holding integers).
- `box_preds` [A, 4]: decoded predicted boxes for every anchor, cx cy w h, input pixels.
- `obj_preds` [A, 1], `cls_preds` [A, C]: raw logits (apply sigmoid).
- `expanded_strides`, `x_shifts`, `y_shifts`: each [1, A]; anchor `a` has grid indices (x_shifts, y_shifts) and
  stride s; its centre is ((x_shift + 0.5)·s, (y_shift + 0.5)·s).
- `topk=10, alpha=0.5, beta=6.0, stal=16.0, eps=1e-9`.

Returns `(fg, matched, t)`:
- `fg` [A] bool: anchors assigned as positives.
- `matched` [num_fg] long: for each positive (in anchor order), the index of its GT.
- `t` [num_fg] float: each positive's normalised alignment target (below).

## Behaviour

1. **Candidates.** An anchor is a candidate for a GT if its centre lies strictly inside the GT box (margin
   greater than `eps` on all four sides). For this test only, any GT side shorter than `stal` is widened to
   `stal`, keeping the centre. Later steps use the true GT box.
2. **Quality.** For every (GT, anchor) pair: `u` = plain IoU between the true GT box and the predicted box.
   `s` = sigmoid(obj) × sigmoid(cls of the GT's class).
   Alignment `m = s^alpha · u^beta`, set to 0 for non-candidates.
3. **Top-k.** For each GT, take the `topk` anchors with the largest `m` (over all anchors); positives for that
   GT are those top-k anchors that are also candidates.
4. **Conflicts.** An anchor that is a positive for more than one GT keeps only the GT with the highest IoU `u`.
5. **Normalised target.** For each GT, over its final positives: `M` = max alignment `m`, `U` = max IoU `u`.
   Each positive of that GT gets `t = m · U / (M + eps)`. (So the best-aligned positive of each GT gets that
   GT's best IoU, and the others scale down in proportion.)
6. GTs with no positives contribute nothing. Use float32 internally; vectorise over G×A (G ≤ ~60, A ≤ ~14k).

## Acceptance

Equivalence is checked by the coordinator by running independent reference implementations on random
inputs. The implementer only needs a self-test against hand-made cases: a GT with an obvious best anchor,
two overlapping GTs that compete for an anchor, and a GT smaller than 16 px.
