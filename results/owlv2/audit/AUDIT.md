# Audit: `owlv2`, arm `peft` (heads + final layer_norm, 1.1% trainable)

Reported: val 0.5573, test 0.5408 (`full`: val 0.6235, test 0.6121).
Audited checkpoint: `ortizeg/ffm-owlv2-peft` (pulled from HF), run locally on an M4 Pro
(MPS, fp32) with the same `owl.py` functions as `predict.py`. No vast box was used: $0.

**Verdict: REAL.** The coordinate path, the loss, and the trainable set are all correct.
`peft` fits its own training data only to train mAP 0.693 (AP50 0.973), with a train-to-val
gap of 0.14. Frozen ViT tokens plus re-trained heads cap box tightness, and that is the
whole story. `full`, which unfreezes the tower, gains about 0.07, mostly at mAP75.

## 1. Format oracle

merged5 val GT goes through `owl.load_split`, which is the training encoding (cxcywh divided
by max(W, H), so it is normalised to the bottom/right-padded square). The result is fed as
`boxes` with one-hot logits into the exact `owl.decode` (top-300 over (token, class),
`cxcywh_to_xyxy * max(W, H)`, clip). Scored with `common/score.sh valid`:
**mAP 1.0000 / AP50 1.0000**.

The flip augmentation round-trips exactly. Flipping twice is the identity (error 3e-8).
Flipped cx times max(W, H) equals W minus the pixel cx (error 1e-4 px), so the flip is
correct with bottom/right padding.

## 2. Train-set fit (decisive)

The selected checkpoint (epoch 58) predicted every 8th train image (58 images) with the
predict path. It was scored with `score_vlm_metrics` against merged5 train GT filtered to
those images.

| set | mAP50:95 | AP50 | AP75 | AP50 player / ball / referee / rim / number |
|---|---|---|---|---|
| train (58 img) | **0.693** | 0.973 | 0.853 | 0.989 / 0.935 / 0.993 / 0.992 / 0.956 |
| val (96, stored dump) | 0.557 | 0.905 | 0.614 | 0.973 / 0.797 / 0.898 / 0.918 / 0.938 |
| test (94) | 0.541 | 0.884 | 0.606 | (as reported) |

Local reproduction check: 8 val images re-predicted on MPS match the stored `valid.json`.
The box counts are identical, confidences agree to within 2e-4, and boxes agree to within
0.01 px. The 8-image subset scores 0.560. The stored val dump also scores 0.5573 against
the locally built merged5 val json, the same as `score.sh`.

The fit is well above val, so the pipeline trains correctly. It is not saturated, though:
train AP50 is 0.97 while mAP50:95 is only 0.69. The heads detect everything they were
trained on but cannot localise tightly from frozen tokens. Train-log GIoU loss is 0.152 per
matched box at epoch 60 (mean GIoU about 0.85), and still drifting down only slowly.
Doubling to 120 epochs gave val 0.553 against 0.557, so more head training doesn't help.
This is capacity-limited.

## 3. Visual (PNGs in this folder; red = GT, colour = pred ≥ 0.3)

`val_peft_{0,1,2}.png` and `train_peft_{0,1}.png`. Boxes sit on the right objects, with
the right classes and no offset, scale or x/y swap. The aspect ratio is right across the
full 1920x1080 frame, including the right/bottom edges, so the max(W, H) mapping is
correct.

The val errors are:
- merged or duplicated boxes on tightly overlapping player clusters (for example
  val_peft_2, centre);
- slightly loose number boxes;
- a truncated referee at the bottom edge behind the black overlay, where GT extends past
  the visible body.

These are model errors, not geometry errors.

## 4. Code review (models/owlv2/owl.py, train.py, predict.py, cache.py vs transformers 4.51.3 / scenic)

- **Feature path.** `backbone_tokens` runs vision_model, then `post_layernorm`, then patch
  tokens times the CLS token. It is identical to HF `image_embedder`: HF's
  `last_hidden_state` is pre-post-LN, and post-LN is applied in the embedder. The detector
  `layer_norm` is applied in `heads`, as in HF.
- **Class head.** `class_predictor(feats, q, None)` runs HF's own module: dense0, L2-norm
  on both sides, einsum, then `(logits + logit_shift) * (elu(logit_scale) + 1)`. The query
  embeddings are `get_text_features` (projected); the head normalises them, so they match
  zero-shot. **Gradient reaches logit_shift and logit_scale:** in a backward test on the
  real model, every trainable tensor got a nonzero grad (logit_shift.w 65,
  logit_scale.w 286, dense0.w 10, layer_norm.w 35, and so on). The checkpoint's
  class_head weights differ from base by up to 0.43.
- **Box head and grid prior.** HF `box_predictor` is box_head + `box_bias`, then sigmoid,
  with the output in cxcywh normalised to the padded square. `box_bias` is the fixed
  scenic prior: grid-corner centres (1..72)/72 as logits, with size bias logit(1/72).
  It is not trainable, as in the reference (`requires_grad=False`). sigmoid(bias[0]) is
  0.014 everywhere, and the last token sits at (1.0, 1.0, 0.014, 0.014). Feature map
  reshape: (b, 72, 72, d), row-major, matching HF.
- **Hungarian matching.** It runs per image over all 5184 tokens. Its cost is 2 x focal
  class cost (Deformable-DETR / scenic form: alpha (1-p)^g (-log p) minus
  (1-alpha) p^g (-log(1-p)), indexed at the GT labels), plus 5 x L1 on cxcywh, plus
  2 x (−GIoU) on xyxy. Prediction and target boxes use the same format (padded-square
  normalised).
- **Classification loss.** It is torchvision `sigmoid_focal_loss` with alpha 0.25 and
  gamma 2 on the (tokens x 5) logits. The one-hot target is set only at matched
  (token, label), so every unmatched token is pushed to 0 for all 5 prompts. The losses
  are summed and normalised by the number of GT boxes, as in DETR/scenic. L1 and GIoU are
  on matched pairs only.
- **Objectness.** It is trained: focal loss with matched = 1, weight 1. HF's
  `objectness_predictor` detaches its input, so it does not backprop into layer_norm,
  which is the reference behaviour. It is not used for scoring, which matches HF
  post-processing. The documentation already states this (deviation 4).
- **Decode.** Sigmoid per (token, class), threshold 0.01, top 300, no NMS (selected on
  val), then times max(W, H) and clip. It matches HF `_scale_boxes`. There is no
  truncation issue: images have about 20 GT and 300 candidates.
- **Class ids.** merged5 ids 0..4 are (player, ball, referee, rim, number), which matches
  the PROMPTS order. The per-class APs above confirm this.
- **Trainable set (counted on a loaded model with train.py's freezing).** 4,994,823
  params: layer_norm, class_head.{dense0, logit_shift, logit_scale},
  box_head.dense{0,1,2}, objectness_head.dense{0,1,2}. The optimizer group is exactly
  these. In the checkpoint, the vision tower, text tower, projections and logit_scale are
  bit-identical to base, and every head group changed.
- **Schedule and loss.** The lr schedule is applied per step (warmup, then cosine), and
  the loss falls monotonically (1.05 → 0.376; cls 0.084 → 0.010, GIoU 0.36 → 0.15).
- **Minor, not a bug.** Train tokens were cached under TF32 and stored fp16, while predict
  runs exact fp32. The monitor and the official val score agree to within 0.0004, so the
  mismatch is negligible.

## 5. Outside reference

OWL-ViT and OWLv2 (scenic) fine-tune end-to-end: the image tower and heads, with the
DETR-style set loss used here. Heads-only on frozen tokens is a deliberately weak PEFT
baseline, and nobody publishes it as a strong recipe. The 2/5/2 cost and loss weights are
the standard Deformable-DETR values. Input 1008 is native for L/14. A 1920x1080 frame lands
at 0.525x, so a patch covers about 27 source px. That limits localisation of the ball and
jersey numbers for any frozen-feature head, and it is the usual reason end-to-end tuning
(the `full` arm, +0.07 test, mostly mAP75 0.606 → 0.696) wins.

## 6. Verdict: REAL

There is no defect in the encode/decode path (oracle 1.000) or in the loss, matching, grid
prior, gradient flow or trainable set. Train fit 0.693 is well above val 0.557 and test
0.541, and longer training does not raise val. The `peft` number is the capacity of
heads-only adaptation on frozen OWLv2-L tokens. No fix, and no re-prediction.

Scratch artefacts (not in repo):
`/private/tmp/claude-501/-Users-ortizeg-1Projects-------Next-Play-code-object-detection-eval/acd6c292-13b0-415a-aa20-8ba88f3e3924/scratchpad/owlv2/`
(audit_checks.py, predict_local.py, draw.py, oracle_valid.json, train_sub.json, val_sub.json).
