# Audit: yoloe linear probe (`yoloe_peft` 1280, `yoloe_peft_640`)

Date 2026-11-17. Scope: the two YOLOE-26x linear-probe arms only. The round-2 runs and
folders (`ffm-yoloe-r2-*`, `*frac*`, `mid_640`) were not touched. No vast box was used:
everything ran on the Mac CPU in object-detection-eval's `vlm` env (ultralytics 8.4.163,
the training version). Checkpoints were pulled from `ortizeg/ffm-yoloe-yoloe-peft` and
`ortizeg/ffm-yoloe-yoloe-peft-640`. **$0 spent.**

**Verdict: REAL.** The pipeline is wired correctly. The probe starts from our 5 text
prompts and trains exactly the 6 classifier convs. Predict uses the probed weights. The
low number is the ceiling of a probe that cannot move a box: the frozen box head never
produces a rim-shaped box, and at 640 it almost never produces a number-shaped box.

## Headline numbers (merged5 mAP@50:95, plain fine-tune scorer)

| | zero-shot (probe epoch 0) val | probe val | probe train (60 imgs) | zero-shot train (60 imgs) | probe test |
|---|---|---|---|---|---|
| 1280 | 0.262 | 0.400 | 0.415 | 0.275 | 0.414 |
| 640 | 0.190 | 0.310 | 0.322 | 0.184 | 0.315 |

"Zero-shot (probe epoch 0)" is the model `YOLOEPETrainer.get_model` builds before any
step: the 5 prompts' text embeddings fused into the head. It goes through the same
`models/yoloe/predict.py` and the same scorer. At 1280 it scores **0.2616**, the same as
object-detection-eval's published zero-shot YOLOE row (0.261 val, which used the VLM
post-filters). The probe adds about 14 pt at 1280 and 12 pt at 640.

## Checklist

### 1. Format oracle: PASS (1.000)
Val GT → the YOLO txt labels Ultralytics trains on (`merged5/yolo/labels/valid`) → back to
pixels (`xywhn * [W,H,W,H]`) → `common/score.sh valid`: **mAP50:95 1.000, mAP50 1.000**,
1953/1953 boxes. Ultralytics does the letterbox inverse at predict time. Its own validator
agrees with our scorer: 0.390 vs 0.400 at 1280.
(`oracle.py`, `dumps/oracle_valid*.json`)

### 2. Train-set fit: train ≈ val, and that is expected here
The selected checkpoint was run on 60 evenly spaced train images with the unchanged
`predict.py` code: **0.415 train vs 0.400 val** at 1280, and **0.322 vs 0.310** at 640.
Zero-shot on the same 60 images is 0.275 and 0.184, so the probe does fit its training data
(+14 pt). It cannot overfit, for two reasons. It has 11,550 parameters. And the box geometry
the metric scores is frozen. A pipeline bug would show up as no gain over zero-shot, or as
a fit that does not track the loss. Neither happens here: cls_loss falls from 1.38 to 0.71,
and box_loss stays flat at about 1.53, which is correct because the box head is frozen.
Items 1, 3 and 4 independently rule out the pipeline. So train ≈ val here comes from the
probe's capacity, not from a bug.

### 3. Visuals: no geometry bug
`val_peft1280_{0,1,2}.png`, `train_peft1280_{0,1}.png`, `val_peft640_0.png`. GT is thin
lime. Predictions with score ≥0.3 are thick, coloured by class. Boxes sit on the right
objects with no offset, scale or x/y swap. The visible errors are:
- No rim prediction in any of the images. The GT rim is a small box on the hoop.
- Player and referee boxes are slightly off GT extents, which costs mAP at high IoU.
- An occasional class swap (one referee labelled player 0.66).
- A ball false positive on a spectator's head, and duplicate number boxes.

### 4. Code review: correct
- **Class-embedding init: from our 5 text prompts, not random.** `train.py` builds
  `YOLOE("yoloe-26x.yaml").load("yoloe-26x-seg.pt")`, so `Model.ckpt` is set and the trainer
  receives `weights=self.model`. `YOLOEPETrainer.get_model` (ultralytics
  `models/yolo/yoloe/train.py:115-156`) then runs `get_text_pe(names)` with
  `text_model: mobileclip2:b`, which it reads from `yoloe-26.yaml`. That is the correct
  encoder, not the `mobileclip:blt` default. It then calls `set_classes` and
  `head.fuse(pe)`, which folds the text embeddings, the contrastive BN and the logit scale
  into each class branch's last 1x1 conv (`cv3.i.2`, `one2one_cv3.i.2`).
  I rebuilt this init with the trainer's own `get_model` (`audit_init.py`) and compared it
  with best.pt. Per-class row cosine between the probed weights and the text init is
  0.40–0.97 (1280) and 0.32–0.94 (640). A random 1x1 conv against the same init gives
  −0.07 to 0.08. The init model reproduces the zero-shot score exactly (0.2616 vs 0.261).
- **Trainable layers: exactly right.** Diffing the init against best.pt, **exactly 12
  tensors changed** in each arm: the weight and bias of `model.23.cv3.{0,1,2}.2` and of
  `model.23.one2one_cv3.{0,1,2}.2`. Every other tensor is bit-identical, including the box
  branches `cv2`/`one2one_cv2`, the DFL, and all BN running stats. The trainer puts frozen BN
  in eval mode (`trainer.py:751`). 6 × (384·5 + 5) = 11,550, which matches the logged
  `trainable_params`.
  The freeze list in `train.py` is equivalent to the current upstream docs' "Linear Probing"
  list (raw `docs/en/models/yoloe.md`). The docs freeze `{head}.{name}.{i}.{0,1}` for every
  child whose name contains `cv3`, which covers `one2one_cv3`, and freeze every other head
  child whole.
  Weight change is large: relative norm change 0.75–1.76, with Adam at lr 1e-2. Bias change
  is small, ≤0.05 absolute on a bias of about −8.
- **Predict uses the probed embeddings.** `YOLO(best.pt)` loads a `YOLOEModel` with
  `is_fused=True`, names set to the 5 prompts, and no `lrpc`. Its `cv3.0.2.weight` differs
  from the text init (max abs 0.83) and matches best.pt. The leftover `model.pe` is
  ignored, because a fused head's contrastive branch is a pass-through. The predictions also
  score 0.400, not the init's 0.262.
- **lr was not pathological.** The sweeps in `results/yoloe/sweeps/` compare lr 1e-3 (docs
  default; `optimizer=auto` would pick AdamW at 0.00111 for nc=5) with 1e-2. Both curves
  are smooth and monotone, with no spikes. Both plateau: 1e-2 by about epoch 20 (Ultralytics
  val 0.387 at ep 21 → 0.390 at ep 39), and 1e-3 at 0.371. The higher lr only reaches the
  plateau sooner. best.pt being epoch 39/36 means "flat to the end", not "still climbing".
  The changes from ep 30 to ep 40 are +0.001.
- Coordinates, NMS and max_det: Ultralytics native. End2end top-300 with conf 0.001 leaves
  171 boxes/img at 1280 and 239 at 640, against about 20 GT/img. The 300 cap is not hit
  after the conf filter. The class map is identity, and the scores are the detector's class
  scores.

### 5. The decisive diagnostic: the frozen box head bounds the probe
For each val GT box I took the best IoU of *any* predicted box, of any class, from the
probe's own dump. This is the proposal ceiling the classifier can re-rank but never
reshape.

| class | 1280: any box IoU≥.5 / ≥.75 | 640: ≥.5 / ≥.75 | full FT 1280: ≥.5 / ≥.75 |
|---|---|---|---|
| player | 1.00 / 0.91 | 0.99 / 0.86 | 1.00 / 0.95 |
| ball | 0.85 / 0.67 | 0.68 / 0.43 | 0.97 / 0.90 |
| referee | 0.99 / 0.79 | 1.00 / 0.79 | 1.00 / 0.94 |
| **rim** | **0.45 / 0.02** | **0.02 / 0.00** | 1.00 / 0.90 |
| **number** | 0.67 / 0.27 | **0.09 / 0.01** | 1.00 / 0.89 |

The pretrained YOLOE regresses hoop and backboard extents, not our tight rim box. At 640 it
barely resolves jersey numbers. No classifier change can fix that, which is why rim and
number AP stay at zero-shot levels and why mAP50:95 lags mAP50 (0.400 vs 0.677). The same
backbone with a trainable box head (`yoloe_full`) covers 100% of rims and numbers at
IoU≥0.5.

Outside reference: the upstream docs' linear-probe example is `epochs=80, patience=10`
with default optimizer settings, and says linear probing "trains only the classification
branch and freezes everything else". The docs and the YOLOE paper publish no linear-probe
accuracy to compare against. Our recipe differs from the docs in two ways: 40 epochs
instead of 80, and lr 1e-2 instead of about 1e-3. Our val curve is flat from about epoch
20, so 80 epochs would not change the result.

### 6. Verdict: REAL
No defect was found in encode/decode, init, freezing, lr or predict. The probe does what an
official YOLOE linear probe does. Its number is bounded by frozen box proposals that do not
match merged5's rim and number box conventions, and at 640 cannot resolve numbers at all.
No recipe change within the linear-probe definition would close this gap. Moving boxes
requires training the box branch, which is the `yoloe_full` and head-training arms, not a
probe. Nothing was re-predicted or retrained.

Suggested write-up wording: "The linear probe re-learns only class embeddings, initialised
from the zero-shot prompts, and lifts YOLOE from 0.26 to 0.40 val at 1280. It cannot
reshape boxes, and the pretrained detector does not produce rim-tight boxes (2% of rims
have any box at IoU≥0.75), so rim and number stay near zero-shot."

## Files
`audit_init.py` (rebuilds the epoch-0 probe through the trainer's own `get_model` and diffs it
against best.pt; output `init_vs_best.json`), `audit_predict.py` (runs `models/yoloe/predict.py`
functions on chosen images), `oracle.py`, `draw.py`, `dumps/` (oracle, zero-shot-init and
train-60 dumps with metrics), and the PNGs.
