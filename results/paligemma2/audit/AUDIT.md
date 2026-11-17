# Audit: `paligemma2` (PaliGemma 2 3B, 448 px)

Reported: `peft` val 0.293 / test 0.278, `full` val 0.268 / test 0.265 mAP@50:95.
AP50 is about 0.57, and ball AP50 is about 0.21.

## Verdict: RECIPE (no pipeline bug found)

TRAIN_FIT_PLACEHOLDER

## 1. Format oracle

Merged5 val GT goes through `pg_common.encode_suffix`, then the real PaliGemma (Gemma)
tokenizer, then `convert_ids_to_tokens`, then `pg_common.parse_tokens` with the predict-time
pixel mapping (`x*W`, `y*H` on the original 1920x1080). Scored with object-detection-eval's
scorer (`common/score.sh`):

**mAP@50:95 0.961, AP50 1.000.** This matches the claimed ceiling, so the encode/decode path
is exact up to 1024-bin quantisation. The dump is `oracle_valid.json`.

Tokenisation of one object: `<locY1> <locX1> <locY2> <locX2> ▁player ▁; ▁` (7 tokens). The
longest val target is 160 tokens with EOS (23 objects).

## 2. Train-set fit

See the verdict section. Script: a local MPS run (`trainfit_local.py` in the session
scratchpad) that uses `predict.predict_records` unchanged on 60 random train images
(seed 0, no augmentation), plus the teacher-forced loss per suffix token. The vast box was
not rented: the auto-mode permission classifier denied `vast/launch.sh`, so $0 was spent.

## 3. Visual (`val_peft_{0,1,2}.png`)

White is GT. Coloured boxes are predictions, all of them drawn: only 4.6% of predicted
boxes score ≥0.3, because confidence is exp(mean log-prob over 4 loc tokens plus label)
with median 0.21, so a 0.3 cut would hide almost everything. Boxes are on the right
objects with the right classes. There is no offset, scale error or x/y swap. Failures
are recall (a referee at the top centre and a cut-off player at the left edge are missed),
plus one false-positive referee by the stanchion and a ball box on a crowd face. Rims are
predicted slightly left of the GT and tighter (the GT rim box sometimes includes the net).

Matched-box statistics over all of val (greedy IoU>0.3, same class, `peft`):

| class | recall@0.3 | mean IoU | mean dx | mean dy | median w ratio | median h ratio | GT w×h (px) |
|---|---|---|---|---|---|---|---|
| player | 0.92 | 0.79 | -0.2 | -0.6 | 1.00 | 1.01 | 110×240 |
| ball | 0.32 | 0.57 | -3.3 | +0.6 | 1.01 | 1.02 | 34×35 |
| referee | 0.78 | 0.82 | -1.0 | +0.7 | 1.03 | 0.99 | 84×238 |
| rim | 0.90 | 0.65 | -6.6 | -0.7 | 1.04 | 1.04 | 64×22 |
| number | 0.71 | 0.58 | +0.2 | -0.6 | 0.98 | 1.01 | 20×26 |

There is no systematic bias in either axis, and the scales are about 1.00, so the coordinate
path is correct. The weak classes are the tiny ones. After the 1920x1080 → 448x448
squash, a ball is about 8×15 px and a number is about 5×11 px. Ball: 94 balls are
predicted against 97 GT, but only 31 land on the ball. The model always emits "one ball",
often in the wrong place. The `full` arm shows the same pattern.

## 4. Code review of the coordinate path and training

- **Resize:** `PaliGemmaProcessor` squashes to 448×448 with no aspect preservation, no
  tiling and no crop. Targets are normalised by the (possibly cropped) image's own W/H
  before the squash, so target and input agree. Crop augmentation also uses that crop's
  W/H (sub-pixel `int()` rounding of the crop origin, which is negligible).
- **Loc convention:** y1 x1 y2 x2, 1024 bins, encode `floor(c*1024)`, decode the bin
  centre. This matches big_vision.
- **Decode:** `x*im.width` and `y*im.height` on the original PIL image, with separate
  x and y scales. Correct (dx and dy are about 0 in the table above).
- **Target string:** prefix `<image>detect player ; ball ; referee ; rim ; number` (the
  processor adds `<bos>` and `\n`). The suffix is `<loc×4> label` joined by ` ; ` plus
  `<eos>`. This is the big_vision/HF format.
- **Loss masking:** checked with the real processor at the pinned 4.51.3. Labels are
  -100 over the image tokens, the prefix and the `\n`. Supervision starts at the first loc
  token and ends with `<eos>`. Padding is on the **left** and is masked; RoPE is relative,
  so the left-pad position shift is harmless.
- **Class mapping:** `CLASSES` order equals merged5 ids 0–4. Labels outside the list are
  dropped.
- **Generation length:** `MAX_NEW=320` against a 160-token longest target. Predictions are
  at most 23 boxes per image (GT at most 23), with a mean of 19.2 vs 20.3. **No truncation.**
- **Trainable params:** `peft` has 9,046,272. That equals LoRA r16 on q,k,v,o in 26
  Gemma-2 layers (6.39M) plus the projector (2.66M), so the regex matched every intended
  module. `full` has 2.62B (LM plus projector; SigLIP frozen).
- **lr and loss:** the logs show warmup and cosine as configured. Train loss per token
  falls 2.36→1.55 (`peft`) and 2.42→1.43 (`full`), and val mAP climbs monotonically to
  ep 13–14. Neither arm has plateaued: `full` loss was still falling at ep 15.
- **Confidence:** exp(mean log-prob of loc+label tokens). There is no low-score tail
  (greedy decoding stops at about 19 boxes).

## 5. Outside reference

The PaliGemma 2 paper (arXiv 2412.03555, App. C, Tab. 11) gives COCO mAP for the 3B model:
**38.5 at 448 → 42.3 at 896** ("performance strongly depends on resolution"). DocLayNet
goes 62.5 → 66.1. Their detection recipe differs from ours in four ways:
1. pix2seq-style **noise boxes** padding the target to max length, with `<noise>` as the
   class. At inference the class-token likelihood is the score. This gives the
   low-confidence tail that mAP rewards.
2. **Random object order** (ours is fixed: class, then raster).
3. **50 epochs** (ours is 15, with val still rising).
4. **896 px** for the best numbers.

Even with that recipe, the paper says detection is a weak spot for generalist VLMs. On
COCO, 448 px gives about 38 mAP; specialist detectors get 50+.

## 6. Verdict and proposed change

RECIPE_PLACEHOLDER

## Cost

$0. No vast box was rented; the launch was blocked by the permission classifier. The
train-fit check ran locally on Apple-silicon MPS.
