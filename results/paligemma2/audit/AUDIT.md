# Audit: `paligemma2` (PaliGemma 2 3B, 448 px)

Reported: `peft` val 0.293 / test 0.278, `full` val 0.268 / test 0.265 mAP@50:95.
AP50 is about 0.57, and ball AP50 is about 0.21.

## Verdict: RECIPE (no pipeline bug), confirmed by train-fit (train60 0.518 vs val 0.293)

Train-fit (item 2) has now run and **confirms** the pipeline: `peft` train60 0.518 vs val 0.293. Earlier note: The vast
launch was denied by the session's permission classifier. A local Apple-MPS fallback
thrashed swap (23 of 24 GB used; another 9.5 GB python process was resident), never got
past the first batch, and was killed. Every check that can run without a GPU says the
pipeline is correct:
- The format oracle scores 0.961.
- The matched-box bias is about 0 px in both axes, with scales of about 1.00.
- Prefix masking was verified with the real processor.
- There is no generation truncation.
- The trainable-param count matches LoRA on all 26 layers.

The weakness concentrates on tiny objects (ball and number), which fits a resolution
limit, not a wiring bug.

To finish item 2, run `audit_box.py` (in this folder) on a 24 GB GPU, for example an
RTX 4090 at about $0.37/h for about 20 min:

```
vast/launch.sh ffm-paligemma2-audit 'gpu_name=RTX_4090 num_gpus=1'
# then on the box:
bash /workspace/ffm/models/paligemma2/setup_box.sh
python audit_box.py peft full
```

Copy `audit_box.py` up first. It predicts 60 seeded-random train images plus full val
with the unchanged `predict.predict_records`, and prints the teacher-forced loss per
token for each split. Score the train dump with `score_vlm_metrics` against the train
GT filtered to the subset. **Expectation if the wiring is correct:** train60 mAP clearly
above val (about 0.29), and teacher-forced train loss below val loss. If train ≈ val ≈
0.29, revisit the verdict. The 15-epoch train loss is still about 1.5/token under
augmentation, so the model is not memorising, and a small train/val gap would also point
at under-training, not a bug.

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

**Done (RTX 4090, 2026-11-17).** `peft`, 60 seeded train images, unchanged `predict_records`: **train60 mAP@50:95 0.518, AP50 0.799, AP75 0.556** (`score_train60.py`, matching the box's own coco_map), vs **val 0.293, AP50 0.574**. Per-class train AP50: player 0.97, ball 0.42, referee 0.98, rim 0.98, number 0.65. Train is well above val, so the model fits its own data and the pipeline is wired correctly. Ball stays weak even on train, which fits a 448 px resolution limit. Not completed: the `full` arm and the val teacher-forced loss. The first run OOM'd casting full-vocab logits to fp32; the script now uses bs 1 and upcasts only supervised positions. The rerun was stopped when the box was destroyed. Teacher-forced train loss/token was 2.82 (augmentation-free, `model.eval()`). It is not directly comparable to the 1.55 training-log value, and no val counterpart exists. Dumps are in `train60/`.

_Earlier attempt:_ 
**Not completed.** See the verdict section. Attempted with a local MPS run (`trainfit_local.py` in the session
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

**RECIPE**, confirmed by train-fit (train60 0.518 ≫ val 0.293). There is no defect in
encode/decode, masking, class mapping or truncation. The recipe is under-powered
compared with the published PaliGemma 2 detection transfer in ways that hit exactly our
weak spots:

1. **896 px (`google/paligemma2-3b-pt-896`).** This is the single highest-value change.
   Ball and number shrink to a few pixels at 448, and the paper gains about 4 COCO mAP at
   896 even though COCO objects are larger than ours. Cost: 4× image tokens (4096). LoRA
   at bs 2 × accum 4 on an A100 80 GB is about 4× the 0.84 h `peft` run, so about 3.5 h,
   about $4.5. One `peft` val run is above this audit's $4 cap and needs lead approval.
2. **Cheaper, same 448 checkpoint:** use the class-token likelihood for confidence plus
   a low-score tail (pix2seq noise-box training, or simply beam/sampled re-decodes merged
   with NMS). This addresses the missing tail that mAP@50:95 rewards.
3. Train longer (30–50 epochs): val was still rising at ep 13–15 and `full` loss was
   still falling.

The test numbers stand (no bug, so no re-predict).

## Cost

About $0.25: the RTX 4090 audit box (61107949, $0.36/h, about 40 min) is destroyed. Earlier: No vast box was rented; the launch was blocked by the permission classifier. The
train-fit check ran locally on Apple-silicon MPS.

## 896 px result (val only)

`peft_896` (google/paligemma2-3b-pt-896, same LoRA+projector recipe, bs 2 x accum 4, 15 epochs, selected epoch 13): **val mAP@50:95 0.4465** (mAP@50 0.800) vs **0.293** for `peft` at 448, +15.4 pt. Resolution was the main limiter, which confirms the RECIPE verdict. Test was not predicted (needs approval). Cost: 3.45 box-h A100, about $3.83. Checkpoint: private `ortizeg/ffm-paligemma2-peft_896`. Files: `results/paligemma2/peft_896/`.

**Test (user-approved, predicted once):** valid re-predict reproduced 0.4465 exactly; **test mAP@50:95 0.4321** (mAP@50 0.773) vs **0.278** for `peft` at 448 (+15.4 pt, same gap as on val). Test predicted after a user-approved RECIPE change found in this audit; selection on val only. Files: `results/paligemma2/peft_896/test{,_metrics}.json`, `valid_repro{,_metrics}.json`. T4 latency at 896 not measured (follow-up).
