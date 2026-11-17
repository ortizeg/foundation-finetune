# Audit: florence2 (`peft` test 0.499, `lora_all64` 0.492, `full` 0.655)

Date: 2026-11-17. Box: vast L40S (instance 61100791, label `ffm-florence2-qwen3vl-audit`,
shared sequentially with the qwen3vl audit). Checkpoints were pulled from
`ortizeg/ffm-florence2-{peft,lora_all64,full}`. All predictions went through the unmodified
`models/florence2/ff2.py` path (`load_ckpt` then `predict_split`). Scores come from
object-detection-eval's `score_vlm_metrics`, the same function `common/score.sh` uses.
No code in `models/florence2/` was changed.

## Verdict: REAL

The pipeline is correct. The format oracle reaches the format's ceiling, and train fit is far
above val for all three arms. Generation never truncates, boxes have no systematic offset or
scale error, and the confidence ranks better than random. The LoRA arms are weak because
they do not generalise on small objects, mostly the ball, with the DaViT frozen (the PRD's
`peft` definition). No wiring defect causes it. Test was not re-predicted.

## Key numbers

| Arm | Val mAP@50:95 (audit re-predict) | Train-60 mAP@50:95 | Train-60 AP50 | Val ball AP50 | Train-60 ball AP50 |
|---|---|---|---|---|---|
| `peft` | 0.513 (published 0.512) | **0.726** | 0.922 | 0.329 | 0.711 |
| `lora_all64` | 0.498 (published 0.503) | **0.878** | 0.972 | 0.348 | 0.899 |
| `full` | 0.672 (published 0.672) | **0.819** | 0.983 | 0.799 | 0.990 |

`lora_all64` re-predicts 0.005 below its published val. That is bf16/GPU nondeterminism
(L40S here, A6000 originally); the other two reproduce to within 0.001.

## Checklist

### 1. Format oracle: PASS
- merged5 val GT goes through `ff2.target_text`, then the real tokenizer, then `ff2.Decoder.boxes`,
  then pixels. It scores **0.958** mAP@50:95 with AP50 1.000 for every class. Test GT through
  the same numeric path scores 0.954.
- The ~4% shortfall is the 1000-bin quantisation on 1920 px. One bin is 1.9 px in x and
  1.1 px in y, which costs IoU on the smallest boxes (ball, number).
- Tokenisation: `player`, `ball`, `rim` and `number` are each one token, and `referee` is
  `ref`+`eree`. After a `<loc_N>` token they tokenise the same way in training and decoding.

### 2. Train-set fit (decisive): PASS
60 train images were sampled with `random.Random(0).sample` from the sorted train list and
predicted with the same code. Each arm fits its training data well above val: peft 0.726 vs
0.513, lora_all64 0.878 vs 0.498, full 0.819 vs 0.672.
- The ball is what separates the arms. The LoRA arms memorise the training balls (AP50 0.71 /
  0.90) but reach only 0.33 / 0.35 on val. Full reaches 0.99 on train and 0.80 on val.
- lora_all64 shows classic overfitting: the highest train fit, val no better than peft, and
  training loss falling to 0.54 vs 1.23 for peft.

### 3. Visual: PASS
`val_{0,1,2}_{peft,lora_all64,full}.png` (val images that contain a ball) and
`train_{0,1}_{arm}.png` are in this folder. GT is green. Predictions with confidence of at least
0.3 are coloured by class.
- Boxes sit tightly on players, referees, numbers and rims. They are not offset, scaled,
  x/y-swapped or on the wrong class.
- In val_0, an in-air ball over the crowd is missed by both peft and full.
- In val_1, peft misses the ball and the bottom-left referee. The ball box is found on the
  train image (train_0_peft).
- peft's confidences are low overall (median ~0.43), so several correct train boxes fall under
  the 0.3 drawing threshold. This only affects the drawing, not AP.

### 4. Code review: no defect
- **Coordinate path.** The processor resizes 1920x1080 to 768x768 with no padding and no crop,
  and this is checked on the box (`processor_size` {768, 768}). Florence's `<loc_N>` bins are
  relative to the image, so a non-aspect-preserving resize leaves relative coordinates the same
  in the 768² frame and in the original frame.
  - Encode is `int(v / W * 1000)` (Florence `BoxQuantizer` floor) against the original W/H.
    Decode is `(q + 0.5) * W / 1000` against the original W/H.
  - Matched pred/GT pairs (IoU ≥ 0.5, val) have a mean signed edge error under 0.5 px for every
    arm. Fitted scale is 0.999–1.0005 in x and y, so the mapping has no frame or scale bug.
- **Class mapping.** `CLASSES` index equals the merged5 id. The label is decoded by
  `tok.decode(...).strip().lower()`, then looked up in `NAME_TO_ID`.
- **Truncation.** `max_new_tokens=400`. Generations use 111 tokens on average and **at most 153**.
  **0 of 96 val and 0 of 60 train generations** lack an EOS. The longest training target is 130
  tokens, against the 1024 truncation limit. Boxes per image are 20.6–22.0 against GT
  20.3 (val) and 21.1 (test). The most in any image is 30, against a GT maximum of 25.
  Nothing is cut off.
- **Confidence.** Each box scores `exp(mean logp)` over its label and 4 loc tokens, from a
  teacher-forced pass. It does not scramble the ranking. Val mAP@50:95 for each confidence
  variant:

  | Arm | logprob (published) | constant 1.0 | random (3 seeds) | loc tokens only | label only | IoU-oracle (ceiling) |
  |---|---|---|---|---|---|---|
  | peft | 0.512 | 0.437 | 0.426–0.432 | 0.526 | 0.451 | 0.576 |
  | lora_all64 | 0.503 | 0.436 | 0.427–0.436 | 0.506 | 0.453 | 0.567 |
  | full | 0.672 | 0.620 | 0.619–0.623 | 0.677 | 0.644 | 0.727 |

  The published confidence adds 5–8 pt over constant or random. Even a perfect ranking would add
  only 5–6 pt, so ranking does not explain the gap to `full`. Scoring with loc tokens only would
  be +0.003 to +0.013. That is noise-level, and the published number is not changed.
- **NMS / top-k.** No NMS. The top 300 boxes by confidence are kept, and no image comes close to
  that.
- **Loss masking.** BART encoder-decoder: the `<OD>` prompt goes to the encoder, so no prompt
  tokens sit in the labels. Label pads are -100. `decoder_input_ids` come from
  `shift_tokens_right` with decoder_start 2. Generation emits `</s><s>…</s>`, which matches the
  teacher-forced re-score (`seq[:, :-1]` predicts `seq[:, 1:]`).
- **Trainable params.** Counted with `requires_grad` on the model as `train.build` constructs it:
  - `peft`: LoRA 4.72M (144 modules) + connector 2.20M = 6.92M.
  - `lora_all64`: LoRA 34.60M (192 modules) + connector 2.20M = 36.80M.
  - `full`: everything, including DaViT at 360.6M.

  These match meta.json. The weight change of each checkpoint against the base:
  - peft: all 144 LoRA-target language weights changed (relative delta mean 0.020, max 0.117),
    5 of 6 connector tensors changed (`visual_temporal_embed` is unused for single images), and
    DaViT is unchanged (0 of 400 tensors).
  - full: all 400 DaViT tensors changed (mean 0.0026, with the vision lr at 3e-6) and 514 of 515
    language tensors changed. The checkpoints contain trained weights.
- **lr and loss.** The logged lr follows warmup then cosine. Training loss falls steadily
  (peft 2.16 to 1.23, lora_all64 2.04 to 0.54, full 1.87 to 0.78).

### Were the peft / lora_all64 val curves still rising when stopped? No.
- **peft:** 0.448 (ep4), 0.464 (ep8), 0.501 (ep12), 0.509 (ep16), then 0.484–0.513 from ep 12 to
  34. It peaked at ep26 (0.513), and the next 4 evals (0.505, 0.511, 0.505, 0.508) triggered
  early stopping at ep34 out of 40. The lr was already in the cosine tail.
- **lora_all64:** it was at 0.498 by ep12 and stayed in 0.486–0.505 from ep12 to ep40. The
  "best at last epoch" (0.5054 at ep40) is +0.001 over ep32 and is noise; it is not a rising
  curve. It also ran its full 40 epochs, with the lr annealed to 0.
- Both plateaued long before stopping, and more epochs would not help: train fit is already
  high and the remaining error is generalisation.

### 5. Outside reference
- Public Florence-2 detection fine-tunes include the HF blog, Roboflow's notebook and maestro.
  They either fine-tune the whole model or put LoRA on modules that include the vision tower,
  with lr 1e-6 to 5e-6 for full and about 1e-4 to 5e-4 for LoRA, at 768², for about 10–50
  epochs. Our `full` recipe (lr 1.5e-5 language, 3e-6 DaViT, 768², ~16 epochs) is in that
  range and lands at 0.67/0.66. (This comparison is from memory of the public recipes; no web
  fetch was made in this audit.)
- Our `peft` arms freeze DaViT by the PRD's VLM `peft` definition ("vision tower frozen", the
  Q1 recipe). That is the one real difference from the references. The evidence points at it as
  the cause:
  - Ball recall@0.5 on val is 0.45 for both LoRA arms, vs 0.86 for full.
  - Median ball IoU is 0.82–0.84 vs 0.86.
  - Ball AP50 even with an ideal ranking is 0.455 vs 0.851.
- **Possible follow-up (not run).** A LoRA arm that also adapts DaViT (LoRA on DaViT
  `qkv`/`proj`/`fc` layers) would test the frozen-backbone diagnosis directly. It is a different
  arm definition from the PRD's `peft`, not a fix, so it is not proposed as a replacement for
  the published number.

### 6. Verdict
**REAL.** `peft` 0.499 and `lora_all64` 0.492 test are what language-side adaptation with a
frozen DaViT can do on this set. `full` 0.655 stands. The published numbers need no change,
and test was not re-predicted. The write-up in `docs/plans/florence2.md` is confirmed
("frozen DaViT is the bottleneck, above all for the ball"). The new supporting evidence is that
the LoRA arms fit training balls (AP50 0.71/0.90) but do not generalise them (0.33/0.35).

## Cost
The shared L40S box ran 1.28 h at $0.477/h, $0.61 total for both audits. About 0.3 h (≈$0.15)
of that was florence2.

## Artifacts
- `AUDIT.md`, plus PNGs `val_{0,1,2}_{peft,lora_all64,full}.png` and `train_{0,1}_{arm}.png`.
- `scores.json`: oracle, val, train60, and the alternative-confidence scores.
- `audit_box.json`: truncation stats, trainable groups and weight deltas.
- `train60.txt`: the 60 train file names used.
