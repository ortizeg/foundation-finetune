# smolvlm2 audit

**Verdict: REAL.** The weak result comes from the model and recipe, not from a pipeline bug. The
encode/decode path is exact (oracle 0.964). The image reaches the model and the weights moved.
But the selected checkpoints fit their **own training images** only marginally (train mAP@50:95
0.008 / 0.016). The model never learned to localise, even on data it saw 8 times. There is a
secondary RECIPE caveat (see 5), but no evidence that any recipe within this budget would rescue it.

All audit compute ran locally (Apple MPS, bf16) with `audit_smol.py`, which reuses
`models/smolvlm2/smol_common.py` unchanged. Checkpoints were pulled from `ortizeg/ffm-smolvlm2-{peft,full}`
(the peft adapter is byte-identical to the one in round 1). Numerics differ from the box: the peft
adapter sits on a bf16 base instead of an NF4 base, the full arm runs in bf16 instead of fp32, and
there is no autocast. **vast spend: $0.** Launching a box was blocked by the permission
classifier, so I didn't need one.

## 1. Format oracle: PASS
merged5 GT → `make_target` (the exact training string) → `parse_boxes` → the `generate_dets` pixel
mapping → `score.sh`:
- val: **mAP@50:95 0.9643**, AP50 1.000 (1953/1953 boxes round-trip). Files: `oracle_valid*.json`
- train (first 60): 0.9626 through `score_vlm_metrics` with the filtered train GT

## 2. Train-set fit (decisive): the model does not fit train
The selected checkpoint ran on the first 60 train images with the same `predict_split` and
`generate_dets`, scored by `score_vlm_metrics` against merged5 train GT filtered to those 60 images
(1198 GT boxes):

| Arm | Train60 mAP@50:95 | Train60 AP50 | Val mAP@50:95 (round 1) | Val AP50 |
|---|---|---|---|---|
| peft | **0.0078** | 0.0225 | 0.0012 | 0.0053 |
| full | **0.0163** | 0.0331 | 0.0009 | 0.0032 |

Train is a few times val but still near zero. A correctly wired fine-tune at this train-loss
level does not memorise boxes either.

Teacher-forced NLL per answer token (peft, 16 train vs 16 val images, `tfloss_peft.json`):
- coordinate digit tokens: **train 1.54 vs val 1.65 nats** (uniform over 10 digits is 2.30)
- format/label tokens: 0.008 vs 0.011 (the format is learned completely)

So the coordinates are barely better than a positional prior, on train as well as val. This
matches the final train loss of about 0.45/token: roughly 40% of answer tokens are digits, and
each costs about 1.5 nats.

Image ablation (`ablate_peft.json`, 8 train images, the same targets with another frame's image):
digit NLL 1.54 (matched) vs 1.69 (swapped). The image is wired in and used, but only weakly.

## 3. Visual (`val_peft_0..2.png`, `val_full_0.png`, `train_peft_0..1.png`; white = GT, colour = pred ≥0.3)
Boxes have the right sizes, counts and classes, and they sit in plausible regions of the court.
A few land roughly on targets (sideline referees, the rim). Most do not follow the players, and
this holds **on train images too**. There is no consistent offset, scale error, x/y swap or w/h
swap: the errors are scattered, not systematic.

## 4. Code review of the coordinate path: no defect found
- **Processor:** `do_image_splitting=True`, longest_edge 1536, 384 tiles. A 1920x1080 frame becomes
  12 tiles plus a global view (13 x 81 = 1053 image tokens), with the resize stretched to a
  1536x1152 grid. Targets are normalised to the **original** frame (`bbox_1000 = px / W|H * 1000`),
  and decode multiplies by the original `im.size`. Both use the full-frame frame of reference, so
  the convention matches. The tiling does not change what the coordinates mean, only how hard
  they are to read off the tokens. Every image is 1920x1080.
- **Label masking:** I decoded the supervised tokens. They are exactly `' [{"label"...]}<end_of_utterance>\n'`,
  and the prompt ends at `Assistant:`. The prompt and image tokens are masked, and so is the padding.
- **Class map:** ids follow `CLASSES` order, which equals the eval order. The oracle confirms it.
- **Truncation:** 0 of 96 val generations are unterminated (max 1271 chars against 1024 tokens).
  Output averages 21.7 boxes/img (peft) and 21.5 (full), against 20.3 GT. No NMS. The top-300 cap
  never binds.
- **Mode collapse:** none. Generations are 96/96 unique on val and 60/60 on train, and the
  boxes differ per image.
- **Confidence:** exp(mean token log-prob) over each box's span. This is fine, and it only matters
  for ranking.
- **Trainable params:** 27.5M (peft) and 1.834B (full) per the train-time log. Weights actually
  moved: the peft connector changed by 14.7% relative norm, and lora_B norms are 0.41-0.54 (not
  zero-init). The full arm's connector changed by 1.3%, but a text q_proj changed by only
  **0.18%** (lr 1e-5, wd 0.1).
- **lr/loss:** a per-step cosine is applied. Train loss went 0.70 → 0.44 (peft, ep 9) and was
  still falling when the run was stopped manually.

## 5. Outside reference
SmolVLM/SmolVLM2 has no grounding or box pretraining. HF's published SmolVLM fine-tune recipes
cover VQA/captioning/OCR, not detection, and I know of no published SmolVLM detection fine-tune
reaching useful mAP. (This is from memory: I did no web check because the box/network step was
restricted.) Models that do fine-tune well to detection on small sets (PaliGemma, Florence-2,
Qwen-VL) ship with location tokens or grounding pretraining. Against them, our recipe is not
obviously mis-set for the peft arm (lr 2e-4, r=16, 8 epochs). The `full` arm's lr 1e-5 is low:
the text weights barely moved.

## 6. Verdict: REAL (with a RECIPE caveat, not run)
The pipeline is correct (oracle 0.964, masking verified, no collapse, no truncation, the image is
used). The model fails to fit even its training images (train 0.008/0.016 vs val 0.001), and
coordinate-token NLL is nearly the same on train and val. That is a capacity/prior problem,
not wiring.

Caveat: both arms were stopped at epoch 8 while train loss was still falling, and the full arm
barely moved its weights. If anyone wants one more try: run the `full` arm with lr 1e-4 (or peft
with LoRA r=64 plus SigLIP unfrozen) for 20+ epochs. Its success check is train-fit mAP > 0.3
before any val claim. I did **not** run it (no GPU box). I don't expect it to close the gap to
the other rows, given the weak image dependence (Δ 0.15 nats in the swap test). Test numbers are
unchanged: peft 0.0003, full 0.0002.
