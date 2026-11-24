# PaliGemma 2 (3B, 448 px): fine-tuning results

**Status: done (seed 0).** The HF gate opened at about 00:32 EST on 2026-11-17. Both arms are
trained and selected on val. Test was predicted once per arm, and both arms are pushed to
private HF repos. T4 latency is measured. Both boxes are destroyed (confirmed with
`vastai show instances`).

## Results (merged5, scored locally with `common/score.sh`, the published scorer)

| Row | Split | mAP@50:95 | AP50 | AP50 player | ball | referee | rim | number |
|---|---|---|---|---|---|---|---|---|
| zero-shot `mix-448` | val | 0.008 | 0.018 | 0.037 | 0.053 | 0.000 | 0.000 | 0.000 |
| **`peft`** (ep 13 of 15) | val | **0.293** | 0.588 | 0.896 | 0.199 | 0.758 | 0.746 | 0.343 |
| **`peft`** | test | **0.278** | 0.564 | 0.864 | 0.209 | 0.731 | 0.674 | 0.343 |
| `full` (ep 14 of 15) | val | 0.268 | 0.575 | 0.877 | 0.206 | 0.738 | 0.722 | 0.333 |
| `full` | test | 0.265 | 0.545 | 0.870 | 0.214 | 0.793 | 0.602 | 0.243 |

For reference, on test: the fine-tuned top tier is about 0.67–0.70 and the weakest
fine-tuned medium detector is 0.581. LLMDet-large, the best open-weights zero-shot row,
is 0.388. Fine-tuned PaliGemma 2 at 448 px is far below all of these. The test set has 94
images from 3 clips, so the gap between the two arms (0.278 vs 0.265) is well inside
noise. Only seed 0 was run.

Why it is weak:
1. **Resolution.** The 1920x1080 frame is squashed to 448x448 without keeping the
   aspect ratio. Ball AP50 is about 0.2 and number AP50 is about 0.3. Player AP50 is about
   0.88 and is fine.
2. **Localisation.** AP50 is about 0.57, but mAP@50:95 is only about 0.28, so the boxes
   are found but placed loosely. The 1024-bin format alone caps val at 0.961
   mAP@50:95, so most of the loss comes from the model, not from quantisation.
3. **No low-confidence tail.** Greedy generation emits about 19 boxes per image (GT has
   about 20). There is no tail of extra low-score boxes, which mAP rewards; detectors keep
   up to 300 boxes per image. The confidence is real: exp(mean log-prob) of each box's
   tokens.
4. **Zero-shot `mix-448`** with the multi-class `detect a ; b ; ...` prompt emits only
   about 2 boxes per image, all player or ball. It is effectively non-functional for this
   task. This zero-shot row is new; object-detection-eval had no PaliGemma row. It was run
   on val only, with no test leak.

## Model and size

`google/paligemma2-3b-pt-448`: SigLIP-So400m plus Gemma-2 2B, 448 px, 1024 image tokens,
3.04B params. The `pt` checkpoint is the recommended one for fine-tuning. 896 px would
help small objects, but it means 4x the tokens and is outside the budget for two arms.

## Format

- Prefix: `<image>detect player ; ball ; referee ; rim ; number`. The processor expands
  the image tokens and adds `<bos>` and `\n`.
- Suffix: `<locY1><locX1><locY2><locX2> label` joined by ` ; `, then `<eos>`. Encoding is
  `floor(c*1024)` clipped to 1023, and decoding takes the bin centre. Objects are sorted by
  class, then by (y1, x1). Labels mask the prompt and cover only the suffix (checked).
- Confidence: exp(mean log-prob) of the 4 loc tokens plus the label tokens of each box,
  computed from greedy `out.scores`.

## Arms

| Arm | Trainable | Frozen | Trainable / total | Precision | lr |
|---|---|---|---|---|---|
| `peft` | LoRA r16/a32/d0.05 on Gemma-2 q,k,v,o + multi-modal projector (Q1: connector unfrozen) | SigLIP, rest of Gemma | 9.05M / 3.04B (0.30%) | bf16 base, fp32 adapters | 2e-4, wd 0 |
| `full` | full Gemma-2 LM + projector | SigLIP (by design, not memory) | 2.62B / 3.03B (86%) | fp32 master + bf16 autocast, AdamW | 1e-5, wd 0.05 |

Settings shared by both arms:
- Batch 4 with 2-step gradient accumulation (effective 8), cosine schedule with 5% warmup,
  gradient clip 1.0, gradient checkpointing, eager attention in training.
- 15 epochs.
- Val greedy-decoded each epoch from epoch 3. Selection uses the pycocotools val
  mAP@50:95 (monitoring only); the reported numbers come from `score.sh`.
- Augmentation: hflip p=0.5, and a zoom-in crop (60–100% of the frame) p=0.5.
- Seed 0.

Neither arm early-stopped. Both were still around their peak at epochs 13–15. `peft` val
was 0.293 at epoch 13, 0.293 at epoch 14 and 0.290 at epoch 15. `full` was 0.266 at epoch
14. Per-epoch history is in `results/paligemma2/<arm>/history.json`.

Artifacts:
- `results/paligemma2/{peft,full}/{valid,test}.json`, `{valid,test}_metrics.json`,
  `meta.json`, `train.log`, `history.json`
- `results/paligemma2/zeroshot_mix448/`
- Private HF repos: `ortizeg/ffm-paligemma2-peft` (LoRA adapter + projector) and
  `ortizeg/ffm-paligemma2-full` (12 GB fp32). `push_hf.py` asserts each repo is private.

## Cost

| Box | Time | $/h | $ |
|---|---|---|---|
| A100 SXM4 80GB `ffm-paligemma2` (61024066) | 00:33–02:34, 2.0 h | 1.233 | ~2.49 |
| T4 `ffm-paligemma2-t4` (61031257) | 01:46–03:28, 1.7 h | 0.152 | ~0.26 |
| **Total** | | | **~$2.75** (cap $12) |

## Latency

`results/paligemma2/latency_t4.json` contains the `peft` arm only, with the LoRA merged.
It ran on a Tesla T4 in fp16, native PyTorch, batch 1, conf 0.25, from PIL in to boxes out,
with greedy decoding included in the timed path.
- **Median 9,925 ms per frame, p90 11,432 ms** (run 2).
- Run 1 had a median of 10,401 ms. The two runs agree within 10%.
- Almost all of the time is autoregressive decoding: about 19 boxes x about 8 tokens, so
  about 160 tokens per frame at about 60 ms per token on a T4.
- This is about 3 orders of magnitude slower than the detectors.
- `full` was not timed. It has the same architecture and token count, so it should have
  the same latency.

## Deviations from the PRD / brief

- One A100 instead of an A6000 plus an A100. The arms ran **sequentially**: the LoRA arm
  peaked at about 60 GB (eager attention, 257k-vocab logits, batch 4), so the `full` arm
  OOMed when started next to it.
- The `peft` arm also trains the projector (2.4M params), following the Q1 recipe ("connector
  unfrozen").
- No score threshold and no extra boxes beyond what greedy decoding emits. Generative
  output gives no 300-box tail, which caps mAP relative to the detectors.
- The T4 box was rented while the `full` arm was still training, to save wall time. It
  timed `peft`, the better arm on val, which was already selected by then.
- Training used eager attention (HF's recommendation for Gemma-2 softcapping). Inference
  used the default sdpa. The val difference was small: `full` 0.2655 in the training loop
  vs 0.2684 from `predict.py`; `peft` was identical.

## Problems hit and fixes

- **HF gate:** 403 until about 00:32. Everything was built and checked offline against
  `hf-internal-testing/tiny-random-PaliGemmaForConditionalGeneration` in the meantime.
- `compute_transition_scores` fails on `PaliGemmaConfig` (no `vocab_size`). Log-probs are
  computed from `out.scores` instead.
- `convert_ids_to_tokens` returns `None` for ids past the tokenizer vocabulary. These are
  mapped to `""`.
- An unpinned `pip install transformers peft accelerate` upgraded torch to 2.15. That
  broke the transformers imports (torchvision mismatch). `setup_box.sh` now pins torch
  2.5.1 cu124, transformers 4.51.3, peft 0.15.2 and accelerate 1.6.0.
- The `full` arm OOMed when run concurrently with `peft`, so it was rerun alone with
  `expandable_segments`.

## Offline validation

- **Quantisation ceiling:** encoding the merged5 val ground truth to loc tokens,
  tokenising, parsing it back and scoring gives mAP@50:95 0.961, AP50 1.000.
- **Smoke run:** 20 LoRA steps reached val 0.102 mAP@50:95 on the scorer, which confirmed
  the format end to end before the long runs.

## Files

`models/paligemma2/`: `pg_common.py` (format, parsing and confidence; no torch),
`train.py`, `predict.py`, `latency.py`, `push_hf.py`, `setup_box.sh`, `UPSTREAM`.

## Open issues

- Only seed 0. The SmolVLM2 precedent shows large variance between seeds.
- Possible upgrades: 896 px, tiled inference, or sampling or beam search to get a
  low-confidence tail. Any of these could raise mAP, but none is in the protocol tonight.

## 896 px result (val only)

`peft_896` (google/paligemma2-3b-pt-896, same LoRA+projector recipe, bs 2 x accum 4, 15 epochs, selected epoch 13): **val mAP@50:95 0.4465** (mAP@50 0.800) vs **0.293** for `peft` at 448, +15.4 pt. Resolution was the main limiter, which confirms the RECIPE verdict. Test was not predicted (needs approval). Cost: 3.45 box-h A100, about $3.83. Checkpoint: private `ortizeg/ffm-paligemma2-peft_896`. Files: `results/paligemma2/peft_896/`.

## 896 px test result (user-approved)

Test predicted once from the selected `peft_896` checkpoint (epoch 13, private
`ortizeg/ffm-paligemma2-peft_896`) with the unchanged `predict.py` settings. Valid was
re-predicted first and reproduced **0.4465** exactly. **Test mAP@50:95 0.4321**
(mAP@50 0.773, mAP@75 0.390; AP50 player 0.918, ball 0.489, referee 0.866, rim 0.979,
number 0.616) vs **0.278** for `peft` at 448, +15.4 pt. Test was predicted after a
user-approved RECIPE change found in the audit; selection on val only. Cost about $0.6
(A100 40GB, ~1.1 box-h, mostly a slow HF download). T4 latency at 896 was measured later: median 10.5 s/image
(see "T4 latency at 896" below).

## T4 latency at 896

`results/paligemma2/latency_t4_896.json`, `peft_896` (epoch 13, private
`ortizeg/ffm-paligemma2-peft_896`). Same protocol as the 448 measurement, with the same
script (`models/paligemma2/latency.py`) and the same pins (torch 2.5.1+cu124,
transformers 4.51.3, peft 0.15.2). That means Tesla T4, fp16, LoRA merged, sdpa, batch 1,
conf 0.25, greedy decoding with max_new_tokens 320, PIL in to boxes out, and the full 94
test images x 3 passes x 2 runs after a warmup of 10. Only the checkpoint and resolution
change (896x896, 4096 image tokens).
- **Median 10,539 ms per frame, p90 11,469 ms** (run 2). Run 1 had a median of 10,532 ms,
  so the two runs agree within 0.1%.
- Compared with `peft` at 448 (median 9,925 ms, p90 11,432 ms), the median is only **+6%**.
  Autoregressive decoding (~160 tokens) dominates, so 4x the image tokens adds only
  prefill time. The +15.4 pt test mAP at 896 costs almost no extra latency.
- No reduced subset was needed (unlike Qwen3-VL). The box was vast 61387276 (T4,
  $0.21/h), 2.3 box-h, about $0.48, and it is destroyed.
- `latency.py` gained `--limit/--warmup/--passes/--runs` flags, and the model name now
  comes from `--model-id`. Defaults are unchanged; this run used the defaults.
