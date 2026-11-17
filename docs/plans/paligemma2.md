# PaliGemma 2 (3B, 448 px): fine-tuning plan and status

**Status: blocked: HF gate.** `google/paligemma2-3b-pt-448` and `google/paligemma2-3b-mix-448`
both return HTTP 403 for the account's HF token (the Gemma license has not been
accepted on the Hub). Checked at 00:20 and 00:31 EST on 2026-11-17 (see "Gate checks" below). No GPU was rented and **$0
was spent**. All code is written and its format logic tested offline, so the run is a
launch-and-go once the gate opens.

## Model and size

- `google/paligemma2-3b-pt-448`: SigLIP-So400m (~0.4B) + Gemma-2 2B LM (~2.6B), 448 px
  input, 1024 image tokens. The `pt` (pretrained) checkpoint is the one Google recommends
  for fine-tuning; `-mix-448` is the fallback and the zero-shot reference.
- 3B/448 is the brief's choice. 896 px exists (`-pt-896`) and would help small objects,
  but it means 4096 image tokens and 4x the cost. Out of the $12 budget for two arms.
- **No zero-shot row exists in object-detection-eval** for PaliGemma. The plan adds one:
  `predict.py --model-id google/paligemma2-3b-mix-448 --split valid` with the same
  prompt, scored with `common/score.sh` (val only, so no test leak).

## Small-object caveat (record in the report)

PaliGemma resizes the 1920x1080 frame to 448x448 **without preserving aspect ratio**
(4.29x horizontal, 2.41x vertical downscale). A ~20 px ball becomes ~5x8 px; jersey
numbers become a few pixels wide. Expect ball and number AP to be the weak classes and
to cap the overall mAP. The training augmentation includes a random zoom-in crop
(60-100% of the frame, aspect kept) partly to offset this; inference sees the full frame
only (no tiling, to stay comparable with the other rows).

## Format

- Prefix: `detect player ; ball ; referee ; rim ; number` (passed as `<image>` + prefix; the
  processor expands the image tokens and adds BOS and the trailing `\n`).
- Suffix: per object `<locY1><locX1><locY2><locX2> label`, joined by ` ; `. 1024 bins,
  encode `floor(c * 1024)` clipped to 1023, decode the bin centre `(b + 0.5) / 1024`.
  Objects ordered by class (prompt order), then raster (y1, x1). Max 25 objects/image
  (~8 tokens each), so `max_new_tokens=320`.
- Confidence: `exp(mean log-prob)` of each object's 4 loc tokens plus its label tokens
  (`compute_transition_scores(..., normalize_logits=True)` on greedy output). Separators
  and whitespace excluded. Labels outside the five classes are dropped.

## Arms

| Arm | Trainable | Frozen | Precision | lr |
|---|---|---|---|---|
| `peft` | LoRA r=16 / alpha=32 / dropout 0.05 on Gemma-2 q,k,v,o (all layers) + the multi-modal projector (Q1 recipe: connector unfrozen) | SigLIP, rest of Gemma | bf16 weights, fp32 adapters | 2e-4, no weight decay |
| `full` | all Gemma-2 LM params + projector | SigLIP | fp32 master + bf16 autocast, AdamW | 1e-5, wd 0.05 |

Param counts are printed by `train.py` at start-up and go in `meta.json`.

Common: batch 4 x accum 2 (effective 8), cosine with 5% warmup, grad-clip 1.0, gradient
checkpointing, up to 15 epochs, val (96 images) generated greedily every epoch from
epoch 3, best by val mAP@50:95 (pycocotools, monitoring only), early stop after 4 evals
without gain. Aug: hflip p=0.5, zoom-in crop p=0.5 (boxes kept if >=50% inside).
Seed 0.

## Compute plan

One A100 80GB box (`ffm-paligemma2`) running both arms concurrently (LoRA ~15 GB,
full ~50-60 GB with fp32 AdamW states), instead of a separate A6000 for LoRA. Est.
2-3 h at ~$1.2/h = ~$3.5, plus a T4 (`ffm-paligemma2-t4`) ~0.5 h ~$0.15. Well under $12.

Steps:
1. `vast/launch.sh ffm-paligemma2 'gpu_name=A100_SXM4 gpu_ram>=79 num_gpus=1' pytorch/pytorch:2.5.1-cuda12.4-cudnn9-devel 120`
2. scp `models/paligemma2/*` to the box; `bash setup_box.sh` (pip deps + weight download).
3. Smoke: `train.py --arm peft --max-steps 5 --out /workspace/runs/smoke`, then
   `predict.py --ckpt /workspace/runs/smoke/best --arm peft --split valid`; scp the dump
   back and run `common/score.sh` to check format and coverage.
4. Zero-shot ref: `predict.py --model-id google/paligemma2-3b-mix-448 --split valid`.
5. Both arms under `nohup`; poll logs.
6. Predict `test` once per arm from `best/`; `push_hf.py best ortizeg/ffm-paligemma2-<arm>`
   (private, asserted).
7. Destroy; T4 box; `latency.py` on the better arm; destroy.

## Offline validation (done, no GPU)

- `hf-internal-testing/tiny-random-PaliGemmaForConditionalGeneration` (ungated, same
  classes and tokenizer layout incl. `<loc0000>`..`<loc1023>`) on CPU, transformers 4.51.3 /
  peft 0.21: both arms run `train.py` end to end (2 steps, val eval, best-checkpoint save);
  `predict.py` reloads the peft adapter, writes a full 96-image `valid` dump, and
  `common/score.sh` accepts it (coverage + ids OK).
- Tokenised target checked: prompt is `<image>x1024 <bos>detect player ; ... ; number\n`, labels
  mask the prompt and cover only the suffix + `<eos>`.
- **Quantisation ceiling**: encoding the merged5 `valid` ground truth to loc tokens,
  tokenising, parsing back and scoring with the published scorer gives
  **mAP@50:95 = 0.961, AP50 = 1.000**. So the 1024-bin format alone costs ~4 pt of
  mAP@50:95 on this data (small balls/numbers at 1920x1080), before any model error.
- Bugs found and fixed offline: `compute_transition_scores` fails on `PaliGemmaConfig`
  (no top-level `vocab_size`), so log-probs are computed from `out.scores` directly;
  `convert_ids_to_tokens` returns `None` for ids past the tokenizer vocab; generation
  forces `use_cache=True` (gradient checkpointing otherwise disables the KV cache).

## Files

`models/paligemma2/`: `pg_common.py` (format + parse + confidence, torch-free),
`train.py`, `predict.py`, `latency.py`, `push_hf.py`, `setup_box.sh`, `UPSTREAM`.

## Results

None: not run (gate).

## Cost

$0.

## Gate checks

| Time (EST) | pt-448 | mix-448 |
|---|---|---|
| 00:20 | 403 | 403 |
| 00:31 | 403 | (not checked) |

Polling stopped at ~00:35 EST when the lead asked for the hand-back, not after the full
2.5 h window. Re-check with the curl in the brief; on 200, follow the Compute plan steps.
