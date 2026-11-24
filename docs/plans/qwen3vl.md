# qwen3vl: Qwen3-VL fine-tuned on merged5

## Result

| Arm | Model | Trainable / total | Val mAP@50:95 | Val mAP@50 | Test mAP@50:95 | Test mAP@50 |
|---|---|---|---|---|---|---|
| zero-shot, published row (2x upscale, const conf) | 8B | 0 | n/a | n/a | 0.3175 | 0.4522 |
| zero-shot, our native-res + log-prob conf setup | 8B | 0 | 0.2163 | 0.3355 | not run | not run |
| zero-shot, our native-res + log-prob conf setup | 4B | 0 | 0.2238 | 0.3385 | not run | not run |
| **peft** (LoRA, main arm) | 8B | 15.3M / 8.78B (0.17%) | 0.5170 | 0.8314 | **0.5478** | 0.8209 |
| peft_4b (LoRA, control) | 4B | 11.8M / 4.45B (0.27%) | 0.5037 | 0.7928 | 0.5333 | 0.8064 |
| **full** (full LLM FT) | 4B | 4.02B / 4.44B (90.6%) | **0.5387** | 0.8445 | 0.5406 | 0.8260 |

Test per-class AP50 (player / ball / referee / rim / number):
- peft 8B: 0.948 / 0.596 / 0.863 / 0.950 / 0.747
- peft_4b: 0.958 / 0.608 / 0.846 / 0.866 / 0.755
- full 4B: 0.943 / 0.659 / 0.857 / 0.913 / 0.758

Fine-tuning brings Qwen3-VL from 0.32 to 0.53–0.55 test mAP@50:95. That beats the best
open-weights zero-shot row (LLMDet-large 0.388). It is still below the weakest fine-tuned
medium detector (0.581) and the top tier (~0.67–0.70). The three arms sit within about 1.5 pt
of each other on 94 test images, which is noise at this size. The selection metric (val) ranks
full-4B first and the test ranks peft-8B first. Do not read an arm ordering into it. LoRA on
the 8B is as good as full fine-tuning of the 4B.

Per-epoch val for every arm: `results/qwen3vl/val_sweep.json`.

## Model and size

- The zero-shot row in object-detection-eval is `Qwen/Qwen3-VL-8B-Instruct` with the mechanical
  cookbook prompt and the val-searched vocabulary: `basketball player`, `orange basketball`,
  `referee`, `basketball hoop and backboard`, `jersey number on a uniform`. Decoding is greedy,
  2048 new tokens. Fine-tuning reuses that prompt verbatim and maps vocab index to merged5
  class id. The rim label stays "basketball hoop and backboard" even though GT boxes the ring
  only, so the zero-shot-to-FT comparison keeps one prompt. The fine-tune learns the ring box
  under that label (rim AP50 0.00 zero-shot, 0.91–0.95 fine-tuned).
- Target text is exactly what Qwen3-VL emits zero-shot for this prompt, checked on the box: a
  ```` ```json ```` fenced list with one `\t{"bbox_2d": [x1, y1, x2, y2], "label": "..."}` per
  line, in 0–1000 relative ints. Order is by class (vocab order), then x1, then y1.
  See `models/qwen3vl/qfmt.py`.
- Sizes. `peft` (the main arm) is 8B, the same checkpoint as the zero-shot row. A full fine-tune
  of the 8B with fp32 master weights and fp32 AdamW needs about 140 GB, which does not fit one
  80 GB GPU. Pure-bf16 weights would round away updates at lr 1e-5. So `full` is the 4B, and a
  4B LoRA control (`peft_4b`) was added so peft and full also compare like-for-like on 4B. This
  is the deviation the brief allowed.

## Arm definitions

- `peft`, `peft_4b`: LoRA r=16, alpha=32, dropout 0.05 on the language model's q,k,v,o
  projections only, via the regex `.*language_model.*\.(q_proj|k_proj|v_proj|o_proj)`. The
  vision tower, merger and deepstack mergers are frozen. Base weights are bf16. lr 2e-4,
  weight decay 0, 5 epochs.
- `full`: every language-model parameter is trainable (embeddings, 36 decoder layers, tied
  lm_head). Vision tower and mergers are frozen. fp32 master weights, fp32 AdamW, bf16 autocast.
  lr 1e-5, weight decay 0.05, 4 epochs. A 6-epoch rerun was not selected (see below).
- Common to all arms: batch 1 with grad accumulation 8 (58 optimizer steps per epoch), 5% linear
  warmup then cosine to 0, grad clip 1.0, gradient checkpointing, seed 0. Loss is CE on the
  answer tokens only, with logits computed only at answer positions. No augmentation. Plain HF
  transformers 5.22.2 + peft 0.21.3 loop (`models/qwen3vl/train.py`). ms-swift was not needed.
- Resolution: native 1920x1080, processed to 1920x1088, which is 2040 visual tokens and a
  2090-token prompt. Training and inference use the same setting.

## Selection, prediction, confidence

- A checkpoint is saved every epoch. Each checkpoint is predicted on val with vLLM 0.34 (greedy,
  2048 tokens, `models/qwen3vl/predict.py`; one engine serves all LoRA epochs) and scored on the
  Mac with `common/score.sh`. Argmax val mAP@50:95 picks the checkpoint. Test was predicted once
  per arm, after selection.
- Selected checkpoints: peft 8B epoch 5/5, peft_4b epoch 5/5, full epoch 4/4 (4-epoch run).
- Confidence is exp(mean log-prob) of the greedy tokens from each box's first coordinate to the
  end of its label string. Token-to-character offsets come from incremental decoding. It is not
  a constant: on val for peft 8B, log-prob confidence scores 0.5170 against 0.4449 with a
  constant 1.0. Decile range of the confidences is 0.74–0.91.
- No score threshold. Every parsed box is kept, up to 300 per image, and exact-duplicate boxes
  from repetition loops are dropped. Fine-tuned arms almost never hit the 2048-token cap (0–2 of
  96 val images). Zero-shot hit it on 53–77 of 96.

## Cost

| Item | GPU | Hours | $/h | $ |
|---|---|---|---|---|
| Train + all val/test predictions | A100-SXM4-80GB | 4.30 | 1.362 | 5.86 |
| T4 #1 (bad DNS, destroyed before timing) | T4 | 1.01 | 0.127 | 0.13 |
| T4 latency (incl. 2.75 h killed full-protocol run) | T4 | 3.45 | 0.149 | 0.51 |
| **Total** | | | | **6.50** (cap 12) |

GPU-hours inside the A100 time:
- peft 8B and peft_4b ran concurrently: 1.67 h and 1.41 h wallclock, overlapping.
- full 4-epoch run: 0.63 h. Full 6-epoch run: 0.93 h.
- Val sweeps took about 3 min per LoRA epoch with an engine shared across epochs, and about
  1.5 min per full epoch.

## Latency (T4)

`results/qwen3vl/latency_t4.json`: **median 74.7 s per image** (p90 78.6 s, mean 73.7 s) for
`full` (4B, fp16, HF transformers generate, greedy, sdpa, torch 2.6.0+cu124).
- The timed path is PIL in to merged5 boxes out, at native 1920x1088 input.
- Output is 738 tokens per image on average (min 560, max 830), at about 10 tok/s.
- **Subset, not the full protocol.** Timed on the first 20 test images, warmup 3, 1 pass, 1 run,
  with no same-config rerun. A full-protocol attempt (94 images x 1 pass x 2 runs) ran 2.75 h
  without finishing and was killed; at this rate it needed about 3.5 h.
- Only `full` was timed. It is the val-selected best arm and fits a T4 at fp16 (8.9 GB). The 8B
  peft arm would need 4-bit quantization on a T4 and was not timed.
- The detectors run at milliseconds per frame, so this is about four orders of magnitude slower.
  Generation length, not the vision encoder, dominates.

## Deviations from the PRD / brief

1. `full` is 4B, not 8B, for memory reasons (above). A third arm, `peft_4b`, was added.
2. Resolution is native, not the zero-shot row's 2x upscale (min_pixels 4.096M, about 4080
   visual tokens). This halves the sequence length for training and eval. The zero-shot numbers
   at native resolution are reported, so zero-shot vs fine-tuned is like-for-like on our setup.
3. Hyperparameter selection used val beyond epoch choice. A second full run (6 epochs) was
   launched because val was still rising at epoch 4/4. It did worse (best 0.5274 at epoch 5 vs
   0.5387), so the 4-epoch run was kept. That is two full-arm draws with run-to-run spread of
   about 0.01, consistent with the SmolVLM2 variance warning.
4. Single seed (0) only. Budget did not allow seeds 1–2.
5. T4 latency is a 20-image, single-run subset (see Latency). Only the 4B full arm was timed.
6. Inference for val/test used vLLM. The T4 latency path uses HF transformers generate, because
   vLLM does not target T4/fp16 well. Both are greedy with the same prompt, parsing and
   confidence.

## Problems hit and fixes

- HF downloads crashed with `TypeError: process() takes no keyword arguments`, from httpx2's
  brotli decoder against brotli 1.1. Fixed with `pip install -U brotli`.
- vLLM's FlashInfer sampler JIT failed (`nvcc fatal: Unknown option '--compress-mode=size'`):
  the image ships nvcc 12.4 and vLLM 0.34 pulled torch 2.14/cu13. Fixed with
  `VLLM_USE_FLASHINFER_SAMPLER=0`.
- transformers 5.x Qwen3-VL needs `mm_token_type_ids` for M-RoPE. The fix is to pass every
  processor output to the model.
- The first T4 host's DNS resolved huggingface.co to a wrong IPv6 address (SSL hostname
  mismatch). That box was destroyed and the job re-rented elsewhere.
- On the T4, transformers 5.23 needs torch>=2.6 and jinja2>=3.1.6. Installed torch 2.6.0+cu124 (cu12 wheel), removed the stale torchaudio, upgraded jinja2.
- No shared files were edited and no shared helper was broken.

## Artifacts

- Code: `models/qwen3vl/{qfmt,train,predict,latency,push_hf}.py`, `eval_val.sh`, `UPSTREAM`.
- Results: `results/qwen3vl/{peft,peft_4b,full}/{valid,test}.json`, `*_metrics.json`,
  `meta.json`, `train.log`; `results/qwen3vl/zeroshot_native_val/`;
  `results/qwen3vl/val_sweep.json`; `results/qwen3vl/latency_t4.json`.
- HF (private): `ortizeg/ffm-qwen3vl-peft` (8B LoRA adapter, epoch 5),
  `ortizeg/ffm-qwen3vl-peft-4b` (4B LoRA adapter, epoch 5), `ortizeg/ffm-qwen3vl-full`
  (4B full weights, bf16, epoch 4).

## Corrected recipe (merger unfrozen)

The audit (`results/qwen3vl/audit/AUDIT.md`) found that every arm above froze the vision→LLM
merger and the deepstack mergers. Upstream Qwen-VL (`tune_mm_mlp=True`) and the PRD's Q1 recipe
("connector unfrozen") both train them. Both LoRA arms were re-run with the merger unfrozen and
nothing else changed: LoRA r16/α32 on q,k,v,o, lr 2e-4, 5 epochs, accum 8, seed 0, same prompt,
resolution and decoding. The epoch was selected on val, and test was predicted once per arm.

| Arm | Model | Trainable | Sel. ep | Val mAP@50:95 (old → new) | Test mAP@50:95 (old → new) | Test mAP@50 (new) |
|---|---|---|---|---|---|---|
| peft_merger | 8B | 175.8M (15.3M LoRA + 160.5M merger) | 4 | 0.5170 → **0.5544** | 0.5478 → **0.5699** | 0.8620 |
| peft_4b_merger | 4B | 120.9M (11.8M LoRA + 109.1M merger) | 5 | 0.5037 → **0.5526** | 0.5333 → **0.5881** | 0.8650 |

- Val sweep, ep1–5. 8B: 0.471 / 0.524 / 0.546 / 0.554 / 0.553. 4B: 0.467 / 0.512 / 0.541 /
  0.499 / 0.553. The 4B's ep4 dip was not in the audit's val-only run of the same recipe
  (ep4 0.541). That points to run-to-run nondeterminism of several points on val.
- Test per-class AP50 (player / ball / referee / rim / number). 8B: 0.946 / 0.651 / 0.956 /
  0.980 / 0.777. 4B: 0.967 / 0.640 / 0.950 / 0.950 / 0.818.
- Unfreezing the merger lifts both LoRA arms by about 2–5 pt on test. The 4B (0.588) now sits at
  the weakest fine-tuned medium detector (0.581). The 4B vs 8B gap (+1.8 pt) is noise on 94
  test images with one seed. Do not read a size ordering into it.
- The `full` 4B arm was not re-run with the merger unfrozen.
- Cost: 4B on an L40S, 1.71 h × $0.796 = $1.36. That includes about 40 min of HF push over the
  box's roughly 100 KB/s egress. 8B on an A100-SXM4-80GB, 1.22 h × $1.117 = $1.36. **Total
  $2.72.**
- Artifacts: `results/qwen3vl/{peft_merger,peft_4b_merger}/` and HF (private)
  `ortizeg/ffm-qwen3vl-peft-merger` (8B, ep4) and `ortizeg/ffm-qwen3vl-peft-4b-merger` (4B,
  ep5). Each holds the LoRA adapter plus `merger.pt` (merger + deepstack merger state dict).
  Code: `results/qwen3vl/audit/recipe_merger_4b/{mk_merger.py,merge_pred.py}`.
