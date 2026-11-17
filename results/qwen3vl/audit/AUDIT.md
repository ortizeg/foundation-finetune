# Audit: qwen3vl (`peft` 8B test 0.548, `peft_4b` 0.533, `full` 4B 0.541)

Date: 2026-11-17. Box: vast L40S, instance 61100791, label `ffm-florence2-qwen3vl-audit`.
The box was shared, one after the other, with the florence2 audit and has been destroyed.
Checkpoints came from `ortizeg/ffm-qwen3vl-{peft,peft-4b,full}`.

Predictions went through the unmodified `models/qwen3vl/predict.py`: vLLM 0.34.0, greedy,
2048 tokens, the same parse and confidence. Scores come from object-detection-eval's
`score_vlm_metrics`, which is the function `common/score.sh` uses. No file in `models/qwen3vl/`
was changed. The recipe experiment used a patched copy of `train.py` on the box only (see 5).

## Verdict: RECIPE (no bug)

The pipeline is wired correctly:
- The format oracle reaches the format's ceiling.
- Coordinates map back to the original pixels with no offset or scale error.
- The confidence ranks well, and published test outputs are not truncated.
- The audit re-predicts val to within 0.002 of the published numbers.

The recipe is weak on one point. Upstream Qwen-VL fine-tuning trains the vision→LLM **merger**
(`tune_mm_mlp=True`), and the PRD's Q1 recipe says "connector unfrozen". Every qwen3vl arm here
froze the merger and the deepstack mergers. Unfreezing them was run once, on the 4B LoRA
control. It lifted val from **0.504 to 0.541** (+3.7 pt) at the same lr, epochs and seed, with
the selected epoch 4/5.

**Test was not predicted.** That needs the lead's approval. The published numbers stand as what
the recipe as defined produced.

## Key numbers

| Arm | Val (published) | Val (audit re-predict) | Train-60 mAP@50:95 | Train-60 AP50 | Val ball AP50 | Train-60 ball AP50 |
|---|---|---|---|---|---|---|
| `peft` 8B | 0.5170 | 0.5171 | **0.589** | 0.883 | 0.576 | 0.690 |
| `peft_4b` | 0.5037 | 0.5018 | **0.618** | 0.882 | 0.572 | 0.670 |
| `full` 4B | 0.5387 | 0.5391 | **0.695** | 0.919 | 0.677 | 0.746 |
| recipe: `peft_4b` + merger unfrozen (ep4, val-selected) | - | **0.5414** | not run | - | 0.701 | - |

## Checklist

### 1. Format oracle: PASS
- Merged5 val GT goes through `qfmt.format_target`, then the real tokenizer, then
  `predict.token_ends` and `qfmt.parse_with_confidence`, then pixels. It scores **0.962**
  mAP@50:95.
  - AP50 is 1.0 for every class except player, which is 0.99. One val image has two identical
    GT player boxes, and the parser's exact-duplicate filter drops one copy.
  - That GT duplicate is a label artifact, not a pipeline issue.
- The purely numeric round trip scores 0.964 on val and 0.953 on test. The ~4% shortfall comes
  from rounding to 0–1000 integers (1.9 px in x, 1.1 px in y).

### 2. Train-set fit: PASS for wiring, but it shows under-fitting
60 train images were sampled with `random.Random(0)` from the sorted train list. Every arm fits
train above val: 8B 0.589 vs 0.517, 4B LoRA 0.618 vs 0.502, full 0.695 vs 0.539. So labels,
coordinates and the loss are wired correctly.
- The fit is weaker than Florence-2's (0.73–0.88 on the same 60 images). The training ball
  itself only reaches AP50 0.67–0.75.
- The models cannot fully fit their own training set after 4–5 epochs. That points at an
  adaptation bottleneck between the frozen vision features and the LLM, not at memorisation
  limits.
- That observation motivated the merger experiment in section 5.

### 3. Visual: PASS
`val_{0,1,2}_{peft,peft_4b,full}.png` and `train_{0,1}_{arm}.png` are in this folder. GT is
green. Predictions with confidence ≥ 0.3 are coloured by class.
- Boxes sit on players, referees, numbers and balls with no offset, scale error or x/y swap.
- One semantic error recurs: in val_1 the peft-8B "rim" box sits on the **top of the
  backboard**, not on the ring. The prompt label is still "basketball hoop and backboard" (kept
  from zero-shot by design, see the plan doc). Rim AP50 is 0.90–0.94, so this is occasional.

### 4. Code review: no defect
- **Coordinate path.** The image goes from 1920x1080 to smart-resize at 1920x1088.
  - `image_grid_thw` = [1, 68, 120] with patch 16 and merge 2, giving 2040 visual tokens and a
    2090-token prompt.
  - The same setting is used in training (`size` longest_edge 2.1M, shortest_edge 65536) and in
    vLLM. Every audit generation reported prompt_tokens 2090.
  - Smart-resize rescales (it does not pad or crop), so 0–1000 coordinates relative to the
    resized image equal coordinates relative to the original.
  - Targets are `round(v / W * 1000)` against the original W/H, and decode is `v / 1000 * W`.
  - Matched pred/GT pairs on val (IoU ≥ 0.5) have a mean signed edge error of 0.1–0.8 px.
  - The fitted scale is 0.9995–0.9997 in x and 0.997–0.998 in y. A 1080/1088 frame mix-up would
    show 0.9926 or 1.0074, so there is none.
- **Class mapping.** VOCAB index equals the merged5 id. `resolve_label` tries an exact match
  first.
- **Truncation (max_tokens 2048).** Training targets are at most 908 tokens (mean 743), and
  generated outputs are about 740 tokens.
  - Audit re-predict: peft 8B 0/96 val and 0/60 train hit the cap. peft_4b 2/96 val and 0/60
    train. full 0/96 and 0/60.
  - The 2 peft_4b cases are a **repetition loop** on the ball line (`{"bbox_2d": [509, 471, 519,
    497], "label": "orange basketball"}` repeated). The referee, rim and number boxes that would
    follow are lost (12–13 boxes vs 23 GT).
  - The published peft_4b val dump shows the same loop signature on 1 image.
  - The published **test** dumps of all three arms show no loop signature. No image misses
    every one of referee, rim and number while being well under its GT count.
  - Boxes per image are 19.8–20.6 against GT 20.3 (val) and 21.1 (test). The most in any image
    is 24–26. Truncation does not affect the published test numbers.
- **Confidence.** `exp(mean logp)` over the span from the first coordinate to the end of the
  label. It does not scramble the ranking:

  | Arm | logprob (published) | constant 1.0 | random (3 seeds) | IoU-oracle ceiling |
  |---|---|---|---|---|
  | peft 8B (val / test) | 0.517 / 0.548 | 0.445 / 0.482 | 0.441–0.452 / 0.484–0.487 | 0.571 / - |
  | peft_4b | 0.504 / 0.533 | 0.428 / 0.470 | 0.427–0.434 / 0.472–0.475 | 0.552 / - |
  | full 4B | 0.539 / 0.541 | 0.469 / 0.484 | 0.464–0.470 / 0.489–0.497 | 0.593 / - |

  It is +7 pt over constant or random. A perfect ranking would add only about 5 pt, so the
  remaining gap is box quality and misses.
- **Loss masking.** The prompt (system, image and user turn) is masked to -100. An assert checks
  that it is a strict prefix of the full sequence. CE is computed only on answer positions, with
  the correct one-token shift.
- **Trainable params.** Counted with `requires_grad` on models built exactly as `train.py` builds
  them:
  - peft 8B: 15,335,424 / 8.78B, 144 LoRA modules, 0 in the visual tower.
  - peft_4b: 11,796,480 / 4.45B, 144 modules, 0 visual.
  - full 4B: 4,022,468,096 / 4.44B, 0 visual (vision tower **and mergers** frozen).

  These match meta.json. Every one of the 144 `lora_B` tensors in both adapters is non-zero
  (norm 0.25–0.50), so the adapters were trained.
- **lr and loss.** The logged lr follows warmup then cosine. Per-token loss falls from about 0.40
  to about 0.23 (LoRA) and to 0.19 (full).
- **Val curves.**
  - peft 8B: 0.466, 0.501, 0.489, 0.513, 0.517.
  - peft_4b: 0.477, 0.484, 0.495, 0.487, 0.504.
  - full: 0.449, 0.504, 0.517, 0.539.
  - All three select the last epoch, but cosine has annealed lr to 0 by then. The 6-epoch full
    rerun did not improve (best 0.527), so "more epochs" alone is not the lever.

### 5. Outside reference and the RECIPE run
- **Reference.** The upstream Qwen-VL fine-tuning script (`QwenLM/Qwen3-VL`,
  `qwen-vl-finetune/scripts/sft.sh`, fetched in this audit) defaults to `--tune_mm_vision False
  --tune_mm_mlp True --tune_mm_llm True`. It keeps the vision tower frozen but **trains the
  merger**.
- **Q1 recipe.** The PRD's Q1 recipe for `peft` is "LoRA q,k,v,o, connector unfrozen", and the
  florence2 `peft` arm follows it. All qwen3vl arms froze the merger and deepstack mergers.
- **Run (val only, once).** Same as `peft_4b` (LoRA r16/α32 on q,k,v,o, lr 2e-4, 5 epochs, accum
  8, seed 0), plus `visual.merger` and `visual.deepstack_merger_list` trainable.
  - Trainable: 120.9M, which is 11.8M LoRA + 109.1M merger.
  - Code: `recipe_merger_4b/mk_merger.py` adds 3 lines to a copy of `train.py`, and
    `merge_pred.py` merges each epoch for vLLM.
  - Train 0.53 h on the L40S. Per-token loss reached 0.185 at ep4, against 0.231 for `peft_4b`.

  | Epoch | 1 | 2 | 3 | **4** | 5 |
  |---|---|---|---|---|---|
  | val mAP@50:95 | 0.417 | 0.513 | 0.539 | **0.541** | 0.518 |
  | val AP50 | 0.674 | 0.830 | 0.835 | 0.828 | 0.797 |
  | cap hits /96 | 6 | 0 | 1 | 4 | 2 |

  - At ep4, per-class val AP50 is player 0.944, ball 0.701, referee 0.852, rim 0.820, number 0.823.
  - Against `peft_4b`'s 0.504 (published), that is **+3.7 pt**. The ball improves most (0.701 vs
    0.588).
  - It matches the 4B full fine-tune (0.539) with 3% of the trainable parameters.
- **Caveats.**
  - Single seed. Run-to-run spread in this project is about 0.01 or more (two full-arm draws
    differed by 0.011).
  - The epoch is chosen on val, as for the other arms.
  - Repetition loops are more frequent (up to 4–6 of 96 val images hit the cap at some epochs).
    A repetition guard or a larger `max_tokens` would be a cheap companion fix.

### 6. Verdict
**RECIPE.** No pipeline defect: oracle 0.962, train fit above val, no coordinate bias,
confidence beats random by 7 pt, and test is not truncated. The published 0.548 / 0.533 / 0.541
are honest numbers for the recipe as defined.

The recipe leaves the vision→LLM merger frozen, which departs from both the upstream Qwen
default and the PRD's Q1 "connector unfrozen". Unfreezing it is worth about +3.7 pt on val for
the 4B LoRA.

**Proposed change:** add the merger and deepstack mergers as trainable in the `peft` (and
`full`) arms. Re-run `peft` 8B with it, select on val, then predict test once. A test predict
of this audit's ep4 4B checkpoint is not done without the lead's approval. That checkpoint
existed only on the destroyed box and would have to be retrained (about 0.5 h on an L40S,
about $0.25).

## Cost
The shared L40S box ran 1.28 h at $0.477/h, **$0.61 total for both audits**. Of that, about
0.75 h (≈$0.36) was qwen3vl: vLLM install, 6 predict passes, the 0.53 h recipe training run, and
its 5 val predicts.

## Artifacts
- `AUDIT.md`, plus PNGs `val_{0,1,2}_{peft,peft_4b,full}.png` and `train_{0,1}_{arm}.png`.
- `scores.json`: oracle, val and train60 scores.
- `q_audit.json`: resize check, trainable counts, adapter norms and target lengths.
- `train60.txt`: the 60 train file names used.
- `recipe_merger_4b/`: val dumps for ep1–5 plus the patch and merge scripts.
