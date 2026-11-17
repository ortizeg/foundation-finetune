# SmolVLM2-2.2B fine-tune (slug `smolvlm2`)

**Bottom line:** both arms failed. SmolVLM2 learned the output format (valid JSON, about
21 plausible-looking boxes per frame, the right class names) but it did not learn
localisation. Val mAP@50:95 stayed at the floor (about 0.001) for 8 epochs with no trend,
and test is 0.0003 (`peft`) and 0.0002 (`full`). **The Q1 OCR fine-tuning recipe transfers
poorly to detection.** Text read out of an image only needs the right tokens. Detection
needs coordinates that follow the pixels, and 464 images and 8 epochs of next-token loss
on a 0-1000 integer grid did not get there.

## Model and size

`HuggingFaceTB/SmolVLM2-2.2B-Instruct`, revision `be92141c8d0ceb98596a923c308ac2bbb4a7c466`
(SigLIP vision tower, pixel-shuffle connector, SmolLM2-1.7B text model), run with the
native `transformers==5.2.0` implementation. 2.2B is the size the Q1 OCR recipe used. The
smaller sizes were not tried. object-detection-eval has no SmolVLM2 row any more: it was
removed on 2026-07-30 after scoring 0.000 test (every box labelled `player`, none on
target). See `benchmarks/basketball/conf/vlm_zeroshot.yaml`. The zero-shot reference below
is therefore this repo's own val run with the same prompt.

## Arms

| Arm | Trainable | Trainable / total params |
|---|---|---|
| `peft` | QLoRA: 4-bit NF4 base. LoRA r=16, alpha=32, dropout 0.05 on `q/k/v/o_proj` of the text model only. The connector is trainable and kept unquantised. SigLIP is frozen. | 27.5M / 2,274M (1.2%) |
| `full` | Text model + connector (fp32 master weights, bf16 autocast, bitsandbytes AdamW8bit). The SigLIP vision tower is frozen. | 1,834M / 2,247M (81.6%) |

## Recipe (both arms)

- **Data:** merged5 `train` (464 images), `jsonl/train.jsonl`.
- **Prompt:** "Detect all instances of: player, ball, referee, rim, number. Return a JSON
  array where each element is {"label": <class>, "bbox": [x1, y1, x2, y2]} with integer
  coordinates normalised to 0-1000. Return ONLY the JSON array."
- **Target:** that JSON array, with integer coordinates on a 0-1000 grid. The loss covers
  only the answer tokens. The grid's quantisation ceiling is 0.964 val mAP@50:95.
- **Optimiser:** batch 4 x grad-accum 4. Cosine schedule per optimizer step down to 1% of
  lr (Q1 recipe). `peft` uses lr 2e-4 and wd 0.01. `full` uses lr 1e-5 and wd 0.1.
  Max 12 epochs.
- **Selection:** every 2 epochs from epoch 2, a greedy val decode scored with pycocotools
  (monitoring only); the best checkpoint is kept, with patience 3. Only val is used.
- **Stop:** **manual stop after epoch 8** (`peft` was mid-epoch 9). The rule was "4 val
  passes all < 0.002": the val curve sat at the floor with no trend, and patience 3 could
  not trigger before epoch 12. The stop saved about 1 h of box time.
- **Decoding:** greedy, `max_new_tokens=1024`.
- **Confidence:** a real per-box score: `exp(mean log-prob)` of the generated tokens that
  make up each box's JSON element. There is no score threshold, and at most 300 boxes are
  kept per image.
- **Seed:** 0.

## Results (merged5, scored locally with `common/score.sh`)

| Arm | Selected epoch | Val mAP@50:95 | Val AP50 | Test mAP@50:95 | Test AP50 | Test AP75 |
|---|---|---|---|---|---|---|
| zero-shot (same prompt, val only) | - | 0.0000 | 0.0000 | - | - | - |
| `peft` | 4 / 8 | 0.0012 | 0.0053 | **0.0003** | 0.0013 | 0.0000 |
| `full` | 6 / 8 | 0.0009 | 0.0032 | **0.0002** | 0.0007 | 0.0001 |

Val monitor, mAP@50:95 at epochs 2 / 4 / 6 / 8:

| Arm | Ep 2 | Ep 4 | Ep 6 | Ep 8 |
|---|---|---|---|---|
| `peft` | 0.0003 | 0.0012 | 0.0005 | 0.0009 |
| `full` | 0.0004 | 0.0002 | 0.0007 | 0.0003 |

Train loss fell steadily: from 0.70 to 0.47 (`peft`) and from 0.74 to 0.48 (`full`) over
epochs 1-8. The model was fitting the targets, but val localisation did not improve.
Test per-class AP50 is below 0.006 for every class in both arms. Zero-shot, the model
writes the JSON but every box is degenerate (e.g. `[1000,1000,1000,1000]`), so no boxes
survive parsing.

The `full` val dump scores 0.0009, against 0.0007 from the in-training monitor at the
selected epoch. The difference comes from bf16 vs fp32 numerics between the training-time
decode and the standalone predict; both numbers are at the floor. `peft` reproduced its
monitor value exactly (0.0012).

## Why it fails (the transfer note)

The Q1 recipe was tuned for OCR on SmolVLM2: QLoRA, an unfrozen connector, and a few
epochs. **It transfers poorly to detection.** By epoch 2 the model emits well-formed,
class-correct JSON with sensible box sizes and counts, but the coordinates do not follow
the objects. The likely causes are these:

- SmolVLM2 was never pretrained on grounding, so it has no coordinate prior to fine-tune.
  Qwen/PaliGemma/Florence all have one.
- Pixel-shuffle compresses the 1920x1080 frame to few visual tokens, and the frozen
  SigLIP gives the text model little spatial signal to read positions from.
- 464 images x 8 epochs is far too little data to learn grounding from scratch.

Unfreezing the vision tower, adding more data, or adding a grounding pretraining stage
could change this. None of these were tried within the $8 cap.

## Cost

| Item | Hours | $ |
|---|---|---|
| A6000 box ($0.422/h): setup, smoke tests, aborted v1 run, both arms concurrently, val/test/zero-shot predicts, HF push | 4.99 | 2.11 |
| T4 latency box ($0.223/h) | 1.39 | 0.31 |
| **Total** | | **~2.42** (of the $8 cap) |

## Latency (T4)

`results/smolvlm2/latency_t4.json` was measured with `common/latency.py` on the `peft`
arm (LoRA merged into an fp16 base): batch 1, 94 test images, conf 0.25, 10 warmup
images, **1 pass** (protocol default 3), two runs, native PyTorch. Greedy generation of up
to 1024 tokens is inside the timer.

| Arm | Run 1 median | Run 2 median (reported) | Run 2 p90 | Stable within 10% |
|---|---|---|---|---|
| `peft` | 20,591 ms | **21,423 ms** | 25,776 ms | yes |

That is about 21 s per frame. Decoding about 21 boxes x roughly 20 JSON tokens each,
autoregressively on a T4, dominates the time. `full` has the same architecture and token
budget and was not timed separately.

## Deviations from the PRD

- **Manual stop at epoch 8** (rule: 4 val passes all < 0.002). This replaces the
  early-stop rule.
- The `peft` connector is unfrozen and unquantised. The Q1 recipe declared it unfrozen but
  never actually unfroze it.
- LoRA covers the text model's q, k, v, o only. The Q1 regex also hit SigLIP attention.
- Gradient checkpointing is enabled manually instead of with
  `prepare_model_for_kbit_training`, which breaks `inputs_merger` on transformers 5.2.
- `inputs_merger` dtype patch: image features are cast to the text-embedding dtype.
- `llm_int8_skip_modules` is given as the full module path, so the connector stays
  unquantised.
- The `full` arm uses fp32 master weights, bf16 autocast, and AdamW8bit. Its vision tower
  is frozen, so it is not "every parameter".
- Selection uses the pycocotools val monitor.
- T4 latency uses 1 pass (protocol default 3), on the `peft` arm only.
- Single seed (0). The Q1 OCR recipe showed a 58.5-94.5% range across seeds.
- The 0-1000 coordinate grid caps val mAP@50:95 at 0.964.
- The zero-shot reference is val only. Every box was zero-area, so it scores 0.000.

## Problems hit and how they were fixed

- **Val monitor returned -1.0:** pycocotools 2.0.11's `summarize` uses `maxDets=100`,
  which was not in the custom `[1, 10, 300]` list, so no `best/` was ever saved. The first
  run was aborted (kept in `/workspace/aborted_v1`) and restarted with a fixed monitor.
  At its epoch 2 the true AP50 was already about 0.001.
- **`prepare_model_for_kbit_training`** broke the SmolVLM `inputs_merger` on
  transformers 5.2. It was replaced by manual gradient checkpointing plus a dtype patch.
- **OOM on prediction:** running both arms' predicts plus the zero-shot run concurrently
  on the A6000 OOMed the `full` predict (fp32, about 30 GB). It was re-run once the
  zero-shot run had finished. Test was still predicted only once per arm: the failed run
  died in the val predict, and the `&&` chain never reached test.
- **vast proxy ssh** dropped connections, so commands were kept short and long waits
  polled the box.
