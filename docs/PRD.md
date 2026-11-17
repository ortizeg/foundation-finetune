# PRD: How well do foundation models fine-tune on a 464-image dataset?

## Question

On the basketball dataset (464 train / 96 val / 94 test, 5 merged classes), do
open-weights foundation models, fine-tuned **lightly** so they keep what they
already know, beat the conventional detectors we trained from COCO weights?

The bars, from `object-detection-eval` (test, merged5 mAP@50:95):

| Reference | mAP@50:95 |
|---|---|
| Fine-tuned top tier (YOLO26m / DEIM-M / YOLOX-M, statistically tied) | ~0.67–0.70 |
| Weakest fine-tuned medium detector | 0.581 |
| Best zero-shot fusion (paid APIs) | 0.683 |
| Best open-weights zero-shot row (LLMDet-large) | 0.388 |

Precedent: in Feb 2026, `classifier-training` QLoRA-fine-tuned SmolVLM2-2.2B for
jersey-number OCR (4-bit NF4, LoRA r=16 / alpha=32 on q,k,v,o, connector
unfrozen, lr 2e-4). It went from 57% zero-shot to 94.5%, with large run-to-run
variance (58.5–94.5% across identical configs). That variance is a known risk
here too.

## Scope

This repo holds each model's upstream code (pinned clone under
`models/<slug>/upstream/`, not committed), our adapter for the dataset, train
and predict scripts, and the vast.ai launch helpers. **Scoring does not happen
here.** Prediction dumps go to `object-detection-eval`, which scores them with
the identical path every published row uses
(`scripts/score_finetune_dump.py`).

## Roster

| Slug | Model(s) | Family |
|---|---|---|
| `yoloe` | YOLOE (+ YOLO-World) | open-vocab detector |
| `mmgdino` | MM-Grounding-DINO (Swin-T/B) | open-vocab detector |
| `llmdet` | LLMDet (Swin-T/B/L) | open-vocab detector |
| `owlv2` | OWLv2 (base/large) | open-vocab detector |
| `sam3` | SAM 3 (detection head) | open-vocab detector (gated) |
| `florence2` | Florence-2-large | generative VLM |
| `paligemma2` | PaliGemma 2 3B @448 | generative VLM (gated) |
| `qwen3vl` | Qwen3-VL (4B/8B) | generative VLM |
| `smolvlm2` | SmolVLM2-2.2B, the Q1 recipe | generative VLM |
| `deimv2` | DEIMv2 with DINOv3 backbone | frozen backbone + DETR head |

## Protocol (identical for every model)

1. **Data.** Train on merged5 `train` only (`common/prepare_data.py`; class
   index == eval id: 0 player, 1 ball, 2 referee, 3 rim, 4 number). Training
   on merged5 rather than raw10 is justified by `TAXONOMY_ABLATION.md`: no
   difference for the detectors.
2. **Selection on val only.** All checkpoint and hyperparameter choices use
   `valid`. Test is predicted **once** per arm, with the val-selected
   checkpoint, at the end. No test-driven iteration. Report the val numbers
   too.
3. **Arms.**
   - `peft` (main arm): train a small set of parameters. Open-vocab detectors:
     freeze the image backbone and text encoder, and train the fusion, decoder,
     and heads (or LoRA). YOLOE/World: the official linear probe. VLMs: LoRA
     r=16 / alpha=32 on the language model's attention projections, vision
     tower frozen (the Q1 recipe). DEIMv2: frozen DINOv3 backbone.
   - `full` (reference): full fine-tune with upstream's recommended recipe
     (VLMs: vision tower may stay frozen if memory forces it; say so).
   - Record trainable/total parameter counts for each arm.
4. **Seed.** One seed (0) tonight. Add seeds 1–2 to the best arms if budget
   remains. The SmolVLM2 precedent shows a single seed can mislead.
5. **Predictions.** Dump format `{file_name: [{"bbox_xyxy": [x1,y1,x2,y2],
   "class_id": int, "confidence": float}]}` in original-image pixels, every
   split image present (empty list if none). Use a low score threshold (≤0.01,
   ≤300 boxes/image) for mAP. Generative VLMs need a real confidence: use the
   mean token log-probability of each box's tokens (exp'd), not a constant.
   If that is impossible, say so in `meta.json`.
6. **Latency on a T4** (`common/latency.py`). Batch 1, 94 test images, conf
   0.25, PIL-in to boxes-out, native PyTorch fp16, plus a same-config rerun.
   A model too big for 16 GB at fp16 is timed quantized and labelled as such.
   One T4 job per model, after training.
7. **Artifacts per arm**, in `results/<slug>/<arm>/`: `valid.json`,
   `test.json`, `meta.json` (upstream repo + commit, model id, arm definition,
   trainable/total params, image size, epochs, lr, GPU type, train hours, $
   cost, seed, selected epoch, val metrics, anything non-standard),
   `train.log` (tail). Also `results/<slug>/latency_t4.json`. Checkpoints go to
   a **private** HF repo `ortizeg/ffm-<slug>-<arm>`, never public (some
   weights are AGPL or gated).

## Infrastructure

- vast.ai, one box per model, labelled `ffm-<slug>` (and `ffm-<slug>-t4`).
  `vast/launch.sh` rents it, copies the dataset and this repo, and prepares
  merged5 data. Remote boxes install with upstream's own instructions (pip
  inside the container is fine there). This repo's pixi rule is for local code.
- Budget: $150 total. Cap of **$12 per model** including the T4 job. Destroy
  boxes the moment they are idle. Never touch another slug's instance.
- Long training runs under `nohup` on the box, logging to a file, and is
  polled. Never assume a backgrounded command ran: check the log or the
  artifact.

## Deliverable

`object-detection-eval` report `FOUNDATION_FINETUNE.md`: per-model test
mAP@50:95 / AP50 / per-class AP50 for both arms, val numbers, clip-clustered
CIs against the fine-tuned top tier, trainable-parameter fraction, train cost,
and T4 latency next to the published detector latencies. It leads with the
statistical-tie caveat (94 images, 3 clips).
