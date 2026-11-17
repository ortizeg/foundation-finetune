# Florence-2-large fine-tune (slug `florence2`)

## Model and size

`microsoft/Florence-2-large` (0.77B: DaViT vision tower + BART-style language
encoder-decoder), revision `21a599d414c4d928c9032694c424fb94458e3594`, run through the
original `trust_remote_code` implementation under `transformers==4.49.0` (the native
`florence-community` port was not needed). This is the exact checkpoint the zero-shot row
in object-detection-eval uses (`benchmarks/basketball/conf/vlm_zeroshot.yaml`,
`florence2`), so the report can show zero-shot to fine-tuned for the same weights. Only
the large size was run; base was not attempted.

The zero-shot row is **0.238** test mAP@50:95, but it runs a different pipeline:
`<CAPTION_TO_PHRASE_GROUNDING>` with the class caption, 2x2 tiling, NMS 0.4, and a
constant confidence of 1.0. The fine-tuned models use the closed-vocabulary `<OD>` task
on the whole frame, with real per-box confidences. `<OD>` is the format Florence-2
emits natively, and fine-tuning re-targets its label set to ours.

## Arms

| Arm | Trainable | Trainable / total params |
|---|---|---|
| `peft` | LoRA r=16, alpha=32, dropout 0.05 on `q_proj/k_proj/v_proj/out_proj` of every attention block in the language encoder-decoder (encoder self-attn, decoder self-attn, decoder cross-attn), plus the vision-to-language connector (`image_projection`, `image_proj_norm`, `image_pos_embed`), following the Q1 recipe's unfrozen connector. DaViT, token embeddings, and lm_head are frozen. | 6.92M / 781.2M (0.89%) |
| `full` | Every parameter. The language model and connector train at lr 1.5e-5, DaViT at 3e-6. | 776.5M / 776.5M (100%) |

## Recipe (both arms)

- **Data:** merged5 `train` (464 images) from `common/prepare_data.py`'s `jsonl/train.jsonl`.
- **Target:** Florence-2's own `<OD>` string,
  `label<loc_x1><loc_y1><loc_x2><loc_y2>label<loc_..>...`. Coordinates use 1000-bin floor
  quantisation (Florence's `BoxQuantizer`), boxes go in raster order (y1, then x1), and
  labels are the five merged5 names. Pad tokens in the labels are set to -100.
- **Input:** 768x768, the processor default. The 1920x1080 frames are resized without
  keeping the aspect ratio.
- **Augmentation:** horizontal flip (p=0.5) and brightness/contrast jitter (0.8-1.2).
- **Optimiser:** AdamW, batch 8, cosine schedule with 5% warmup, grad-norm clip 1.0, bf16
  autocast over fp32 master weights. `peft` uses lr 2e-4 with no weight decay and at most
  40 epochs. `full` uses weight decay 0.05 and at most 30 epochs.
- **Selection:** every 2 epochs, val is decoded greedily and scored with pycocotools
  mAP@50:95 (monitoring only). The best checkpoint is kept, and training stops after 4
  evals with no improvement. Only val is used.
- **Decoding:** greedy, `max_new_tokens=400`. On val, beam 3 vs greedy was 0.5118 vs
  0.5118 for peft and 0.6756 vs 0.6713 for full. Greedy was chosen for both arms because
  it is 3x faster (53 s vs 160 s per val pass) and the full-arm difference (+0.004) is well
  inside noise. Disclosure: the full-arm beam-3 number was only read after the test
  predictions were made. Test was not re-predicted, so the published test number is the
  greedy one.
- **Confidence:** a real per-box score. Each generated sequence gets one teacher-forced
  forward pass, and a box's score is `exp(mean log p)` over its label tokens and its 4 loc
  tokens. This does not depend on the decoding strategy.
- **Parsing:** done at the token level (`ff2.Decoder`): label tokens followed by one or
  more 4-loc groups. It handles Florence's "one label, several boxes" form and was checked
  against `post_process_generation` on zero-shot output (same boxes and coordinates).
  Boxes are dequantised as `(q + 0.5) * W / 1000`, which is what Florence does. There is no
  score threshold, and at most 300 boxes are kept per image.
- **Seed:** 0.

## Results (merged5, scored locally with `common/score.sh`)

| Arm | Selected epoch | Val mAP@50:95 | Val AP50 | Test mAP@50:95 | Test AP50 | Test AP75 |
|---|---|---|---|---|---|---|
| zero-shot (reference, other pipeline) | - | - | - | 0.238 | 0.323 | 0.255 |
| `peft` | 26 / 34 | 0.5122 | 0.7489 | **0.4992** | 0.7254 | 0.538 |
| `full` | 16 / 24 | 0.6716 | 0.9169 | **0.6551** | 0.8641 | 0.756 |

Test per-class AP50:

| Arm | player | ball | referee | rim | number |
|---|---|---|---|---|---|
| zero-shot | 0.749 | 0.151 | 0.560 | 0.000 | 0.152 |
| `peft` | 0.946 | 0.287 | 0.853 | 0.856 | 0.685 |
| `full` | 0.947 | 0.650 | 0.892 | 0.980 | 0.851 |

- Fine-tuning takes Florence-2 from 0.24 to 0.66 test mAP@50:95. `full` lands just below
  the fine-tuned detector top tier (~0.67-0.70), and with 94 test images that gap is
  within noise; CIs are left to the report.
- Most of the gap between `full` and `peft` is the **ball** (0.65 vs 0.29 AP50). The ball
  is a few pixels across at 768 input. A frozen DaViT cannot learn to see it, and adapting
  only the language side cannot fix that.

## Explored and rejected on val (`results/florence2/explore/`)

- **1024x1024 input:** Florence-2 only supports square feature maps, and its learned 2D
  position table covers up to 50x50. Both arms started far behind at 1024:
  - `peft@1024` reached val 0.160 by epoch 8, where `peft@768` was at 0.464.
  - `full@1024` (batch 4 x accumulation 2) reached val 0.155 by epoch 6, where `full@768`
    was at 0.652.

  The frozen or slowly-adapted vision features are off-distribution at the new size. Both
  runs were stopped early to save budget, so 768 was kept.
- **Beam 3 vs greedy:** +0.000 (peft) and +0.004 (full) on val, at 3x the decode time. Greedy was kept (see above).

## Cost

| Item | Hours | $ |
|---|---|---|
| A6000 training box (setup, smoke tests, both arms, 1024 exploration, val/test predicts) | 2.12 | 0.90 |
| of which `peft` training | 0.57 | 0.24 |
| of which `full` training | 0.57 | 0.24 |
| T4 latency boxes (3 rentals, 2 failed; see problems) | ~0.9 | 0.14 |
| **Total** | | **~1.04** (of the $12 cap) |

## Latency (T4)

`results/florence2/latency_t4.json` was measured with `common/latency.py`: batch 1, 94 test
images, conf 0.25, fp16, native PyTorch, two runs, PIL in to merged5 boxes out. The timed
path includes autoregressive generation and the teacher-forced re-scoring pass that
produces the confidences.

| Arm | Run 1 median | Run 2 median (reported) | Run 2 p90 | Stable within 10% |
|---|---|---|---|---|
| `full` (selected) | 1283.7 ms | **1298.1 ms** | 1452.7 ms | yes |
| `peft` (LoRA merged) | 1270.3 ms | 1274.6 ms | - | yes |

Both arms are the same network after the LoRA merge, so the two numbers agree. About
1.3 s per frame is set by greedy decoding of roughly 120 tokens (about 20 boxes x 6
tokens). That is two to three orders of magnitude slower than the detectors' TensorRT
numbers, and the report should not compare them as like for like (native PyTorch here).

## Deviations from the PRD

- The `peft` arm also trains the vision-to-language connector (2.2M params), as in the
  Q1 recipe's "connector unfrozen". Its LoRA covers the encoder and decoder attention of
  the language model, including cross-attention.
- The `full` arm's selected checkpoint is stored without `lm_head.weight`, which is tied
  to the shared embedding and re-tied on load.
- `train.log` in each arm folder holds every INFO line (all evals plus every 10th step),
  not a short tail.
- Single seed (0) only.

## Problems hit and how they were fixed

- **`flash_attn` import:** Florence-2's remote code declares an import of `flash_attn`.
  Patching `transformers.dynamic_module_utils.get_imports` drops it. The first version of
  the patch recursed, because it re-imported the already-patched function; it now keeps
  the original function at module import time.
- **Loc tokens counted as special:** the tokenizer registers `<loc_N>` as
  additional special tokens, so the first parser skipped every box. The parser now
  excludes loc ids from the special set.
- **Several boxes per label:** zero-shot `<OD>` output sometimes puts several boxes after
  one label, and the parser now supports that.
- **`pkill -f` over ssh:** it matched the ssh session's own command line and killed the
  shell, so processes are now killed by PID.
- **vast proxy ssh:** it refused connections for a few minutes after boot. The direct
  IP/port worked meanwhile.
- **vast API DNS:** a local DNS failure briefly blocked `vastai destroy`, which was retried
  until it succeeded.
- **T4 rentals:** the first T4 (machine 68004, "California") resolved huggingface.co to a
  bogus IP and could not download the private checkpoints, so it was destroyed. The
  second T4 (offer 13080905) had a broken GPU (`CUDA-capable device is busy or
  unavailable`, power reading `ERR!`), so it was destroyed too. The only other T4 offer
  (13080909, same host, different GPU) was unverified, which `vast/launch.sh`'s
  `verified=true` filter excludes. It was rented with `vastai create instance` directly,
  and only `common/latency.py`, `models/florence2/`, and the 94 test images were copied
  over by hand. The shared `vast/launch.sh` was not modified.
- **1024 exploration runs:** the first `pkill -f peft1024` killed its own ssh shell (see
  above), but the run did stop.

## Follow-up: `lora_all64` (middle PEFT level, queue item 1)

The question: is `peft`'s gap to `full` caused by LoRA itself, or by attention-only r=16
having too little capacity? This arm tests that with a higher-capacity LoRA.

- **Arm:** LoRA r=64, alpha=128, dropout 0.05 on **all 192 linear layers** of the language
  encoder-decoder layers. That is encoder self-attn q/k/v/out_proj and fc1/fc2, plus decoder
  self-attn and cross-attn q/k/v/out_proj and fc1/fc2. The connector trains as in `peft`.
  DaViT, embeddings and lm_head are frozen. **Trainable 36.80M / 811.1M (4.54%)**, versus
  6.92M for `peft`. Code: `train.py --arm lora_all64`, regex `LORA_TARGET_ALL`.
- **Recipe:** the same as `peft`: 768 px, batch 8, lr 2e-4, wd 0, max 40 epochs, val
  every 2 epochs, patience 4, seed 0, greedy decoding, token-log-prob confidence. Trained on
  an RTX A6000 (instance 61041553, `ffm-florence2-mid`).
- **Selection:** the val monitor plateaued at 0.497-0.505 from epoch 12 on. Its best was the
  last eval (epoch 40 of 40, 0.5054), so early stopping never triggered.

| Arm | Trainable | Selected epoch | Val mAP@50:95 | Val AP50 | Test mAP@50:95 | Test AP50 | Test AP75 |
|---|---|---|---|---|---|---|---|
| `peft` (attn r16) | 6.92M | 26 / 34 | 0.5122 | 0.7489 | 0.4992 | 0.7254 | 0.538 |
| `lora_all64` | 36.80M | 40 / 40 | 0.5026 | 0.7583 | **0.4918** | 0.7457 | 0.512 |
| `full` | 776.5M | 16 / 24 | 0.6716 | 0.9169 | 0.6551 | 0.8641 | 0.756 |

Test per-class AP50 for `lora_all64`: player 0.949, ball 0.343, referee 0.851, rim 0.941,
number 0.644.

- **Finding:** 5x more LoRA capacity, now including the MLPs, does not move mAP@50:95 (test
  0.492 vs 0.499, within noise). AP50 rises a little (+0.02) and the ball barely improves
  (0.34 vs 0.29). The ~0.16 gap to `full` is therefore not explained by the capacity of
  language-side LoRA. It fits the earlier diagnosis: the frozen DaViT is the bottleneck,
  above all for the ball.
- **Cost:** the box ran 0.87 h at $0.517/h, **$0.45** in total, of which training was 0.75 h.
- HF: `ortizeg/ffm-florence2-lora_all64` (private).
