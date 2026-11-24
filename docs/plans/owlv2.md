# OWLv2 fine-tuning (slug `owlv2`)

## Model and size

`google/owlv2-large-patch14-ensemble` (ViT-L/14 + CLIP text tower, 437.6 M params). This is the
checkpoint the zero-shot row uses (`vlm_zeroshot.yaml`), with the same five prompts:
`basketball player`, `basketball`, `referee`, `basketball hoop`, `jersey number`. The
prompt index is the merged5 eval id, so the fine-tuned rows sit on the same model and the
same vocabulary as the zero-shot row. The base size was not run, because large fit easily
in budget.

Input: the model's native resolution. For large/14 that is **1008x1008** (72x72 = 5184
tokens), not the 960 the brief named; 960 is the base/16 size. The processor pads
bottom/right to a square and then resizes, so pixel boxes are `normalised * max(W, H)`.
That is what transformers' `_scale_boxes` does in the zero-shot adapter (transformers
4.51.3 on both sides). The 1920x1080 frames become 1920x1920 padded, so the model sees
0.525x scale.

## Arms

| Arm | Trainable | Params | Fraction |
|---|---|---|---|
| `peft` | detector `layer_norm`, `class_head` (dense0, logit_shift, logit_scale), `box_head`, `objectness_head` | 4,994,823 | 1.14% |
| `full` | `peft` + the whole vision tower (patch/pos embeddings, pre-LN, 24 encoder layers, post-LN) | 313,220,871 | 71.6% |

The text tower stays frozen in both arms (the remaining 28%), and the five prompt
embeddings are computed once from the pretrained text tower and held fixed.

## Recipe

HF ships no OWLv2 training loss, so `models/owlv2/owl.py` implements the OWL-ViT/DETR set
loss: Hungarian matching per image (scipy `linear_sum_assignment`; cost = 2 x focal-class
+ 5 x L1 + 2 x GIoU over all 5184 tokens), then sigmoid focal classification (alpha 0.25,
gamma 2) over the 5 text queries for every token, plus L1 + GIoU on matched tokens, plus a
focal objectness loss (matched = 1). All terms are normalised by the number of GT boxes,
with weights cls 2, L1 5, GIoU 2, obj 1. The heads run in fp32.

- Data: merged5 `train` (464 images). Augmentation is a horizontal flip with p = 0.5,
  applied to the image before the processor pads it, so padding stays bottom/right as at
  inference. Processor outputs for the original and flipped train images are cached once
  (`cache.py`).
- Optimiser: AdamW, 5% linear warmup then cosine to 0, gradient clip 1.0, seed 0.
- `peft`: the frozen backbone makes the tokens constant. They are cached once (fp32
  forward, stored fp16, both flips), so the heads train in seconds per epoch. Batch 8.
  Head-lr sweep on val (60 epochs unless noted, eval every 2 epochs):

  | lr (heads) | best val mAP (monitor) | epoch |
  |---|---|---|
  | 1e-4 | 0.5236 | 54 |
  | 3e-4 | 0.5345 | 58 |
  | **1e-3** | **0.5570** | **58** |
  | 1e-3 (120 ep) | 0.5531 | 92 |
  | 3e-3 | 0.5523 | 60 |

  Selected: lr 1e-3, 60 epochs, the epoch-58 checkpoint, wd 1e-4. The 3e-5 run was
  cancelled because the trend was clear. Histories are in `results/owlv2/peft/sweep/`.
- `full`: 12 epochs, batch 4, head lr 1e-4, vision-tower lr 5e-6, wd 1e-4 (heads) and
  0.05 (tower), bf16 autocast on the tower, gradient checkpointing, eval every epoch.
  Only one configuration was run (see the deviations section).
- Selection: best val mAP@50:95 (pycocotools monitor, maxDets 300) over evals, and on the
  same val choice whether to apply class-wise NMS 0.5. No NMS won in every case, which is
  expected from one-to-one matching. The monitor agrees with `common/score.sh` to within
  0.0004 (peft val: monitor 0.5570, official 0.5573).
- Predictions (`predict.py`): PIL RGB -> `Owlv2Processor` -> fp32 forward -> sigmoid score
  per (token, class) >= 0.01, top 300 per image -> boxes x max(W, H), clipped. Test was
  predicted once per arm, after selection.

## Results (merged5, `common/score.sh`, seed 0)

| Row | val mAP@50:95 | test mAP@50:95 | test AP50 | test AP50 player / ball / referee / rim / number |
|---|---|---|---|---|
| Zero-shot (published row: 2x2 tiles + full frame, NMS 0.5) | 0.2875 | 0.3148 | 0.476 | 0.901 / 0.583 / 0.388 / 0.002 / 0.505 |
| Zero-shot, this pipeline (full frame, no tiling; monitor) | 0.2477 | n/a | n/a | n/a |
| **`peft`** (heads only, 1.1% of params) | 0.5573 | **0.5408** | 0.884 | 0.971 / 0.799 / 0.953 / 0.823 / 0.874 |
| **`full`** (vision tower + heads, 71.6%) | 0.6235 | **0.6121** | 0.930 | 0.976 / 0.886 / 0.984 / 0.883 / 0.919 |

Fine-tuning roughly doubles the zero-shot number. `peft` moves the rim from 0.002 to 0.82
AP50 and the referee from 0.39 to 0.95. The rim and the referee are the classes whose
prompt meaning differs most from this dataset's labelling. `full` adds about 0.07 on top,
mostly through box tightness (test mAP75 0.606 to 0.696) and the ball. On 94 test images
from 3 clips, `full` at 0.612 sits below the fine-tuned top tier (about 0.67 to 0.70) and
just above the weakest fine-tuned medium detector (0.581). Neither gap was CI-tested here;
the report's clip-clustered bootstrap is what settles that.

### Extra seeds (PRD step 4)

| Arm | seed | val | test |
|---|---|---|---|
| peft | 0 | 0.5573 | 0.5408 |
| peft | 1 | 0.5563 | 0.5395 |
| peft | 2 | 0.5558 | 0.5414 |
| full | 0 | 0.6235 | 0.6121 |
| full | 1 | 0.6473 | 0.6381 |

`peft` is very stable across seeds: test spread 0.002. `full` is not: seed 1 beats seed 0
by 0.026 on test (0.638 against 0.612), with val ranking the same way. That puts `full` at
0.61 to 0.64, within reach of the lower end of the fine-tuned top tier. The headline row
stays seed 0, as the protocol says, but the report should quote the seed spread. There was
no `full` seed 2, for time (about 3.4 h per seed on the A6000). The seed runs are in
`results/owlv2/seeds/` and were not pushed to HF.

## Latency (T4, `common/latency.py`, `results/owlv2/latency_t4.json`)

Median **1826 ms** (run 1 1695 ms, run 2 1826 ms; within 10%, so run 2 is reported). That
is batch 1, conf 0.25, PIL in to boxes out, fp16 vision tower with fp32 heads, native
PyTorch. It was timed with the `peft` checkpoint. `full` has the identical graph and
parameter count, so the number applies to both arms. Breakdown
(`latency_breakdown_t4.json`, same T4): the HF `Owlv2ImageProcessor` takes a median 600 ms
(numpy/scipy pad + anti-aliased resize, single CPU process), and the ViT-L/14 forward at
1008 (5184 tokens, eager attention in transformers 4.51.3) plus decode takes 1225 ms. A
GPU preprocessing path and SDPA/flash attention would cut both a lot, but that is a
deployment change and was not measured.

## Cost

| Item | Hours | $/h | $ |
|---|---|---|---|
| A6000 box `ffm-owlv2` (cache, peft sweep, full seed 0, peft seeds 1-2, full seed 1) | 7.74 | 0.578 (0.535 GPU + storage) | 4.47 |
| T4 #1 (California, DNS broken for huggingface.co, destroyed unused) | ~0.15 | 0.127 | 0.02 |
| T4 #2 (Czechia, GPU "busy or unavailable", destroyed unused) | ~0.15 | 0.149 | 0.02 |
| T4 #3 (latency run) | ~1.0 | 0.127 | 0.13 |
| **Total** | | | **about 4.64** (budget 12) |

Seed-0 attribution (in `meta.json`): `peft` about $0.32 (token cache plus the sweep runs
that did not overlap `full`), `full` about $1.87 (3.4 h, partly sharing the GPU with peft
sweeps).

## Deviations from the PRD / brief

1. **Input 1008, not 960.** 1008 is OWLv2-L/14's native size. 960 is base/16.
2. **No tiling.** The zero-shot row runs 2x2 tiles plus the full frame. The fine-tuned
   rows train and predict on the full frame only, which is the model's native single
   pass. Untiled zero-shot in this exact pipeline is val 0.2477, against 0.2875 tiled.
3. **Decoder.** Every (token, class) pair is a candidate (sigmoid >= 0.01, top 300),
   rather than HF's argmax-class-per-token post-process, and there is no NMS (class-wise
   NMS 0.5 was evaluated on val at every checkpoint and never won). Boxes are mapped to
   pixels exactly as the zero-shot adapter does (`x max(W, H)`).
4. **Own loss implementation.** transformers has no OWLv2 loss, so `owl.py` implements
   the scenic-style set loss. The objectness head is trained but not used for scoring,
   matching HF's post-process.
5. **`full` was a single configuration.** Head lr 1e-4 and tower lr 5e-6 were chosen
   before the peft sweep showed that heads like 1e-3. Its best epoch was the last one, so
   a longer or higher-head-lr `full` run might score higher. Test had already been
   predicted, so no further `full` configuration was tried (protocol).
6. **`peft` also trains the detector's final `layer_norm`** (2k params), as the brief
   allowed.
7. **Text tower frozen in `full`** (the brief's definition). The prompt embeddings are fixed.
8. **The latency checkpoint was copied box-to-box, not pulled from HF.** The first T4's
   DNS resolved huggingface.co to a wrong IP, so the `peft` HF dir was streamed from the
   A6000 box. It is the same files that were pushed to `ortizeg/ffm-owlv2-peft`.

## Problems hit and fixes

- The cache assumed 960x960 and crashed on the 1008 tensors. Fixed by sizing the memmap
  from the first processor output.
- pycocotools 2.0.11 `summarize()` hard-codes maxDets=100 and returned -1 with maxDets
  [1,10,300]. The monitor now reads `eval['precision']` directly. It matches
  `common/score.sh` within 0.0004.
- `pkill -f <pattern>` over ssh matched the ssh command's own bash and killed the
  session. Work now goes through small scripts on the box (`/workspace/bg.sh`,
  `switch.sh`).
- Two bad T4 hosts (DNS hijack of huggingface.co, unusable GPU). Destroyed each within
  minutes; the third worked.
- The peft train tokens (9.9 GB fp16) moved to pinned CPU RAM (`--tokens-on-cpu`) so peft
  sweeps could share the GPU with the `full` run (35 GB peak at batch 4).

## Artifacts

- Code: `models/owlv2/` (`owl.py` loss/decode, `cache.py`, `train.py`, `predict.py`,
  `push_hf.py`, `latency.py`, `latency_breakdown.py`, `make_meta.py`, `UPSTREAM`).
- `results/owlv2/{peft,full}/{valid.json,test.json,meta.json,train.log,valid_metrics.json,test_metrics.json,summary.json,history.json}`,
  `results/owlv2/peft/sweep/`, `results/owlv2/seeds/`, `results/owlv2/latency_t4.json`,
  `results/owlv2/latency_breakdown_t4.json`.
- HF (private): `ortizeg/ffm-owlv2-peft`, `ortizeg/ffm-owlv2-full`. Each holds a full
  `Owlv2ForObjectDetection` dir plus `ffm_owlv2.json` (recipe and NMS choice).

## Round 2 (E4 `mid`, done)

Ran on vast 61098063 (RTX A6000, $0.526/h), on-box finisher `models/owlv2/run_mid.sh`; FINISHED
20:58 UTC, box destroyed. ~4.6 h, ~$2.42. Checkpoint: private HF `ortizeg/ffm-owlv2-mid` (private verified).

- Arm `mid`: the selected `peft` config (heads + detector final LN, head lr 1e-3, wd 1e-4,
  batch 8, 60 epochs, eval every 2 epochs) plus the last 6 of the 24 ViT encoder layers (18-23)
  and the vision post-LN at lr 5e-6, wd 0.05 (the `full` tower settings). The text tower is frozen.
  **80,574,215 / 437,610,760 trainable (18.41%)**. Seed 0.
- Implementation: the frozen prefix (embeddings, pre-LN, layers 0-17) is constant, so its output
  is cached once (`cache.py --prefix-layers 18`: fp32 forward stored as fp16, like the peft tokens).
  `owl.vision_prefix` + `owl.vision_suffix` reproduce `owl.backbone_tokens` exactly (max abs
  diff 0.0, checked on the box). The suffix trains under bf16 autocast with checkpointing, in
  4-image chunks: one 8-image batch OOMs in the eager fp32 softmax. The heads and the loss see the
  whole batch, so this is still batch 8. Eval and predict run in fp32.
- Results (seed 0, selected epoch 48 of 60 on val, 3,480 optimizer steps): **val mAP@50:95 0.5402
  (mAP@50 0.8928), test 0.5089 (mAP@50 0.8636)**. Ladder on test: peft 0.5408 / mid 0.5089 /
  full 0.6121. Unfreezing the last 6 layers at the `full` tower lr did not help; mid sits below peft
  on test (single seed, 94 images, so read it as no gain rather than a real drop).
  Artifacts: `results/owlv2/mid/{valid,test}.json, *_metrics.json, meta.json, train.log, history.json}`.

## TensorRT fp16 on T4 (`results/owlv2/latency_trt_t4.json`)

TensorRT 10.3.0, fp16, static batch 1, input 1x3x1008x1008. The engine covers the ViT-L/14
vision tower, the layer norm, the class head scored against the 5 fixed prompt embeddings
(baked in as constants), the box head, and the box decode, so it outputs boxes and scores.
Pre-processing stays outside the engine. Scripts are in `models/owlv2/trt/`.

- GPU compute (`common/trt_time.py`): median 423.1 / 425.0 ms (p99 478.3 / 430.2) over two runs; reported **425 ms**.
- End to end (94 test images, PIL in to boxes out): **506 ms** median (p90 514) with cv2
  pre-processing (`fast_pre.py`), and 1022 ms with the HF `Owlv2ImageProcessor`. Stage
  medians: cv2 pre 65 ms, HF pre 468 ms, engine incl. H2D/D2H 415 ms, decode 0.3 ms.
  For comparison, native PyTorch takes 1826 ms.
- Val mAP50-95: PyTorch 0.6235, TRT fp16 0.6193 with HF pre-processing (−0.42 pt) and 0.6185
  with cv2 pre-processing (−0.50 pt). Neither drop exceeds 0.5 pt, so the fp32-norm rerun was not run.
