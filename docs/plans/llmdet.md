# LLMDet: fine-tuning on merged5

## Model and size

**LLMDet-large** (`iSEE-Laboratory/llmdet_large`, Swin-L, 343.05M params, Apache-2.0). This is
the same checkpoint as object-detection-eval's zero-shot `llmdet` row (test 0.388 mAP@50:95, the
best open-weights zero-shot row). It also uses the same prompt, the bare class names
`player . ball . referee . rim . number .`, so the report can put zero-shot and fine-tuned side by
side for one model.

Code path: the HF transformers port (`MMGroundingDinoForObjectDetection`, transformers 4.57.1)
with its built-in Grounding-DINO loss (Hungarian matching, sigmoid focal loss over text tokens,
L1 + GIoU, decoder auxiliary losses and two-stage encoder losses). The training loop is our own
(`models/llmdet/train.py`). The upstream mmdet repo was not cloned. See `models/llmdet/UPSTREAM`.

## Arms

| Arm | Trainable | Params trainable / total |
|---|---|---|
| `peft` | Swin-L backbone and BERT text encoder frozen (eval mode). Everything else trains: input projections/neck, the fusion encoder (deformable + text + bi-directional fusion layers), decoder, query embeddings, text projection, class/box heads, two-stage encoder heads | 38.96M / 343.05M (11.4%) |
| `full` | Everything. Backbone and text encoder at 0.1x lr, AdamW wd 0.05, Swin drop-path linear 0 to 0.2 | 343.05M / 343.05M (100%) |

## Recipe (both arms, seed 0)

- Data: merged5 `train` (464 images). Horizontal flip p=0.5. Multi-scale short side 480 to 800
  in steps of 32, long side capped at 1333. This is LLMDet/Grounding-DINO's own train/test
  resize. Test at short side 800 / cap 1333.
- AdamW lr 1e-4. Weight decay 1e-4 (peft) or 0.05 (full). Cosine schedule over 20 epochs with
  200 warmup steps, floor 1% of lr. Grad clip 0.1. bf16 autocast. Effective batch 4 (2 x accum 2).
- Multi-scale deformable attention runs on the compiled CUDA kernel
  (`kernels-community/deformable-detr`, in fp32), not HF's pure-PyTorch version (see Problems).
- Selection: val mAP@50:95 every epoch, measured with pycocotools as a monitor (it agreed with
  the official scorer to within 0.0005). The best epoch goes to `best/`.
- **Early stop** (the lead's rule): stop when val mAP has not improved for 5 consecutive epochs,
  or at epoch 20 (`--epochs 20 --patience 5`).
- Decode: closed-set. Per-class score is the mean sigmoid over that class's prompt tokens. Keep
  the top 300 (query, class) pairs with score >= 0.01. No NMS. Confidences are the model's real
  scores.
- Test was predicted once per arm, with the val-selected checkpoint.

## Results (official scorer, `common/score.sh`)

| Row | Val mAP@50:95 | Test mAP@50:95 | Test mAP@50 | Selected epoch / run |
|---|---|---|---|---|
| Zero-shot LLMDet-large (2x2 tiles, ODE row) | 0.359 | 0.388 | 0.506 | n/a |
| **peft**, seed 0 | **0.7393** | **0.7756** | 0.9713 | 13 / 18 (patience stop) |
| **full**, seed 0 | 0.7391 | **0.7851** | 0.9706 | 17 / 20 (epoch cap) |
| peft, seed 1 | 0.7306 | 0.7695 | 0.9706 | 18 / 20 (epoch cap) |

Test per-class AP50:

| Arm | player | ball | referee | rim | number |
|---|---|---|---|---|---|
| peft | 0.976 | 0.927 | 0.988 | 0.998 | 0.968 |
| full | 0.979 | 0.919 | 0.990 | 1.000 | 0.965 |

Both arms land well above the fine-tuned top tier (YOLO26m / DEIM-M / YOLOX-M, about 0.67 to
0.70 test). The two arms are tied on val (0.7393 vs 0.7391), so peft is the val-selected arm. Its
8x smaller trainable set gets within 0.01 test mAP of full. The usual caveat applies: 94 test
images from 3 clips, and the gap between arms is well inside the noise. Clip-clustered CIs
against the detectors still need to be computed in object-detection-eval. Seed variance for peft
is small next to the SmolVLM2 precedent: seed 1 gives 0.7695 test (0.7306 val) against seed 0's
0.7756, a spread of 0.006. The full arm's 0.785 sits within noise of that. The per-epoch val
curves are in `results/llmdet/<arm>/meta.json` (`val_history`). Val passes 0.70 by epoch 3 in
both arms, so most of the gain comes almost immediately.

## Latency (T4, `common/latency.py`)

Batch 1, conf 0.25, PIL in to boxes out, native PyTorch with fp16 autocast (weights in fp32,
deformable-attention kernel in fp32), input 800x1333 (1333x750 for these 1920x1080 frames).

| Arm | Run 1 median | Run 2 median (reported) | p90 | Stable |
|---|---|---|---|---|
| peft | 755.8 ms | **734.9 ms** | 743.7 ms | yes |
| full | 735.4 ms | 743.5 ms | | yes |

That is roughly 0.74 s per frame. It is two orders of magnitude slower than the fine-tuned
detectors' TensorRT numbers, and offline-only on a T4. No quantization was needed (the weights
are about 1.4 GB). See `results/llmdet/latency_t4.json`.

## Cost

| Item | Box | Hours | $ |
|---|---|---|---|
| Training box (setup, smoke tests, aborted first launch, both arms concurrently, seed 1) | A100 80GB PCIe, $0.894/h | about 3.2 (05:21 to 08:32 UTC) | about 2.85 |
| T4 latency (both arms) | Tesla T4, about $0.10/h | about 0.35 | about 0.04 |
| **Total** | | | **about $2.9** (cap $12) |

The `train_hours` figure in each meta.json is that run's wall-clock time on the shared GPU. The
`cost_usd_train_compute` values therefore overlap and should not be summed. Use this table.

## Deviations from the PRD / brief

- **HF port instead of the upstream mmdet repo.** Same weights. Inference matches the zero-shot
  row's code path.
- **No tiling at test.** The zero-shot row used 2x2 tiles. The fine-tuned rows run a single pass
  at 800/1333, because fine-tuning makes small `ball`/`rim` objects learnable without tiling.
- **Resolution 800x1333**, not native 1080p. Batch-4 training at 1080p ran out of memory on
  80 GB.
- **Early stop**: the lead's manual rule (5-epoch patience / 20-epoch cap), with a 20-epoch
  cosine schedule. This replaces the original 36-epoch / patience-10 plan.
- **Effective batch 4** via 2 x 2 gradient accumulation, so both arms fit on one A100 at once.
- Seed 1 was started for peft while full was still at epoch 16. At that point peft led on val
  (0.7388 vs 0.7355 monitor). Full later reached 0.7385, and the final official val is
  0.7393 vs 0.7391, so peft is still the val-selected arm.
- HF repos: `ortizeg/ffm-llmdet-peft`, `ortizeg/ffm-llmdet-full`, `ortizeg/ffm-llmdet-peft_s1`
  (all private).

## Problems hit and fixes

1. **`vast/launch.sh` lost SSH mid-copy** ("tar: Write error"). I redid the data/repo/token
   copy and `prepare_data.py` by hand. The shared helper was not edited.
2. **`pip install accelerate` pulled torch 2.15 (cu132)**, which broke torchvision (`operator
   torchvision::nms does not exist`). I reinstalled torch 2.5.1 / torchvision 0.20.1 cu124 and
   uninstalled accelerate, which isn't needed.
3. **OOM at batch 4 even at 800px.** HF's pure-PyTorch `MultiScaleDeformableAttention` stacks
   every sampling value. Fix: `kernels.kernelize(..., Mode.TRAINING)` swaps in the CUDA kernel.
   The kernel needs one dtype for all inputs under autocast, so a wrapper runs it in fp32
   (`llmdet_common._fp32_deform_attn`). Memory: peft 27 GB, full 44 GB at batch 2.
4. `scipy` was missing for the Hungarian matcher. Installed it.
5. Logits are padded to 256 text tokens, so the decode label map slices to the prompt length.
6. **A watcher bug killed the first launch.** The auto-finish watcher grepped `^DONE`, which
   matched pycocotools' `DONE (t=...)` output. It killed both trainers at epoch 3/2 and started
   predicting. I stopped it before any test dump was written, and test was never predicted for
   that launch. Both arms were restarted from scratch. The check is now `^DONE best_epoch`.
   Separately, `pkill -f <pattern>` can match the shell that runs it. The seed-1 watcher uses a
   bracketed pattern (`[t]rain.py ...`) for that reason.

## Files

- `models/llmdet/`: `llmdet_common.py` (load/kernel/preprocess/decode), `train.py`,
  `predict.py`, `latency.py`, `make_meta.py`, `auto_finish.sh` (on-box early-stop watcher
  plus predict and HF push), `run_arms.sh`, `watch_s1.sh`, `UPSTREAM`.
- `results/llmdet/{peft,full,peft_s1}/`: `valid.json`, `test.json`, `meta.json`, `train.log`,
  `history.json`, `valid_metrics.json`, `test_metrics.json`. Also `results/llmdet/latency_t4.json`.

## Seed 2 (follow-up queue item 4)

Identical `peft` recipe, `--seed 2`, alone on its own A100 80GB PCIe (`ffm-llmdet-s2`, $0.889/h, ~0.8 h train, ~$0.9 total). Ran the full 20 epochs (best at 20). Test predicted once by the on-box finisher; scored locally with `common/score.sh`. Private HF: `ortizeg/ffm-llmdet-peft_s2`. Box destroyed 04:32 EST.

| peft seed | Val mAP@50:95 | Test mAP@50:95 |
|---|---|---|
| 0 | 0.7393 | 0.7756 |
| 1 | 0.7306 | 0.7695 |
| 2 | 0.7345 | 0.7856 |
| mean ± sd | 0.735 ± 0.004 | 0.777 ± 0.008 |

Seed spread on test (1.6 pt range) is smaller than the gap to YOLO26m (0.716), but larger than the peft-vs-full gap (0.785 full), so the two arms are indistinguishable.

## Round 2

Experiments from `docs/plans/round2.md`: E3 clip-grouped data scaling of the `peft` arm, E4 the
middle light level `mid`. Seed 0, one vast box per run, round-1 code and pins unchanged
(torch 2.5.1+cu124, transformers 4.57.1). Select on val; test predicted once per run, from `best/`.

E3 epoch cap = ceil(2320 / steps_per_epoch), so the cap equals the full run's 20 x 116 optimizer
steps; min epochs = ceil(0.6 x 2088 / steps_per_epoch) (>= 60% of full seed-0 peft steps).

### E3 data scaling (`peft`, 38.96M trainable)

| Run | Subset | Images (fraction) | Cap | Epochs run | Selected | Opt. steps | Val mAP@50:95 | Test mAP@50:95 | Test mAP@50 |
|---|---|---|---|---|---|---|---|---|---|
| peft_frac25_d0 | frac25_draw0 | 163 (0.351) | 58 | 36 | 31 | 1458 | 0.7149 | 0.7570 | 0.9334 |
| peft_frac25_d1 | frac25_draw1 | 141 (0.304) | 67 | 39 | 34 | 1365 | 0.6857 | 0.6990 | 0.9405 |
| peft_frac50_d0 | frac50_draw0 | 254 (0.547) | 37 | 28 | 23 | 1778 | 0.7284 | 0.7792 | 0.9571 |
| peft_frac50_d1 | frac50_draw1 | 250 (0.539) | 38 | 21 | 12 | 1312 | 0.7203 | 0.7517 | 0.9535 |
| peft (round 1, seeds 0/1/2) | full | 464 (1.0) | 20 | — | — | 2088 (s0) | 0.7393 / 0.7306 / 0.7345 | 0.7756 / 0.7695 / 0.7856 | 0.9713 / 0.9706 / 0.9695 |

Fractions are of images (clip-grouped subsets do not hit 25/50% exactly). The 25% draws differ by
5.8 test points, so subset draw variance is as large as the data effect at 25%.

### E4 light-level ladder (full data, seed 0)

| Arm | Trainable / total | Epochs run | Selected | Opt. steps | Val | Test mAP@50:95 | Test mAP@50 |
|---|---|---|---|---|---|---|---|
| peft | 38.96M / 343.05M | — | — | 2088 | 0.7393 | 0.7756 | 0.9713 |
| mid | 100.40M / 343.05M | 20 (cap) | 15 | 2320 | 0.7387 | 0.7725 | 0.9715 |
| full | 343.05M / 343.05M | — | — | — | 0.7391 | 0.7851 | 0.9706 |

`mid` buys nothing over peft: val is a tie with peft and full, test within the peft seed spread.

### Cost

| Run | Box | GPU | $/h | Train h | Train $ |
|---|---|---|---|---|---|
| peft_frac25_d0 | 61097984 | A40 48GB | 0.502 | 0.949 | 0.48 (box 1.23 h, ~$0.62) |
| peft_frac25_d1 | 61097985 | RTX 5880 Ada 48GB | 0.556 | 0.582 | 0.32 |
| peft_frac50_d0 | 61097982 | RTX 6000 Ada 48GB | 0.622 | 0.594 | 0.37 |
| peft_frac50_d1 | 61098082 | RTX 6000 Ada 48GB | 0.622 | 0.438 | 0.27 |
| mid | 61097983 | A100 SXM4 80GB | 1.100 | 0.765 | 0.84 (box 1.23 h, ~$1.36) |

All five boxes destroyed. Checkpoints in private HF repos `ortizeg/ffm-llmdet-<run>` for each run above.

### Code changes

`train.py` gains `--train-root` (subset training data), `--min-epochs`, and the `mid` arm;
`auto_finish.sh` takes cap/min-epoch args; new `run_r2.sh` (launch train + finisher) and
`setup_box.sh`; `make_meta.py` records round, subset id and actual image fraction.

## TensorRT fp16 on T4

The `peft` arm (seed 0, `ortizeg/ffm-llmdet-peft`) was built as a TensorRT 10.3 fp16 engine (pip
`tensorrt-cu12==10.3.0`) on a vast T4 and timed the same way as the published detector table:
GPU compute with device-resident IO, the `trtexec --noDataTransfers` equivalent. The `full` arm
has the same architecture, so its compute is the same. Full numbers are in
`results/llmdet/latency_trt_t4.json`, and the per-variant dumps, metrics and logs are in
`results/llmdet/trt/`.

| Engine (T4, TRT 10.3) | GPU compute median / p99 (ms) | End-to-end median / p90 (ms) | Val mAP@50:95 | Δ vs PyTorch |
|---|---|---|---|---|
| PyTorch fp16 autocast (reference) | — | 734.9 / 743.7 | 0.7393 (bf16) | — |
| **fp16, MSDA plugin (reported)** | **334.8 / 338.1** | **344.4 / 346.3** | **0.7271** | **−1.22** |
| fp16, MSDA plugin + LN/softmax fp32 | 362.9 / 366.2 | — | 0.7253 | −1.40 |
| fp16, deformable/fusion/decoder fp32 | 392.7 / 397.2 | — | 0.7262 | −1.31 |
| fp16, Swin-L backbone fp32 | 351.4 / 354.0 | — | 0.7297 | −0.96 |
| fp16, GridSample (no plugin) | 1454.4 / 1461.2 | — | 0.7339 | −0.54 |
| fp32, MSDA plugin (diagnostic) | 1164.9 / 1171.6 | — | 0.7375 | −0.18 |

**Inside the engine:** pixels (1x3x750x1333, already resized and normalised) plus `orig_target_sizes`
go in, and labels, boxes and scores for the top 300 come out. In between: the Swin-L backbone,
the neck, the text projection, the fusion encoder, two-stage query selection, the decoder, the
heads, and the closed-set decode (sigmoid over the prompt tokens, mean per class phrase, top 300
(query, class) pairs, cxcywh to xyxy scaled to the original size and clamped). These stay outside
the engine: PIL decode, the resize/normalise (torch on the GPU, the same code as PyTorch), and the
score threshold (0.01 for the val dump, 0.25 for latency), which runs on the host. **Baked in as
constants:** BERT's output for `"player . ball . referee . rim . number ."`, the token and phrase
masks, and the class-to-token map. The text encoder is not in the engine. All frames are 1920x1080,
so a static 750x1333 input covers every image.

**Result.** The fp16 engine runs at 335 ms GPU compute and 344 ms end to end, about 2.1x faster
than PyTorch fp16 (735 ms). It is still about 50x slower than the published detectors (about
6-7 ms). fp16 costs 1.2 pt of val mAP@50:95, which is over the 0.5-pt bar. mAP@50 is unchanged
(0.974 vs 0.975). The export itself is faithful: the same graph built in fp32 scores 0.7375
(−0.18 pt). I pinned three candidate blocks to fp32 one at a time: the MSDA plugin plus
LayerNorm/softmax, the whole encoder-deformable/fusion/decoder stack, and the backbone. None of
them recovers the loss, so the fp16 error is spread across the network. A full fp32 engine
(1165 ms) is slower than PyTorch. Test was not touched.

**How it was made to work** (scripts in `models/llmdet/trt/`):

1. `export_onnx.py` loads the model without the kernels-community kernel, so it uses HF's
   pure-PyTorch grid_sample MSDA. It swaps the text backbone for a module that returns the
   precomputed BERT output, wraps the model with the in-graph decode, and exports opset 17 on
   CPU. A CUDA export failed in constant folding with a cuda/cpu device mismatch.
2. The first engine (GridSample) parsed and built, but ran at 1454 ms, 2x slower than PyTorch.
   `profile_layers.py` showed that about 1.2 s of that goes to six Myelin gather/select kernels.
   These are the encoder's GridSample over about 47k queries x 5 levels
   (`results/llmdet/trt/gridsample_fp16_profile.json`).
3. `--static` replaces the traced feature-map sizes (Shape→Gather→Range chains) and the phrase-mask
   builder (a NonZero loop) with constants captured in eager mode. Outputs are bit-identical.
   `polygraphy surgeon sanitize --fold-constants` then shrinks the graph from 30.5k to 3.8k nodes
   (12.5k with the plugin, because ORT can't fold through the custom op).
4. `--msda-plugin` exports each `MultiScaleDeformableAttention` as
   `MultiscaleDeformableAttnPlugin_TRT`. That plugin ships in the pip wheel's
   `libnvinfer_plugin`, so no custom build was needed. `check_msda_plugin.py` checks it against
   the PyTorch op (max abs diff 2.4e-7, fp32 and fp16). This cut GPU compute from 1454 to 335 ms.
5. `run_trt.py` builds the engine (the `trt_time.build` flags, plus plugin registration and
   optional `--fp32-layers` pinning), times it with `trt_time.time_engine` (two runs), writes the
   val dump and runs the `common/latency.py` end-to-end protocol through the TRT Python runtime.
   `assemble.py` writes the JSON.

**Deviations.** GPU compute uses 50 warmup and 300 iterations per run (the fp32 diagnostic uses
20 and 100), not 200 and 1000, because one iteration takes 0.35-1.5 s. The two runs agree within
1%. End-to-end timing ran only for the reported engine. Under this load the T4 sits at its 70 W
software power cap (SM clock about 1.3 GHz). Cost: one T4 (`ffm-llmdet-trt`, $0.170/h, about
2.9 h), about **$0.49**, destroyed 19:13 UTC.

**What would unblock fp16 accuracy:** layer-wise fp16 vs fp32 output diffing (Polygraphy
`run --trt --onnxrt --validate` per subgraph, or `--mark all`). This would find where the drift
starts, likely the fusion encoder's 47k-token attention or the two-stage top-900 proposal
selection, where small score changes switch which queries get picked. Another option is a
strongly-typed network with selected fp32 islands. Both need several 5-15 minute rebuilds.

## E5 (640): grounding model at the baselines' input size — 2026-11-18

**Change.** Round 2 E5 (`docs/plans/round2.md`): the round-1 recipe (same lr, cosine, 20-epoch cap,
patience 5, batch 2 x accum 2, peft/full arm definitions, decode thresholds) with ONLY the train
and eval resize changed to **long side 640, aspect kept** (`--long-cap 640`). All frames are
1920x1080, so every image becomes **640x360**. Logged on the boxes: `SHAPE train batch
pixel_values=(2, 3, 360, 640)` and `SHAPE predict {valid,test} pixel_values=(1, 3, 360, 640)`
(recorded in each `meta.json` under `input_shape`). Resize semantics: our `to_pixels` scales by
`min(short/min(h,w), long_cap/max(h,w))`, the same rule as mmcv's `rescale_size` with
`keep_ratio=True` (long edge <= max(scale), short edge <= min(scale)). Upstream's test
`scale=(1333, 800)` is (long cap, short); the 640 equivalent is `scale=(640, 640)`, not `(800, 640)`
(that would give 800x450). Every round-1 train short side (480..800) and the test short side (800)
exceed 360, so the long cap always binds and the multi-scale train jitter collapses to one scale.
Launcher: `models/llmdet/run_e5.sh <run> <arm> <seed>` (train + `auto_finish.sh` with
`PREDICT_ARGS="--long-cap 640"`). Each run on its own A100 80GB; test predicted once per run.

| Run | Val mAP@50:95 | Test mAP@50:95 | Test mAP@50 | Best / epochs run | Native (round 1) val / test |
|---|---|---|---|---|---|
| peft_640, seed 0 | 0.6821 | 0.6962 | 0.9547 | 17 / 20 (cap) | 0.7393 / 0.7756 |
| peft_640, seed 1 | 0.6810 | 0.6967 | 0.9602 | 12 / 17 | 0.7306 / 0.7695 |
| peft_640, seed 2 | 0.6793 | 0.6932 | 0.9572 | 17 / 20 (cap) | 0.7345 / 0.7856 |
| **peft_640, mean ± sd** | **0.6808 ± 0.0015** | **0.6954 ± 0.0019** | 0.9574 | | 0.7348 ± 0.0044 / **0.7769 ± 0.0081** |
| full_640, seed 0 | 0.6841 | 0.6963 | 0.9491 | 17 / 20 (cap) | 0.7391 / 0.7851 |

**Result.** At the baselines' 640 input LLMDet-large loses about **8 pt of test mAP@50:95**:
peft 0.695 ± 0.002 vs 0.777 ± 0.008 native (−8.2 pt), full 0.696 vs 0.785 (−8.9 pt). Full
fine-tuning no longer helps at 640 (0.6963 vs peft 0.6954). mAP@50 falls far less (0.957 vs
0.971), so the loss is mostly localisation at high IoU, plus the small classes: test AP50 for ball
0.894 vs 0.927 and number 0.933 vs 0.968 (peft seed 0, 640 vs native). The seed spread at 640 is
small (sd 0.002), so the gap is far outside seed noise. This supports the resolution explanation
for the grounding model's round-1 lead over the 640 px detectors.

**T4 TensorRT fp16 at 640** (peft_640 seed 0, `models/llmdet/trt/t4_e5.sh`: same export path as
the round-1 reported engine — `--static --msda-plugin`, polygraphy constant folding, TRT 10.3 fp16;
input size via `LLMDET_HW=360,640`, static level sizes 90x160 … 6x10). GPU compute **106.6 ms**
median (two runs 104.9 / 106.6; a first pair right after the build was 90.6 / 101.8, 12% apart,
so it was re-timed and the stable pair is reported), end to end 112.8 ms median (runs 107.0 /
112.8, within 10%). Native 750x1333: 334.8 / 344.4 ms, so 640 is about 3.1x faster, still about
15x the 640 detectors' ~7 ms. TRT val 0.6747 vs PyTorch 0.6821 (−0.75 pt; native was −1.22).
Block `e5_640` in `results/llmdet/latency_trt_t4.json`; dumps/logs `results/llmdet/trt/e5_640_*`.
Test was not touched by TRT.

**Cost.** Four A100 80GB boxes (`ffm-llmdet-e5-<run>`): peft_640_s0 PCIe $0.889/h x 0.70 h,
full_640_s0 SXM4 $1.159/h x 0.66 h, peft_640_s1 SXM4 $1.009/h x 0.81 h, peft_640_s2 SXM4
$1.036/h x 0.86 h; T4 `ffm-llmdet-e5-trt` $0.167/h x 0.86 h. Total about **$3.2**; all destroyed.
Training took 0.38–0.57 h per run (about 1 min/epoch at 640x360 vs about 2.4 min native).
HF (private): `ortizeg/ffm-llmdet-{peft_640_s0,peft_640_s1,peft_640_s2,full_640_s0}`.
Code changes: `train.py` logs one `SHAPE` line per train run and per predicted split;
`auto_finish.sh` passes `$PREDICT_ARGS` to `predict.py`; new `run_e5.sh`, `trt/t4_e5.sh`;
`trt/export_onnx.py` and `trt/run_trt.py` read the input size from `LLMDET_HW` (default 750,1333).

## E6 (640, matched augmentation) — 2026-11-19

**Change.** Round 2 E6 (`docs/plans/round2.md`): E5 (peft, long cap 640 for train and eval, eval
640x360) with round 1's multi-scale jitter restored at the 640 scale. Only `--scales` changes.

**Train scales (the rule's arithmetic).** Our resize is `s = min(short/min(h,w), long_cap/max(h,w))`,
rounded per side. Round-1 eval for a 1920x1080 frame (short 800, long cap 1333):
s = min(800/1080, 1333/1920) = min(0.7407, 0.6943) = 0.6943, so 1333x750 (long side **1333**).
E5/E6 eval: long side **640** (640x360). So **r = 640/1333 = 0.48012**.
Round-1 train short sides 480..800 (step 32) with long cap 1333 gave realized sizes (h x w)
480x853, 512x910, 544x967, 576x1024, 608x1081, 640x1138, 672x1195, 704x1252, 736x1308, and
750x1333 for both 768 and 800 (long cap binds). Rescaled short sides, round(s x r):

| round-1 short | 480 | 512 | 544 | 576 | 608 | 640 | 672 | 704 | 736 | 768 | 800 |
|---|---|---|---|---|---|---|---|---|---|---|---|
| E6 short (x0.48012) | 230 | 246 | 261 | 277 | 292 | 307 | 323 | 338 | 353 | 369 | 384 |
| E6 realized (long cap 640) | 230x409 | 246x437 | 261x464 | 277x492 | 292x519 | 307x546 | 323x574 | 338x601 | 353x628 | 360x640 | 360x640 |

The long cap scales too: 1333 x r = 640, the same cap as E5, so `--long-cap 640` serves both train
and eval. Each realized size is round-1's x r to within 0.5 px (e.g. 853 x r = 409.5 -> 409;
750 x r = 360.1 -> 360). No train scale exceeds 640, because round 1's never exceeded its eval
1333. Expected: **10 distinct train shapes**, from 230x409 to 360x640 (the largest at 2/11 of
batches). hflip p=0.5 as before; no crop in round 1 or E5. Launcher `models/llmdet/run_e6.sh
<run> <seed>` (`--scales 230,246,261,277,292,307,323,338,353,369,384 --long-cap 640`).
`train.py` now logs `SHAPESTATS` (distinct train tensor shapes over the first 200 batches) and
stores it in `history.json` as `train_shape_stats`.

**Observed train shapes** (`SHAPESTATS`, first 200 batches, in each `meta.json` as
`train_shape_stats`): all three seeds show **10 distinct shapes, min 230x409, max 360x640**, exactly
the expected set (360x640 at 40/33/34 of 200 batches, about 2/11; each other size 11–28). Eval and
test predict logged `(1, 3, 360, 640)`, identical to E5.

| Run | Val mAP@50:95 | Test mAP@50:95 | Test mAP@50 | Best / epochs run | E5 (no jitter) val / test |
|---|---|---|---|---|---|
| peft_640aug, seed 0 | 0.6737 | 0.7009 | 0.9633 | 12 / 17 | 0.6821 / 0.6962 |
| peft_640aug, seed 1 | 0.6731 | 0.7069 | 0.9636 | 19 / 20 (cap) | 0.6810 / 0.6967 |
| peft_640aug, seed 2 | 0.6753 | 0.6985 | 0.9669 | 19 / 20 (cap) | 0.6793 / 0.6932 |
| **peft_640aug, mean ± sd** | **0.6740 ± 0.0011** | **0.7021 ± 0.0043** | 0.9646 | | 0.6808 ± 0.0015 / **0.6954 ± 0.0019** |

**Result.** Restoring the jitter at 640 moves test mAP@50:95 only **+0.7 pt** (0.702 ± 0.004 vs
E5 0.695 ± 0.002). It stays **−7.5 pt** below native (0.777 ± 0.008), so lost augmentation explains
under a tenth of the E5 drop (0.7 of 8.2 pt). Resolution explains the rest. The sign is not
consistent: val *fell* 0.7 pt (0.674 vs 0.681) while test rose, so with 3 seeds and 94 test images
the augmentation effect is near zero, possibly slightly positive. Test AP50 per class, mean of 3
seeds (E5 -> E6): ball 0.905 -> 0.919, number 0.929 -> 0.937, referee 0.976 -> 0.985, player
0.978 -> 0.981, rim 1.0 -> 1.0. The clustered CI for E6 vs E5 is left to the §6 report. No new TRT
timing: the engine input is unchanged (reuse E5's 106.6 ms).

**Cost.** Three A100 80GB boxes (`ffm-llmdet-e6-<run>`): 61387357 (PCIe $0.889/h x 0.54 h),
61387418 (PCIe $0.889/h x 0.54 h), 61387495 (SXM4 $1.08/h x 0.53 h). Total about **$1.53**. All
destroyed and confirmed with `vastai show instances`. Training took 0.39–0.46 h per run.
HF (private, asserted): `ortizeg/ffm-llmdet-peft_640aug_s{0,1,2}`. Test predicted once per run,
on the box, after selection on val.
