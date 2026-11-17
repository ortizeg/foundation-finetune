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
