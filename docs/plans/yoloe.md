# yoloe: fine-tuning YOLOE-26x and YOLO-World-v2-x on merged5

Status: done (2026-11-17). Seed 0 only. All numbers below come from `common/score.sh`
(object-detection-eval's `score_finetune_dump.py`). Test was predicted once per arm,
after val selection.

## Models and sizes

The zero-shot rows in object-detection-eval (`benchmarks/basketball/conf/vlm_zeroshot.yaml`)
set the choices, so the report can go from zero-shot to fine-tuned for the same model:

- **YOLOE-26x** (`yoloe-26x-seg.pt`), imgsz 1280. Class prompts are the zero-shot row's:
  `basketball player in a team uniform`, `orange basketball`, `referee in a striped shirt`,
  `basketball hoop and backboard`, `number`.
- **YOLO-World-v2-x** (`yolov8x-worldv2.pt`), imgsz 1280. Prompts: `person`, `basketball`,
  `referee`, `basketball hoop`, `jersey number on a uniform`.

The prompts become the class names in a copy of `merged5/yolo/data.yaml` (class index i is
merged5 id i), so they set the initial text embeddings.

Training is detection-only. YOLOE is built from `yoloe-26x.yaml` and loaded with the
`-seg` weights (1206/1206 tensors transferred; the mask branch is dropped). Masks are
never scored, and merged5 has no polygons.

At the lead's request, YOLOE also ran at **imgsz 640** (`yoloe_full_640`, `yoloe_peft_640`).
The published fine-tuned detectors all ran at 640, so the 1280 arms mix the effect of
fine-tuning with the effect of resolution.

Runtime: `ultralytics==8.4.163`, the same version that produced the zero-shot rows.

## Arms

| Arm | Trainer | Trainable / total params | What trains |
|---|---|---|---|
| yoloe_peft | `YOLOEPETrainer` + docs freeze list | 11,550 / 58.8M (0.02%) | Official linear probe. The text embeddings are fused into the classifier, and only the last 1x1 conv of each class branch trains: `cv3.{0,1,2}.2`, plus `one2one_cv3.{0,1,2}.2` for YOLOE-26's end2end branch (the docs list predates it). Box regression stays frozen. |
| yoloe_full | `YOLOEPETrainer`, nothing frozen | 58.8M / 58.8M | Everything (docs fine-tune recipe). |
| yoloworld_peft | `WorldTrainer`, `freeze=0..21` | 9.21M / 72.9M (12.6%) | Backbone and neck frozen. The CLIP text encoder is always frozen upstream. The whole WorldDetect head trains (box, class-embed and contrastive branches). There is no official YOLO-World linear probe, so this is the brief's closest equivalent. |
| yoloworld_full | `WorldTrainer` | 72.9M / 72.9M (DFL fixed) | Everything except the text encoder. |
| yoloe_peft_640 / yoloe_full_640 | as above | as above | Same recipe at imgsz 640, batch 16. |

The two "peft" arms are not comparable in size. YOLOE's official probe trains 0.02% of
the parameters and cannot move a box. The YOLO-World head arm trains 12.6% and moves
boxes freely. That difference explains most of the gap between the two peft results.

## Recipe

AdamW, wd 0.025, momentum 0.9, warmup_bias_lr 0, linear LR decay (lrf 0.01), 3 warmup
epochs, close_mosaic 10, AMP, cache=ram, Ultralytics default augmentation, seed 0.
nbs=64, so gradients accumulate to a nominal batch of 64 whatever the per-step batch.

- full: lr0 2e-4, 80 epochs max, patience 20. Both 1280 full runs early-stopped (epochs
  48 and 47) before the close_mosaic phase. The 640 run went the full 80 epochs.
- peft: 40 epochs, patience 15. lr0 was chosen on val. The docs default 1e-3 was tried
  against one higher value, and the higher value won every time:

| peft run | lr0 1e-3 val | sweep lr val | chosen |
|---|---|---|---|
| yoloe_peft (1280) | 0.3809 | 0.4000 (1e-2) | 1e-2 |
| yoloworld_peft (1280) | 0.6721 | 0.6855 (3e-3) | 3e-3 |
| yoloe_peft_640 | 0.2902 | 0.3104 (1e-2) | 1e-2 |

Checkpoint selection: Ultralytics `best.pt`, which maximises val fitness
(0.9·mAP50-95 + 0.1·mAP50 from its own validator on `valid`).

Predict: conf 0.001, max_det 300, imgsz at the training size, per-class NMS IoU 0.7.
YOLOE-26 is end2end, so NMS is a no-op for it. Boxes only. The confidence is the
detector's class score.

## Results (merged5, mAP@50:95)

| Arm | imgsz | Val | Test | Test AP50 | Test per-class AP50 (player / ball / referee / rim / number) | Selected epoch |
|---|---|---|---|---|---|---|
| YOLOE-26x zero-shot (reference) | 1280 | 0.261 | 0.278 | 0.385 | 0.94 / 0.29 / 0.52 / 0.00 / 0.18 | – |
| **yoloe_peft** | 1280 | 0.400 | 0.414 | 0.639 | 0.97 / 0.67 / 0.84 / 0.31 / 0.40 | 39 |
| **yoloe_full** | 1280 | 0.774 | **0.775** | 0.964 | 0.99 / 0.88 / 0.98 / 1.00 / 0.97 | 28 |
| yoloe_peft_640 | 640 | 0.310 | 0.315 | 0.446 | 0.96 / 0.39 / 0.85 / 0.02 / 0.01 | 36 |
| yoloe_full_640 | 640 | 0.708 | 0.737 | 0.955 | 0.99 / 0.86 / 0.98 / 1.00 / 0.95 | 70 |
| YOLO-World-v2-x zero-shot (reference) | 1280 | 0.177 | 0.189 | 0.241 | 0.84 / 0.31 / 0.00 / 0.01 / 0.05 | – |
| **yoloworld_peft** | 1280 | 0.686 | 0.711 | 0.923 | 0.99 / 0.73 / 0.96 / 1.00 / 0.94 | 39 |
| **yoloworld_full** | 1280 | 0.762 | **0.776** | 0.966 | 0.99 / 0.89 / 0.97 / 1.00 / 0.98 | 27 |

Caveats:
- The zero-shot reference rows use object-detection-eval's VLM post-processing
  (area-outlier filter, top-3 singleton filter). The fine-tuned rows go through the
  plain fine-tune scorer.
- The test set is 94 images from 3 clips, so differences of about 1 pt are inside the
  noise. yoloe_full and yoloworld_full are tied.
- At 640, which matches the published detectors' resolution, yoloe_full scores 0.737 on
  test. That is still above the 0.67–0.70 fine-tuned top tier, but the lead needs a
  clip-clustered CI before claiming it. Going from 640 to 1280 adds about 4 pt on test
  and 6.6 pt on val, mostly on `ball` and `number`.
- The YOLOE linear probe barely helps at 640 (0.315). With the boxes frozen, the small
  classes (rim, number) stay where zero-shot left them.

## T4 latency (`results/yoloe/latency_t4.json`)

Native PyTorch fp16 (Ultralytics `half=True`, which maps to `quantize=16`). Batch 1,
conf 0.25, PIL in to merged5 boxes out, `common/latency.py`. Weights were pulled from
the private HF repos. Both runs agreed within 10%.

| Model | imgsz | run 1 median | run 2 median (reported) |
|---|---|---|---|
| YOLOE-26x full FT | 1280 | 56.2 ms | **57.3 ms** |
| YOLOE-26x full FT | 640 | 28.6 ms | **28.9 ms** |
| YOLO-World-v2-x full FT | 1280 | 78.1 ms | **80.6 ms** |

The peft arms have the same architecture and the same latency, so they were not timed
separately. These are native PyTorch numbers, not the ONNX/TensorRT numbers in the
detector table.

## Cost

| Item | Hours | $/h | $ |
|---|---|---|---|
| First 4090 box (Vietnam, SSH never came up, destroyed) | ~0.4 | 0.408 | ~0.16 |
| Train box, RTX 4090 (all 9 runs, predictions, HF push) | 2.17 | 0.422 | 0.92 |
| T4 latency box | 0.13 | 0.223 | 0.03 |
| **Total** | | | **~$1.11** (budget $12) |

Per-arm train-only cost is in each `meta.json`.

## Checkpoints (private HF, AGPL)

`ortizeg/ffm-yoloe-{yoloe-peft, yoloe-full, yoloworld-peft, yoloworld-full, yoloe-peft-640, yoloe-full-640}`,
each with `best.pt`, `args.yaml`, `results.csv` and `ffm_train_meta.json`. `push_hf.py`
asserts that each repo is private.

## Deviations from the PRD

- **imgsz 1280** for the main arms, to match the zero-shot rows, rather than the
  published detectors' 640. The 640 YOLOE arms were added so the comparison can be
  made at matched resolution. YOLO-World was not re-run at 640.
- **Class names** are the zero-shot prompts, not the bare merged5 names. The ids are
  unchanged.
- **Extra arms**: the 640 YOLOE arms and the YOLO-World pair. There are six scored
  arms, not two.
- **The peft lr was chosen on val** from {1e-3 (docs), one higher value}. The PRD
  allows any val-based choice. The sweep runs are kept in `results/yoloe/sweeps/`.
- **The YOLO-World peft arm** is head-only training rather than an official linear
  probe, because YOLO-World has none.
- **yoloe_full ran at a per-step batch of 4.** Batch 8 at 1280 hit OOM in epoch 1, and
  Ultralytics retried automatically at batch 4. The nominal batch is unchanged (nbs 64).
- **Selection** uses Ultralytics' val fitness (0.9·mAP50-95 + 0.1·mAP50 from its own
  validator) rather than our scorer's val mAP. The two track each other closely
  (yoloe_full: 0.771 from Ultralytics vs 0.774 from our scorer).

## Problems hit

1. The first 4090 (Vietnam) reported `running`, but SSH was refused for 15 min. It was
   destroyed and relaunched with `geolocation=US`. Separately, `vast/launch.sh … | tail`
   hides the script's non-zero exit, so a failed launch looks like it succeeded.
2. The PyTorch image's `opencv-python` failed with a missing `libxcb.so.1`. Fixed by
   swapping to `opencv-python-headless`.
3. The box could not reach github.com release assets or openaipublic.azureedge.net. The
   weights, `mobileclip2_b.ts` and CLIP `ViT-B-32.pt` (sha256 prefix `40d36571` checked)
   were scp'd from the Mac into the job cwd (`/workspace/w`, where Ultralytics looks
   first). `clip-anytorch` from PyPI stands in for the git-installed CLIP.
4. The Ultralytics AMP self-check downloads `yolo26n.pt` from GitHub and hung.
   `train.py` monkeypatches `check_amp` to return True; AMP is known-good on a 4090.
5. Running two jobs at once OOM'd (1280 full uses 18–22 GB), so the runs were queued
   back to back.
6. `pkill -f train.py` over SSH killed the SSH shell itself, because its command line
   contained the pattern. Use `pkill -f '^python /workspace'`.

## Files

- `models/yoloe/`: `common_cfg.py` (checkpoints, prompts, data.yaml writer), `train.py`,
  `predict.py`, `latency.py`, `push_hf.py`, `make_meta.py`, `UPSTREAM`.
- `results/yoloe/<arm>/`: `valid.json`, `test.json`, `valid_metrics.json`,
  `test_metrics.json`, `meta.json`, `train.log` (tail), `results.csv`, `args.yaml`,
  `ffm_train_meta.json`. Also `results/yoloe/latency_t4.json` and
  `results/yoloe/sweeps/`.

## Round 2 (E3 data scaling, E4 middle light level)

Requested 2026-11-17 (docs/plans/round2.md). Seed 0, imgsz 640, batch 16, same recipe and pins as
`yoloe_full_640` (ultralytics 8.4.163, AdamW lr0 2e-4, wd 0.025, linear lrf 0.01, AMP, nbs 64,
Ultralytics default augmentation). One RTX 4090 vast box per run, all in parallel; the round-1
workarounds were reused (weights + `mobileclip2_b.ts` scp'd into the job cwd, `clip-anytorch`,
AMP check patched out, opencv-python-headless). On-box finisher: `models/yoloe/run_r2.sh`; local
side: `models/yoloe/finish_r2_local.sh`. Box list and log paths: `results/yoloe/HANDOFF_r2.md`.

**E3** (`yoloe_full_640_frac{25,50}_d{0,1}`): train on the clip-grouped subsets from
`common/make_subsets.py`; val/test are full. Every epoch-denominated setting (epochs 80, patience
20, close_mosaic 10, warmup 3) is divided by the subset's actual image fraction, so the epoch
cap's optimizer steps equal the full run's (80 x 29 = 2320 iterations). `train.py --subset`.

**E4** (`yoloe_mid_640`): `YOLOEPETrainer` with `freeze=11`, i.e. the image backbone of
`yoloe-26.yaml` (layers 0-10: Conv/C3k2 stem through SPPF and C2PSA) frozen; the neck (11-22)
and the YOLOEDetect head train at the full arm's lr. YOLOE-26 has no separate text encoder in
the trained graph (the prompt embeddings are fused into the head), so nothing else is frozen.
Trainable 29,972,790 / 58,820,118 (51.0%). Ultralytics' freeze sets requires_grad only, so BN
running stats in the frozen backbone still update.

Results table: see below (filled from results/yoloe/<arm>/meta.json).

### Round 2 results (merged5, mAP@50:95, seed 0, imgsz 640)

| Arm | Train subset | Image fraction | Trainable params | Val | Test | Test AP50 | Test per-class AP50 (player / ball / referee / rim / number) | Epochs run / cap | Selected epoch | Iterations run | Train h | Train $ |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| yoloe_full_640 (round 1) | full | 1.000 | 58.8M | 0.708 | 0.737 | 0.955 | 0.99 / 0.86 / 0.98 / 1.00 / 0.95 | 80/80 | 70 | 2320 | 0.178 | 0.075 |
| yoloe_full_640_frac25_d0 | frac25_draw0 | 0.351 (163 img) | 58.8M | 0.694 | 0.739 | 0.940 | 0.98 / 0.83 / 0.97 / 1.00 / 0.92 | 204/228 | 147 | 2244 | 0.209 | 0.091 |
| yoloe_full_640_frac25_d1 | frac25_draw1 | 0.304 (141 img) | 58.8M | 0.656 | 0.673 | 0.934 | 0.98 / 0.82 / 0.96 / 1.00 / 0.92 | 207/263 | 141 | 1863 | 0.282 | 0.129 |
| yoloe_full_640_frac50_d0 | frac50_draw0 | 0.547 (254 img) | 58.8M | 0.702 | 0.737 | 0.940 | 0.98 / 0.80 / 0.99 / 1.00 / 0.93 | 146/146 | 127 | 2336 | 0.222 | 0.106 |
| yoloe_full_640_frac50_d1 | frac50_draw1 | 0.539 (250 img) | 58.8M | 0.663 | 0.690 | 0.944 | 0.99 / 0.82 / 0.98 / 1.00 / 0.94 | 142/148 | 105 | 2272 | 0.232 | 0.094 |
| **yoloe_mid_640** | full | 1.000 | 29.97M / 58.8M (51.0%) | 0.676 | 0.684 | 0.930 | 0.99 / 0.77 / 0.96 / 1.00 / 0.94 | 80/80 | 71 | 2320 | 0.108 | 0.051 |

Iterations = dataloader steps at batch 16 (nbs 64 accumulation, so ~1/4 as many weight updates).
Every run reached at least 80% of the full run's 2320 iterations (frac25_d1 early-stopped at 1863).

Reading:
- Data scaling is flat within the draw-to-draw spread. Mean test over draws: 25% → 0.706
  (0.739, 0.673), 50% → 0.714 (0.737, 0.690), 100% → 0.737. Draw 0 matches the full run at
  both fractions; draw 1 is ~5 pt lower at both. With 94 test images from 3 clips, which clips
  are in the subset matters more than how many images there are.
- The middle level (backbone frozen, neck + head trained) scores 0.684 test, between the linear
  probe (0.315) and full fine-tuning (0.737), and much closer to full. Most of the lost points
  are on `ball` (AP50 0.77 vs 0.86).
- Selection is still Ultralytics best.pt (val fitness). Test was predicted once per arm.

### Round 2 cost and problems

| Item | $ (approx.) |
|---|---|
| 5 RTX 4090 run boxes (~0.25-0.7 h each, $0.41-0.48/h, setup + train + predict + push) | ~0.90 |
| 3 China 4090 boxes stuck in `loading` ~15 min, destroyed unused (+1 created during a 429 failure) | ~0.35 |
| **Total** | **~$1.25** (budget $8) |

1. `vast/launch.sh` died on a vast API 429 ("API requests too frequent") after creating the
   instance, because the status poll's JSON parse runs under `set -e`. The instance was kept and
   finished by hand. Launching 5 at once needs >20 s between calls.
2. Three boxes placed in China never left `loading` (image pull); destroyed after ~15 min and
   relaunched with `geolocation=US`.
3. The one China box that did come up (frac25_d1) trained and predicted fine but could not reach
   HF's xet write endpoint (`xet-write-token` connection error). The checkpoint was scp'd to the
   Mac (sha256 checked) and pushed from there to the same private repo.

Checkpoints (private HF): `ortizeg/ffm-yoloe-yoloe-full-640-frac{25,50}-d{0,1}`,
`ortizeg/ffm-yoloe-yoloe-mid-640`.

## TensorRT fp16 on T4 (`results/yoloe/latency_trt_t4.json`)

TensorRT 10.3 fp16 on a vast T4 (pip `tensorrt-cu12==10.3.0`, the setup that reproduced the
published table within 3%). GPU compute uses `common/trt_time` (`trtexec --noDataTransfers`
equivalent, random device-resident input, 1000 iters, two runs, run 2 reported). End to end is
`common/latency` over the 94 test images (PIL in, CPU letterbox, H2D, engine, D2H, boxes out,
conf 0.25). Accuracy is the TRT engine on `valid`, scored with `common/score.sh`. Test was not
touched. Scripts: `models/yoloe/trt/`. Raw outputs and valid dumps: `results/yoloe/trt/`.

| Arm | imgsz | Engine scope | GPU compute median / p99 | model_only (no NMS) | e2e median / p90 | Val mAP PyTorch -> TRT |
|---|---|---|---|---|---|---|
| yoloe_full_640 | 640 | NMS-free, TopK-300 in graph | **11.29 / 11.69 ms** | same engine | 17.09 / 18.24 ms | 0.7082 -> 0.7084 (+0.01) |
| yoloe_full | 1280 | NMS-free, TopK-300 in graph | 39.05 / 39.67 ms | same engine | 51.18 / 53.13 ms | 0.7740 -> 0.7675 (-0.65) |
| yoloworld_full | 1280 | dense head + EfficientNMS | 50.74 / 51.64 ms | 50.85 ms | 63.11 / 64.34 ms | 0.7624 -> 0.7592 (-0.32) |
| yoloworld_peft | 1280 | dense head + EfficientNMS | 50.83 / 51.84 ms | 50.97 ms | 63.36 / 65.63 ms | 0.6855 -> 0.6811 (-0.44) |

- **What is in each engine.** Pixels in, boxes out, with box decode in the graph. The five
  class-prompt text embeddings are baked in as constants, and there is no text encoder.
  YOLOE-26 is end2end like the published YOLO26m (`nms_graft: false`): the one-to-one head
  plus an in-graph TopK-300 gives `[1,300,6]`. YOLO-World needs NMS, so an `EfficientNMS_TRT`
  node is grafted on the way object-detection-eval did it for YOLOX, DAMO and RTMDet:
  per-class NMS, IoU 0.7, score threshold 0.01, max 300, cxcywh input. Pre-processing
  (letterbox, /255) is outside the engine.
- **Comparison with the published table.** The published 640 m-size rows are YOLO26m at
  5.85 ms and YOLOX-M at 5.68 ms. The resolution-matched YOLOE-26x row runs at 11.3 ms,
  about 2x slower, because it is an x-size model (55.6M params). At 1280, YOLOE-26x takes
  39 ms and YOLO-World-v2-x takes 51 ms. On the GPU, EfficientNMS costs nothing measurable.
- **The yoloe_full ΔmAP of -0.65 pt is not caused by fp16.** An fp32 engine built from the
  same ONNX scores 0.7677, against 0.7675 for fp16. The gap comes from the deployment
  pipeline, most likely the static square 1280 letterbox versus the rectangular minimal-pad
  letterbox that Ultralytics PyTorch predict uses. That is unverified. The 640 arm shows no
  gap, so no fp32 layer fallback was needed.
- On every arm, GPU compute with a real test image is 7-8% slower than with random input,
  including the NMS-free arms. The random-input number is the one comparable to the
  published table.
- **Cost.** About $0.40 in total. The Norway T4 ran 1.37 h at $0.276/h. The first box
  (Czechia) was destroyed after about 6 min because its T4 was faulty. The run also pinned
  torch 2.5.1, because an unpinned pip resolve had pulled in torch 2.15+cu132. Both boxes
  were destroyed.
