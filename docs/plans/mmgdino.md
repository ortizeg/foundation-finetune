# mmgdino: MM-Grounding-DINO fine-tuned on merged5

Status: done (seed 0, both arms, T4 latency measured). Run on 2026-11-17.

## Model and size

- **Checkpoint:** `openmmlab-community/mm_grounding_dino_base_all` (Swin-B, MM-GDINO "all"
  pretraining), HF transformers port, revision `b32293f5`.
- **Why Swin-B:** the zero-shot `Grounding-DINO` row in object-detection-eval uses
  `IDEA-Research/grounding-dino-base` (Swin-B), so Swin-B keeps the size the same. Swin-L
  (`mm_grounding_dino_large_all`) would have fit the budget, but it would not compare
  like-for-like with the zero-shot row, and a single Swin-B arm already reached ~0.71 on val.
- **Text prompt:** the zero-shot row's best phrasing, in merged5 id order:
  `basketball player. basketball. referee. basketball hoop. jersey number.`
- **Route:** (b), the HF `MMGroundingDinoForObjectDetection` with its built-in Hungarian/focal
  loss and my own training loop (`models/mmgdino/train.py`). I skipped mmdet/mmcv to avoid
  rebuilding mmcv. Pinned to `transformers==4.57.3`, because 5.x needs torch>=2.6 and the
  image has 2.5.1.

## Arms

| Arm | Trainable | Trainable / total params |
|---|---|---|
| `peft` | Everything except the Swin-B image backbone and the BERT-base text encoder (both frozen and kept in eval mode). That leaves input projections, the feature enhancer (deformable self-attn, text self-attn, bi-directional image-text fusion), the text projection, query selection, the 6-layer decoder, and the contrastive class and box heads. | 37.2M / 233.0M (16.0%) |
| `full` | Everything. Swin-B and BERT get lr x 0.1. | 233.0M / 233.0M (100%) |

## Recipe (shared unless noted)

- AdamW, weight decay 1e-4 (none on 1-D params), 200-iter linear warmup then cosine to 1%,
  grad-norm clip 0.1, bf16 autocast. Auxiliary decoder losses are on (`auxiliary_loss=True`;
  the HF config ships it off), and the two-stage encoder loss is on.
- `peft`: lr 1e-4, batch 4, max 40 epochs.
- `full`: lr 1e-4 on heads and 1e-5 on backbone/text (upstream fine-tune recipe: AdamW 1e-4,
  backbone lr_mult 0.1, clip 0.1), batch 2 x accum 2 = 4, max 40 epochs.
- Augmentation: hflip, plus multi-scale with the shortest side drawn from 672..896 (step 32)
  and the long side capped at 1600. Eval/test use shortest side 800 (1422x800 for the
  1920x1080 frames).
- Selection: val mAP every 2 epochs with pycocotools (monitoring only, maxDets 300). Keep
  the best checkpoint; early stop after 5 evals without improvement. My monitor matched the
  official scorer to within 0.0005 on every dump.
- Decode follows mmdet: a class score is the mean sigmoid over that phrase's tokens. Take the
  top 300 over 900 queries x 5 classes, threshold 0.01, no NMS, no tiling. Confidences are
  real model scores.

## Results (official scorer, `common/score.sh`)

| Row | Split | mAP@50:95 | AP50 | player | ball | referee | rim | number |
|---|---|---|---|---|---|---|---|---|
| Zero-shot Grounding-DINO (IDEA base, tiled), published row | test | 0.293 | 0.352 | 0.867 | 0.355 | 0.533 | 0.000 | 0.006 |
| Zero-shot MM-GDINO base_all (this checkpoint, no training, same decode) | val | 0.396 | 0.548 | 0.967 | 0.514 | 0.734 | 0.001 | 0.525 |
| **peft** (epoch 26) | val | **0.7132** | 0.9665 | 0.986 | 0.893 | 0.998 | 0.980 | 0.975 |
| **peft** | test | **0.7494** | 0.9704 | 0.992 | 0.917 | 0.978 | 1.000 | 0.965 |
| **full** (run A, epoch 14) | val | **0.7127** | 0.9699 | 0.986 | 0.921 | 0.980 | 0.983 | 0.980 |
| **full** | test | **0.7443** | 0.9643 | 0.982 | 0.913 | 0.967 | 1.000 | 0.959 |

The per-class columns are AP50. The val difference between the arms (0.0005) is noise.
Peft gets the same result as full while training 16% of the weights, in half the GPU time,
with no instability. On test, both arms sit above the published fine-tuned top tier
(~0.67–0.70). That comparison has not been CI-tested: 94 images and 3 clips, so it needs the
clip-clustered bootstrap in the report before anyone claims a win. The test split also scores
~0.035 higher than val for both arms, so test looks easier than val for this model.

The zero-shot MM-GDINO val row is a reference I added: the same checkpoint before training,
scored on val only. It is not a published row.

## Seed repeats of `peft` (follow-up queue item 3)

Seeds 1 and 2 reran the seed-0 `peft` command exactly (`train.py --arm peft --epochs 40 --bs 4
--accum 1`, same recipe, selection rule, transformers 4.57.3, model revision `b32293f5`, scipy
1.17.1). Only `--seed` changed. Each ran alone on its own RTX A6000 (labels `ffm-mmgdino-s1`,
`ffm-mmgdino-s2`), because one run takes ~38 GB and two do not fit on 48 GB. Each box ran
`models/mmgdino/run_seed.sh <seed>`: train, then predict valid and test once from the
val-selected `best/`, then push to private HF. Both were scored locally with `common/score.sh`.

| Seed | Val mAP@50:95 | Test mAP@50:95 | Test AP50 | Selected / last epoch |
|---|---|---|---|---|
| 0 | 0.7132 | 0.7494 | 0.9704 | 26 / 36 (early stop) |
| 1 | 0.7188 | 0.7610 | 0.9739 | 36 / 40 (no early stop) |
| 2 | 0.7173 | 0.7465 | 0.9716 | 18 / 28 (early stop) |
| **mean +- sd** | **0.7164 +- 0.0029** | **0.7523 +- 0.0077** | | |

Seed spread on test is 1.45 pt (0.7465 to 0.7610). That is larger than the val spread, and it
is about twice the 0.5 pt test gap between `peft` seed 0 and `full`, so that peft-vs-full gap
is inside seed noise. All three seeds land above YOLO26m's published 0.716 on test. Whether
that holds up still needs the clip-clustered bootstrap, given 94 images and 3 clips.

Seed 2 had a loss spike in epoch 14 (epoch-mean loss 24.9 against ~6, with no non-finite
iterations). Val dropped to 0.009 at epoch 14, was back to 0.708 at epoch 16, and peaked at
0.717 at epoch 18. I left it as is, with no restart and no recipe change, so the row reflects
the recipe as specified. It is the same kind of instability that full run A showed at lr 1e-4.

Cost: s1 $0.422/h x ~2.03 box-hours = $0.86; s2 $0.517/h x ~1.55 box-hours = $0.80. Total
**~$1.66** against the $4 budget. Both box-hour figures include a first launch that died in
under a minute because scipy was missing; it was installed and both runs were relaunched.

HF: `ortizeg/ffm-mmgdino-peft_s1`, `ortizeg/ffm-mmgdino-peft_s2` (private).

## Cost

| Item | GPU | Hours | $ |
|---|---|---|---|
| Training box (setup, smoke tests, peft, full run A, full run B, predictions, HF pushes) | RTX A6000 @ $0.422/h | 5.32 | 2.24 |
| T4 latency | Tesla T4 @ $0.276/h | 0.24 | 0.07 |
| **Total** | | | **~$2.31** of the $12 cap |

Per arm (in meta.json): peft ~$0.73 (1.61 h of training). Full ~$1.52 (run A 1.52 h plus
run B 1.87 h).

## Latency (T4, `common/latency.py`)

- peft checkpoint (`ortizeg/ffm-mmgdino-peft`): **median 466 ms**, p90 485 ms. Run 1 median
  was 460 ms; stable within 10%. Measured with fp16 weights plus fp16 autocast, native
  PyTorch, shortest side 800, conf 0.25, and the fixed prompt tokenised once outside the timer.
- Full has the same architecture and input size, so it was not timed separately.
- The cost is dominated by the pure-PyTorch multi-scale deformable attention in the HF port
  (no custom CUDA kernel) at 1422x800. This is far slower than the published TensorRT
  detectors.

## Checkpoints

Private HF repos (privacy asserted after create): `ortizeg/ffm-mmgdino-peft` and
`ortizeg/ffm-mmgdino-full` (run A, epoch 14). Each holds `save_pretrained` weights, the
tokenizer, and `selection.json`.

## Deviations from the PRD / brief

1. **Two full runs, selected on val.** Run A (lr 1e-4) diverged: train loss rose from epoch
   16 and val fell to 0.63 at epoch 20. I killed the runner before its test prediction and
   reran full at lr 5e-5 (run B: stable, best val 0.7111 at epoch 30). Run A's
   pre-divergence epoch-14 checkpoint still won on val (0.7123 vs 0.7111 on my monitor), so
   it is the published full arm. Test was predicted once, for run A only. Run B's logs are in
   `results/mmgdino/full/alt_run_lr5e-5/`.
2. **No tiling at inference.** The zero-shot row uses 2x2 tiles. The fine-tuned arms run
   single-frame at 1422x800.
3. **Effective batch 4 instead of upstream's 32**, with upstream's lr unchanged. That may be
   why full run A went unstable.
4. **Latency uses fp16 autocast over fp16 weights.** A pure `.half()` model fails because the
   HF port creates some fp32 tensors internally.
5. **Seeds:** both arms were run with seed 0 per the PRD. `peft` was later repeated with seeds 1 and 2 (see the seed table).

## Problems hit and fixes

- **transformers 5.x refuses torch 2.5.1.** Pinned 4.57.3, which has MM-GDINO and works with
  torch 2.5.
- **HF grounding loss bug:** `GroundingDinoImageLoss._get_target_classes_one_hot` offsets
  each image's class ids by `len(label_maps[i])` instead of the cumulative count, which is
  wrong for batches larger than 2. I monkey-patched it with cumulative offsets
  (`mmgd.patch_hf_loss`).
- **`scipy` is missing from the image.** The HF matcher needs it; installed.
- **pycocotools `stats[0]` returns -1 when maxDets omits 100.** I compute mAP from the
  precision array instead.
- **Memory:** peft at batch 4 and full at batch 2 both peak around 32 GB, so the two arms
  could not run at once on 48 GB and ran one after the other.
- **`pkill -f run_all.sh` over ssh killed my own ssh shell**, because the pattern matched the
  remote command line. The trainer was then killed by PID.

## Files

- Code: `models/mmgdino/{mmgd.py,train.py,predict.py,latency.py,push_hf.py,run_all.sh,run_seed.sh,make_meta.py,UPSTREAM}`
- Results: `results/mmgdino/{peft,full,peft_s1,peft_s2}/{valid.json,test.json,meta.json,train.log,train_log.jsonl,selection.json,valid_metrics.json,test_metrics.json}`,
  `results/mmgdino/latency_t4.json`, `results/mmgdino/zeroshot_valid{,_metrics}.json`

## Round 2 (E3 data scaling, E4 `mid`)

Each run got its own vast box, running `models/mmgdino/run_r2.sh` (train -> predict valid + test
once from `best/` -> private HF `ortizeg/ffm-mmgdino-<run>`). The recipe is unchanged from
round-1 `peft` (seed 0, bs 4, lr 1e-4, val every 2 epochs, patience 5). There are two code
additions in `train.py`: `--train-dir` (subset train split; val stays merged5/valid) and
`--arm mid`. All five boxes are destroyed. The first launch crashed at epoch 2 because the
image had no pycocotools. Every run was relaunched from scratch with pycocotools added.

**E3 subsets** are clip-grouped draws from `/workspace/data/subsets/` (`subset.json` is copied
into each results dir). Epoch caps keep >= 60% of the full run's 4,640 optimizer steps.

| Run | Images (fraction) | Cap (ep x steps) | Selected ep / run | val | test | $ |
|---|---|---|---|---|---|---|
| peft (round 1, seeds 0/1/2) | 464 (1.0) | 40 x 116 | 26 / - | 0.713 / 0.719 / 0.717 | 0.749 / 0.761 / 0.747 | 0.73-0.86 each |
| peft_frac50_d0 | 254 (0.547) | 46 x 63 | 18 / 28 | 0.698 | 0.735 | 0.51 |
| peft_frac50_d1 | 250 (0.539) | 46 x 62 | 16 / 26 | 0.683 | 0.694 | 0.61 |
| peft_frac25_d0 | 163 (0.351) | 70 x 40 | 44 / 54 | 0.720 | 0.747 | 0.65 |
| peft_frac25_d1 | 141 (0.304) | 80 x 35 | 38 / 48 | 0.681 | 0.699 | 0.45 |

Draw-to-draw variation is as large as the effect of the subset size. frac25_d0 (35% of the
images) matches the full-data peft, while frac50_d1 (54%) is 0.05 lower on test. Which clips a
draw contains matters more than how many images it has, at least down to ~30% of train.
Two draws per fraction cannot separate the two effects.

**E4 `mid`** is peft plus the last Swin-B stage (`encoder.layers[3]` and `hidden_states_norms.stage4`)
at lr x 0.1 = 1e-5, with BERT frozen. 62,432,867 / 232,976,283 params are trainable (26.8%).
It ran on an RTX 6000 Ada (61098103, $0.622/h), early-stopped at epoch 38, and selected epoch 28.
Training took 1.17 h, with 1.56 box-hours at about $0.97.

| Arm | Trainable | val | test |
|---|---|---|---|
| peft (seed 0) | 16.0% | 0.7132 | 0.7494 |
| **mid** | 26.8% | **0.7190** | **0.7586** |
| full | 100% | 0.7127 | 0.7443 |

`mid` is the best single run on val and the second best on test (peft seed 1 has 0.761). It
falls inside the peft seed spread (test 0.747-0.761), so this is not evidence that unfreezing
stage 4 helps.

Files: `results/mmgdino/{peft_frac25_d0,peft_frac25_d1,peft_frac50_d0,peft_frac50_d1,mid}/`.


## TensorRT fp16 on T4

Checkpoint `ortizeg/ffm-mmgdino-peft` (seed 0). TensorRT 10.3.0 (pip `tensorrt-cu12`) on a vast.ai
Tesla T4. Scripts are in `models/mmgdino/trt/`. Results are in `results/mmgdino/latency_trt_t4.json`
and `results/mmgdino/trt/`.

**Headline: TensorRT makes this model slower, not faster.** fp16 GPU compute is a **593 ms** median
(p99 602; run 1 was 603 / 612). The end-to-end median is **648 ms** (p90 654). The native PyTorch fp16
end-to-end path takes 466 ms. Val mAP@50:95 also drops about 1 pt in fp16.

| Engine | val mAP@50:95 | GPU compute median (ms) | e2e median (ms) |
| --- | --- | --- | --- |
| PyTorch fp32, same 1422x800 unpadded input | 0.7103 | - | - |
| TRT fp32 (no FP16 flag) | 0.7104 | ~1270 (profiled layer sum) | - |
| **TRT fp16 (reported)** | **0.6999** | **593.5** (p99 602.0) | **648.4** (p90 654.3) |
| TRT fp16 + LayerNorm/Softmax/Reduce pinned to fp32 (234 layers) | 0.6992 | ~619 (profiled layer sum) | 667.1 |
| meta.json PyTorch (bf16, padded to 1440, batch 4) | 0.7132 | - | 466 (fp16, PyTorch) |

- **What the engine contains:** static 1x3x800x1422 normalised pixels go in. Inside are the Swin-B
  backbone, the input projections, the 6-layer feature enhancer (deformable self-attention through the
  HF port's pure-PyTorch `grid_sample` path, exported as ONNX GridSample; text self-attention; and
  image-text fusion), two-stage query selection, the 6-layer decoder, the contrastive class head and
  box head, and the decode. The decode takes the mean sigmoid over each phrase's tokens, then the
  top-300 over 900x5, then cxcywh to xyxy in [0,1]. Out come boxes, scores and labels.
- **Baked in as constants:** the BERT-base output for the fixed prompt (BERT itself is not in the
  engine), `text_projection` of it, the phrase attention mask and position ids, the
  phrase-to-token map, and an all-ones pixel mask.
- **Outside the engine:** the PIL resize and normalise steps, and the x(W,H) scaling and conf filter.
- **Accuracy:** the fp32 engine matches PyTorch fp32 at the same input (0.7104 vs 0.7103), so the
  export is exact. fp16 costs 1.04 pt (1.33 pt against meta.json's 0.7132, of which 0.29 pt comes
  from the input/precision protocol rather than from TensorRT). Pinning norm, softmax and reduce
  layers to fp32 does not recover it. The likely causes are the fp16 GridSample sampling coordinates
  and the fusion-attention logits. Neither was isolated.
- **Why it is slow:** per-layer profiling shows that TensorRT's Myelin lowers GridSample into element
  gathers. The 6 encoder deformable-attention blocks take about 54 ms each, plus about 10 ms each for
  setup, which is about 410 of the 600 ms total. Swin-B takes about 34 ms and the decoder about 5 ms.
  A rewrite as row gathers (`deploy.msda_gather`) was slower (706 ms e2e) and broke in fp16 (val
  0.37: the flat index is computed in float), so I dropped it. A real speedup needs a fused
  multi-scale deformable-attention TRT plugin (MMDeploy's, built against TRT 10.3), which I did not
  attempt.
- **Export problems fixed:** (1) torch 2.5's ONNX exporter segfaulted in Slice shape inference
  because two HF helpers iterate the `spatial_shapes` tensor. Passing them python ints fixed it.
  (2) GPU export hit a cuda/cpu device mix in constant folding, so I exported on CPU.
  (3) `torch.special.logit` was rewritten. (4) onnxsim was not used because `ml_dtypes` was missing;
  I used the raw 539 MB ONNX. The engine build took 887 s.
- **Cost:** about $0.40 (T4 at $0.149/h for about 2.6 h). The box was destroyed. Test predictions
  were not scored; the e2e timing reads only the test images.

### Follow-up: fused deformable-attention plugin (TensorRT `MultiscaleDeformableAttnPlugin_TRT`)

The pip `tensorrt-cu12==10.3.0` wheel ships `MultiscaleDeformableAttnPlugin_TRT` (v1) in
libnvinfer_plugin. `deploy.py --msda plugin` routes every `MultiScaleDeformableAttention` call through
a `torch.library` op (`ffm_trt::msda`, eager = the grid_sample reference) whose ONNX symbolic emits
one `trt::MultiscaleDeformableAttnPlugin_TRT` node. Its inputs are value [1,S,8,32],
spatial_shapes [4,2] int32, level_start_index [4] int32, sampling_locations [1,Q,8,4,4,2] and
attention_weights [1,Q,8,4,4]. That is the HF module's own layout, so no transposes are needed. There
are 12 nodes: 6 encoder and 6 decoder. The engine loads the plugin with `trt.init_libnvinfer_plugins`.
The eager graph matches stock HF exactly. Two export dead ends: an `autograd.Function` symbolic hit
`_Map_base::at` in torch 2.5's tracer, and `setType(...with_sizes)` failed because traced values have
no static sizes here. Results are in `latency_trt_t4.json` → `msda_plugin` and in `results/mmgdino/trt/msda/`.

| Engine (T4, TRT 10.3) | val mAP@50:95 | Δ vs PyTorch fp32 same input | GPU compute median (ms) | e2e median (ms) |
| --- | --- | --- | --- | --- |
| GridSample fp16 (above) | 0.6999 | -1.0 | 593.5 | 648.4 |
| **MSDA plugin fp16** | **0.6903** | **-2.0** | **142.8** (p99 149.0); run 1: 161.2 (p99 173.7) | **197.4** (p90 204.9) |
| MSDA plugin fp16 + fp32 LayerNorm/Softmax | 0.6846 | -2.6 | - | 190.2 |
| MSDA plugin fp16, plugin pinned fp32 | build failed (no supported formats) | - | - | - |

- **Speed:** the plugin is about 4x faster than GridSample. Each encoder deformable-attention block
  drops from about 64 ms to about 3 ms. The engine now also beats PyTorch fp16 e2e (466 ms). The two
  GPU-compute runs are **12% apart** (161 vs 143 ms), so they are not stable within 10%, and no third
  run was taken. Quote 143-161 ms. The profiler layer sum is 168 ms: about 70 ms for the rest of the
  encoder, 59 ms unattributed, and 33 ms for Swin-B.
- **Accuracy:** fp16 now costs **2.0 pt** (1.0 pt more than the GridSample engine). Pinning
  LayerNorm/Softmax to fp32 makes it worse (-2.6), so the loss is not in norm or softmax. The likely
  cause is the plugin running in half precision (fp16 sampling locations and accumulation). Pinning
  the plugin layer to fp32 does not build, because TRT finds no format combination once the int32
  inputs are involved. The next thing to try is explicit fp32 Casts on the plugin's float inputs and
  outputs. Not tried (time box).
- **Cost:** about $0.65 (T4 at $0.258/h, about 2.5 h including two failed exports). The box was
  destroyed. Test predictions were not scored.

## E5 (640): reverse resolution parity (docs/plans/round2.md, E5)

**What changed.** Only the resize: `--max-size 640` for train, in-loop val and predict
(`models/mmgdino/run_e5.sh`, otherwise the round-1 `peft` command: lr 1e-4, 40 epochs, bs 4,
patience 5 evals, threshold 0.01, top-300). A 1920x1080 frame becomes **640x360** and the batch
tensor is padded to **384x640** (`input_shape` [4,3,384,640] in train_log; predict [1,3,384,640]).
**Note: the round-1 multi-scale jitter collapses under the cap.** Every round-1 train scale (short side
672..896) needs a long side above 640, so with the cap every training image is resized to the same
fixed 640x360 (+ hflip). Eval short side 800 is capped to 640x360 in the same way. So E5 also removes
scale augmentation. It is the 640 input as the plan specifies, not a 640-centred jitter.

Each seed ran on its own RTX A6000 (labels `ffm-mmgdino-e5-peft_640_s{0,1,2}`). Each box selected
the epoch on val, predicted test once, and pushed to private HF. The dumps were scored locally with
`common/score.sh`.

| Seed | Val mAP@50:95 | Test mAP@50:95 | Test AP50 | Selected / last epoch |
|---|---|---|---|---|
| 0 | 0.5670 | 0.5690 | 0.9121 | 26 / 36 (early stop) |
| 1 | 0.5780 | 0.5677 | 0.9121 | 30 / 40 |
| 2 | 0.5844 | 0.5863 | 0.9176 | 38 / 40 |
| **640 mean +- sd** | **0.5764 +- 0.0088** | **0.5743 +- 0.0104** | | |
| native (1422x800) mean +- sd | 0.7164 +- 0.0029 | 0.7523 +- 0.0077 | | |

- **At 640 the model loses about 18 pt on test** (0.574 vs 0.752) and 14 pt on val. That is far
  outside the seed spread of either setting. AP50 drops only about 6 pt (0.91 vs 0.97), so most of
  the loss is localisation at high IoU. The small classes take the hit: test AP50 for ball is
  0.79-0.80 (native 0.93) and for jersey number 0.84-0.86 (native 0.97). Player, referee and rim
  stay at 0.96-1.00.
- At the same 640 input, MM-GDINO peft is **below** the 640 px baselines (YOLO26m 0.716 published,
  DEIM-M 0.700 at 640). Its round-1 lead over them therefore depends on its higher input resolution.
  Clustered CIs for the E2 "both directions" table have not been computed yet.

**T4 TensorRT (peft_640_s0, MSDA plugin, fp16).** `models/mmgdino/trt/t4_run_e5.sh` on a verified
T4 (instance 61371397, $0.170/h, image `pytorch/pytorch:2.5.1-cuda12.4-cudnn9-runtime`). The engine
input is **1x3x360x640 unpadded** (pixel_mask all ones), not the padded 384x640 tensor PyTorch
used. Block `e5_640` in `results/mmgdino/latency_trt_t4.json`; files in `results/mmgdino/trt/e5_640/`.

| Engine (T4, TRT 10.3, fp16, MSDA plugin) | GPU compute median (ms) | e2e median (ms) | val mAP@50:95 |
|---|---|---|---|
| native 1422x800 (`msda_plugin`) | 143-161 (2 runs, 12% apart) | 197.4 | 0.6903 (PT fp32 0.7103) |
| **640x360 (`e5_640`)** | **50.9** (3 runs: 50.6 / 50.9 / 50.9, p99 51.4) | **82.0** (p90 98.8) | **0.5648** (PT fp32 same input 0.5681, -0.3 pt) |

- At 640 the engine is about 3x faster in GPU compute (51 vs 143-161 ms) and 2.4x faster e2e. The
  runs are stable. At this input fp16 costs only 0.3 pt, against 2.0 pt at native. Val was checked
  only; test was not run through TRT.
- Cost of E5 overall: training $0.35 + $0.41 + $0.40 (about 0.78 box-hours each at
  $0.444/$0.524/$0.517/h) plus T4 $0.08, for a total of **about $1.24**. All four E5 boxes were destroyed.
- HF: `ortizeg/ffm-mmgdino-peft_640_s{0,1,2}` (private).

## E6 (640, matched augmentation) (docs/plans/round2.md, E6)

**What changed vs E5.** Only the train scales. E5's 640 cap collapsed round 1's jitter to a fixed
640x360. E6 restores it at the 640 scale, following the round2.md rule.

**Arithmetic.** Round-1 eval for a 1920x1080 frame: short side 800, giving long side 1920 x 800/1080 =
1422.2, so 1422x800. E5/E6 eval long side = 640. So **r = 640 / 1422.2 = 640 x 1080 / (1920 x 800) =
0.45 exactly.** Every round-1 train short side (none was capped by round 1's long-side cap of 1600, since
896 → 1593) is multiplied by r and rounded:

| Round-1 short (long) | x 0.45 | E6 short | E6 image (WxH) | padded to /32 |
|---|---|---|---|---|
| 672 (1195) | 302.4 | 302 | 537x302 | 544x320 |
| 704 (1252) | 316.8 | 317 | 564x317 | 576x320 |
| 736 (1308) | 331.2 | 331 | 588x331 | 608x352 |
| 768 (1365) | 345.6 | 346 | 615x346 | 640x352 |
| 800 (1422) | 360.0 | 360 | 640x360 | 640x384 |
| 832 (1479) | 374.4 | 374 | 665x374 | 672x384 |
| 864 (1536) | 388.8 | 389 | 692x389 | 704x416 |
| 896 (1593) | 403.2 | 403 | 716x403 | 736x416 |

The train long-side cap is rescaled the same way: 1600 x 0.45 = 720. It does not bind, since the largest
long side is 716. Train long sides go above 640 only for the three scales whose round-1 counterparts
(832/864/896) were above round 1's eval scale of 800, which the rule allows. Eval, in-loop val and predict
are identical to E5: short 800, capped at long side 640, giving 640x360 (padded 640x384). Everything else
(lr 1e-4, 40 epochs, bs 4, patience 5 evals, hflip, no crop, threshold 0.01, top-300) is unchanged.

**Code.** `models/mmgdino/run_e6.sh`: `train.py --scales 302,317,331,346,360,374,389,403 --max-size 720
--eval-short 800 --eval-max-size 640`, with `predict.py --max-size 640` as in E5. Two flags were added to
`train.py` (the defaults keep the old behaviour): `--eval-max-size`, so in-loop val keeps E5's 640 cap
while train uses 720, and `--shape-log-batches` (default 200), which writes a `train_shapes` event.

**Observed train shapes (event `train_shapes`, first 200 batches, bs 4, recorded in meta.json).** All 8 image
sizes appear on every seed, from 537x302 to 716x403, at roughly 75-120 images each. Padded batch tensors
(HxW) cover 6-7 distinct shapes per seed: s0 has 7 (320x576 to 416x736), s1 and s2 have 6 (352x608 to
416x736). The largest, 416x736, accounts for 75-92 of the 200 batches, because each batch pads to its
largest image. E5 had exactly one shape (384x640). Every predict ran at [1,3,384,640] (image 640x360).

Each seed ran on its own RTX A6000 (labels `ffm-mmgdino-e6-peft_640aug_s{0,1,2}`, instances
61387339/61387395/61387459). Each box selected the epoch on val, predicted test once and pushed to private HF.
The dumps were scored locally with `common/score.sh`.

| Seed | Val mAP@50:95 | Test mAP@50:95 | Test AP50 | Selected / last epoch | Test vs E5 same seed |
|---|---|---|---|---|---|
| 0 | 0.5724 | 0.5696 | 0.9265 | 40 / 40 | +0.06 pt |
| 1 | 0.5875 | 0.5940 | 0.9338 | 32 / 40 | +2.63 pt |
| 2 | 0.5789 | 0.5854 | 0.9246 | 40 / 40 | -0.09 pt |
| **E6 640aug mean +- sd** | **0.5796 +- 0.0076** | **0.5830 +- 0.0124** | | | |
| E5 640 (fixed 640x360) mean +- sd | 0.5764 +- 0.0088 | 0.5743 +- 0.0104 | | | |
| native (1422x800) mean +- sd | 0.7164 +- 0.0029 | 0.7523 +- 0.0077 | | | |

- **Restoring the jitter is worth about +0.9 pt on test (0.583 vs 0.574) and +0.3 pt on val.** That is
  within one seed sd: two of the three seeds are unchanged and the gain comes from s1. Test AP50 rises
  slightly (0.925-0.934 vs 0.912-0.918), mainly for ball (0.82-0.85 vs 0.79-0.80) and referee.
- **The 640 drop is therefore almost all resolution, not lost augmentation.** E6 is still about 17 pt
  below native on test (0.583 vs 0.752). Matched augmentation recovers about 0.9 of E5's 17.8 pt gap.
  The clustered CI for E6 vs E5 and vs YOLO26m/DEIM-M at 640 (round2.md §6 report step) has not been
  computed yet.
- Caveat: two of the three seeds selected their final epoch (40), with val still creeping up (s0 0.568 →
  0.572 over epochs 34-40), so the jittered runs may be slightly under-converged at the round-1 budget of
  40 epochs. The recipe was kept identical by design.
- Training took 0.66/0.65/0.71 h per seed (E5: about 0.54 h). Cost: about 0.88 box-hours each at
  $0.444/$0.444/$0.517/h, so **about $1.23** in total. All three boxes were destroyed. No new TRT timing was
  run, since the engine input is unchanged from E5 (reuse the `e5_640` latency).
- HF: `ortizeg/ffm-mmgdino-peft_640aug_s{0,1,2}` (private, verified).
