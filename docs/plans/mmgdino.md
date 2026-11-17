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

