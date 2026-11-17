# DEIM-M (D-FINE) baseline: round 2 (E1 equal-effort, E2 1280)

DEIM-M is the published second-best fine-tuned detector in object-detection-eval (test 0.686 on
merged5). It is a conventional baseline, not a foundation model, and it had no round 1 here. This
doc covers only the round-2 experiments in `docs/plans/round2.md`.

## Round 2

### Setup (shared by every arm)

- Upstream `ShihuaHuang95/DEIM` @ `09d35d5`. COCO init `deim_dfine_hgnetv2_m_coco_90e` (README
  gdrive, sha256 in `models/deimm/UPSTREAM.txt`), loaded with `train.py -t`. The class heads
  re-init to 5 classes, as in the published run.
- **Published recipe, reproduced**: `models/deimm/configs/deimm_bball_lr1.yml` is the published
  `deim_basketball_m.yml` (object-detection-training `.deploy_comparison/artifacts/deim_m/`)
  with these changes: `num_classes` 11 to 5, data paths, output_dir, and no periodic checkpoints.
  The rest is unchanged: bs16, AdamW lr 4e-4 with backbone 4e-5, wd 1e-4, 120 epochs, warmup 50
  iters, flat lr to ep 64, last 16 epochs at min lr, and mosaic/mixup [4, 49]. Aug and multiscale
  stop at ep 90, inherited from upstream M, as in the published run. EMA and AMP stay on, and so
  does `remap_mscoco_category: False`. We set `ulimit -n 65536` and pin numpy 1.26.4. The torch
  version changes from 2.2.2 (published) to 2.5.1 (the pytorch image used by every other model here).
- **Taxonomy**: the published DEIM-M trained on the raw 10-class export. Here every arm trains on
  merged5 (ids 0..4). The object-detection-eval taxonomy ablation (YOLOX-M and YOLO26m, 3 seeds
  each) found that 10c-vs-merged5 training is within seed noise. That ablation did not include
  DEIM. Our merged5 rerun of the published recipe (`e1_lr1`, seed 0) scores val 0.7069 /
  test 0.6932. The published 10-class model scores 0.6946 / 0.6863 on merged5. That is +0.7 pt on test,
  consistent with "doesn't matter". It even selects the same epoch (88).
- Selection is by val only. Upstream evaluates val every epoch. We take the epoch with the max val
  mAP@50:95 in `log.txt`, which `best_stg1.pth` (ep < 90 stop) or `best_stg2.pth` holds. Test is
  predicted once per run (`models/deimm/predict.py`: upstream deploy model + postprocessor, top 300,
  conf >= 0.01, no NMS) and scored locally with `common/score.sh`. Official val scores match
  upstream's in-training eval to within 0.0006.
- On-box auto-finisher `models/deimm/run_arm.sh`: train, select, predict val and test, export ONNX
  (upstream exporter, batch-1 trace, `--check --simplify`), push to a private HF repo
  `ortizeg/ffm-deimm-<arm>`, then FINISHED.

### E1: 4-config val sweep at 640 (seed 0, one RTX 4090 each)

| Arm | Change vs published | Selected ep | Val | Test |
|---|---|---|---|---|
| e1_lr05 | lr x0.5 (2e-4 / 2e-5) | 88 | 0.6987 | 0.6793 |
| e1_lr1 | none (published recipe) | 88 | 0.7069 | 0.6932 |
| **e1_lr2** | lr x2 (8e-4 / 8e-5) | 85 | **0.7108** | 0.6942 |
| e1_long | 160 ep, all milestones x4/3 (flat 85, mosaic/mixup to 65, aug stop 120) | 117 | 0.7039 | 0.6962 |

Val selects **lr x2**. The spread across the 4 configs is 1.2 pt on val and 1.7 pt on test, about the
size of seed noise on 94 test images. The longer schedule does not help on val. `e1_lr2` is also
`e1_s0`.

### E1 seeds and E2 1280: results

| Arm | imgsz | Seed | Val mAP@50:95 | Test mAP@50:95 | Box $ |
|---|---|---|---|---|---|
| e1_lr2 (= e1_s0) | 640 | 0 | 0.7108 | 0.6942 | 0.41 |
| e1_s1 | 640 | 1 | 0.7065 | 0.7017 | 0.54 |
| e1_s2 | 640 | 2 | 0.7047 | 0.7044 | 0.40 |
| **640 mean ± sd** | | | **0.7073 ± 0.0031** | **0.7001 ± 0.0053** | |
| 1280_s0 | 1280 | 0 | 0.7756 | 0.7887 | 1.84 |
| 1280_s1 | 1280 | 1 | 0.7750 | 0.7876 | 3.42 |
| 1280_s2 | 1280 | 2 | 0.7703 | 0.7688 | 3.85 |
| **1280 mean ± sd** | | | **0.7736 ± 0.0029** | **0.7817 ± 0.0112** | |

Going from 640 to 1280 adds about 8.2 test points (3 seeds each), far more than the seed spread. DEIM-M at 1280
matches or beats every fine-tuned FM row. The s1/s2 box $ include about 1.3 h each of idle time
after FINISHED before the finisher arrived. All checkpoints are in private HF repos `ortizeg/ffm-deimm-<arm>`.

- `e1_s1`, `e1_s2`: `deimm_bball_lr2.yml`, seeds 1 and 2, on a 4090.
- `1280_s{0,1,2}`: `deimm_bball_1280_lr2.yml`. The only changes are resolution ones:
  eval/export size 1280, train and val Resize 1280, multiscale base 1280 (960..1600), and mosaic
  tile 320 to 640. Batch, lrs and schedule are unchanged. It needs about 56 GB at bs16, so it runs on an A100 80GB. A 4090
  or A6000 would OOM, and shrinking the batch would change the recipe.
- Latency: TensorRT 10.3 fp16, T4, `common/trt_time.py` (static batch 1). The published DEIM-M
  `deim_m_640.onnx` is re-timed on the same box as the anchor (published 6.61 ms; tonight's
  earlier vast T4 measured 6.67 ms).
  - 640 (done, `results/deimm/latency_t4/`): the E1 winner (`e1_lr2`) times at **6.78 ms** median
    (p99 6.93). On the same box, the published `deim_m_640.onnx` anchor times at 6.72 ms (p99 6.88).
    The architecture is the same, so the gap is run-to-run noise. 1280 (`1280_s0` ONNX, same T4 stack, static 1x3x1280x1280): **18.19 ms** median, about 2.7x the 640 cost (T4 box about $0.10).

### Cost (so far)

| Item | $ |
|---|---|
| E1 sweep, 4 x RTX 4090 | 2.15 |
| 1280 memory smoke (A100, killed after 6 epochs) | ~0.45 |
| Bad boxes (dead network, failed copy, broken CUDA) | ~0.38 |

Budget is $20.

### Problems and fixes

- HGNetv2 `pretrained: True` (upstream base config) makes `predict.py` try the ImageNet stage-1
  download, which calls `torch.distributed.get_rank()` and fails outside a process group.
  `train.py -t` and the exporter already force it to False, and predict.py now does the same.
  The first e1_lr2 finisher failed on this. Its post-train steps were rerun with `SKIP_TRAIN=1`.
- onnxsim needs `ml_dtypes`, which is now in `setup_box.sh`.
- vast: one 4090 had no outbound network (pip hung), one copy was reset, one 4090 had broken CUDA,
  and two A100s timed out pulling the image. All were destroyed and relaunched. The vast API also
  rate-limited (429) parallel launches. Launches are now staggered.
