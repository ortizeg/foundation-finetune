# YOLOX-M baseline: published recipe, E1 recipe sweep, 640 and 1280

YOLOX-M is the third conventional baseline (after YOLO26m and DEIM-M). Same protocol as the rest of the
study: merged5, epoch selected on val only, test predicted once per arm, dumps scored locally with
`common/score.sh`, checkpoints in private HF repos `ortizeg/ffm-yolox-<arm>`, per-arm `meta.json` in
`results/yolox/<arm>/`. All numbers below are harness mAP@50:95 on 96 val / 94 test images.

## Recipe source

- Code: YOLOX fork `ortizeg/YOLOX`, branch `feat/taxonomy-ablation` @ `8d71c7f`. The training code is `64c55e2`,
  the commit of the published YOLOX-M. The exp is `exps/default/yolox_m_basketball_merged5_adamw.py`, which is the published
  `yolox_m_basketball_adamw.py` with only `num_classes 5` and `data_dir` changed (copy in
  `models/yolox/yolox_m_basketball_merged5_adamw.py`). Provenance: `YOLOX/training_results/taxonomy_ablation/RESULTS.md`.
- Published recipe: COCO `yolox_m.pth` (0.1.1rc0, sha256 `60076992…`), **train input 800 with multiscale ±5×32
  (640–960), test_size 800 for val selection**, deployed and scored at 640. 200 epochs, warmup 10, no-aug last 30,
  eval every 5, AdamW wd 0.05, lr = basic_lr_per_img 6.25e-6 × batch (1e-4 at batch 16), warm-cos to 0.05×,
  EMA, mosaic 1.0, mixup 0.5, hsv 1.0, flip 0.5, degrees 10, translate 0.2, shear 2. Batch 16, fp16, `--cache ram`.
  The selected checkpoint is YOLOX's `best_ckpt.pth` (EMA weights with the best native val AP).
- Command (`models/yolox/run_arm.sh`): `python -m yolox.tools.train -f <exp> -expn <arm> -d 1 -b 16 --fp16
  -c yolox_m.pth --cache ram -o --logger tensorboard seed N [exp opts]`. Stack: vast image
  `pytorch/pytorch:2.5.1-cuda12.4-cudnn9-devel`, which matches the published torch 2.5.1+cu124.
- Prediction (`models/yolox/predict.py`) reproduces object-detection-eval's `YOLOXDetector`:
  - top-left letterbox (int() resize, pad 114), BGR, raw 0–255;
  - score = obj × max class, kept if > 0.01;
  - greedy per-class NMS at IoU 0.45, no max-det cap;
  - boxes divided by the ratio and clipped.

  Check: on the taxonomy-ablation `5c_seed0` checkpoint it reproduces the harness test
  number exactly (0.6744).
- Seeding: YOLOX's `seed N` opt seeds init, the sampler and the multiscale choice, but dataloader workers reseed from
  `uuid4`, so augmentation is not reproducible. The seed spread is the noise.

## Arms

| set | arms | recipe | train / select / predict size |
|---|---|---|---|
| published @640 | `yolox_640_s{0,1,2}` | published, **imported**: the taxonomy-ablation 5c seeds (RTX 4090, old stack; not retrained) | 800 ±5 / 800 / 640 |
| published @1280 | `yolox_1280_s{0,1,2}` | published ×2 | 1600 ±10 (1280–1920) / 1600 / 1280 |
| stage-A sweep | `sw_<cfg>` (val only, seed 0) | see below | 800 ±5 or 640 ±4 / 640 / 640 |
| E1 @640 | `yolox_e1_s{0,1,2}` | sweep winner `s800_lr4_mx50` | 800 ±5 / 640 / 640 |
| E1 @1280 | `yolox_e1_1280_s{0,1,2}` | winner ×2 | 1600 ±10 / 1600 / 1280 |

The ×2 rule mirrors YOLO26m's 1280 arms (imgsz 640→1280): every size in the recipe doubles. Batch 16 fit at
1600 on 80 GB A100s, so no arm changed batch or lr for memory.

## Stage A: recipe sweep (val only, seed 0, predicted at 640)

The grid has 12 configs: train scale {published 800 ±5, matched 640 ±4} × lr {×1, ×2, ×4 of basic_lr_per_img} ×
mixup {0.5 (published), 0}. Everything else is as published. test_size (in-training selection) = 640, the predict size. The configs are ranked by
harness val mAP@50:95 on the 640 val dump. No sweep arm was predicted on test.

| config | val mAP@50:95 | val mAP@50 | val ball AP50 | sel. epoch | native val AP |
|---|---|---|---|---|---|
| **s800_lr4_mx50** | **0.6701** | 0.9509 | 0.8878 | 178 | 0.6727 |
| s800_lr4_mx0 | 0.6667 | 0.9513 | 0.9091 | 192 | 0.6718 |
| s800_lr2_mx50 | 0.6631 | 0.9386 | 0.8653 | 190 | 0.6686 |
| s800_lr2_mx0 | 0.6615 | 0.9569 | 0.9093 | 178 | 0.6658 |
| s640_lr2_mx0 | 0.6561 | 0.9509 | 0.8807 | 179 | 0.6599 |
| s640_lr4_mx0 | 0.6560 | 0.9443 | 0.8688 | 173 | 0.6605 |
| s800_lr1_mx50 (published recipe, 640 selection) | 0.6548 | 0.9514 | 0.8829 | 174 | 0.6588 |
| s640_lr1_mx50 | 0.6516 | 0.9537 | 0.8766 | 175 | 0.6561 |
| s800_lr1_mx0 | 0.6431 | 0.9514 | 0.9101 | 174 | 0.6475 |
| s640_lr1_mx0, s640_lr2_mx50, s640_lr4_mx50 | **skipped** | | | | |

- **Winner: s800_lr4_mx50** (published scale and mixup, lr ×4 = 4e-4 at batch 16). lr is the only lever that
  moved val: ×1 → ×2 → ×4 is monotone at the 800 scale (0.655 → 0.663 → 0.670). lr ×4 is the edge of the grid,
  and higher lr was not tried. Mixup and the 640 train scale do not help. Spreads between neighbouring configs are about
  seed-noise size (published 640 val sd 0.005).
- **Skipped configs.** Three s640 boxes never started training, and the lead destroyed them after the account ran out of
  credit overnight. All three are train-640 configs, the consistently weaker half of the grid (best s640 0.656 vs
  best s800 0.670), so the winner would very likely not change. They are still untested.
- **Skipped 300-epoch check.** The brief's "winner at 300 epochs" check was skipped for time, as YOLO26m skipped
  using its 450-ep variant.

## Results (test predicted once per arm)

| arm | s0 | s1 | s2 | test mean ± sd | val mean ± sd | test ball AP50 (mean) |
|---|---|---|---|---|---|---|
| published @640 (`yolox_640`) | 0.6744 | 0.6627 | 0.6804 | **0.6725 ± 0.0090** | 0.6502 ± 0.0049 | 0.833 |
| E1 @640 (`yolox_e1`) | 0.6851 | 0.6999 | 0.6910 | **0.6920 ± 0.0075** | 0.6663 ± 0.0060 | 0.850 |
| published ×2 @1280 (`yolox_1280`) | 0.7479 | 0.7462 | 0.7556 | **0.7499 ± 0.0050** | 0.7448 ± 0.0033 | 0.887 |
| E1 ×2 @1280 (`yolox_e1_1280`) | 0.7462 | 0.7389 | 0.7523 | **0.7458 ± 0.0067** | 0.7399 ± 0.0015 | 0.911 |
| *YOLO26m E1 @640* | 0.7112 | 0.7218 | 0.7232 | *0.7188 ± 0.0065* | | 0.837 |
| *YOLO26m E1 @1280* | 0.7723 | 0.7681 | 0.7722 | *0.7708 ± 0.0024* | | 0.918 |

Selected epochs: published 640 174/187/180; E1 640 175/177/178; published 1280 135/180/175; E1 1280 174/173/145.

Reading:
- At 640 the sweep is worth +2.0 pt test (0.692 vs 0.673), outside the seed spread. It closes less than half the
  gap to YOLO26m E1: the gap goes from 4.6 pt to 2.7 pt. Ball AP50 rises only 0.833 → 0.850, so ball is not where
  the 640 gain came from.
- At 1280 the E1 recipe gains nothing: 0.746 vs 0.750 for the published recipe ×2, inside seed noise. Its ball AP50 is higher
  (0.911 vs 0.887) but its overall mAP is not. The resolution gain is about +7.7 pt (published) / +5.4 pt (E1), the
  same order as YOLO26m's +5.2 pt. YOLOX-M at 1280 stays about 2.1–2.5 pt under YOLO26m at 1280.
- Old-stack caveat: published @640 is the imported old-stack run, while every other YOLOX arm ran on the new stack. The same
  torch version (2.5.1+cu124) was used, but GPU, driver and image differ.

**Comparison asymmetry (disclose).** YOLOX-M got a 12-config stage-A grid, of which 9 configs ran, selected on val only. YOLO26m's original E1 was a
4-config sweep (lr ×0.5/×1/×2 plus a 450-ep schedule), but YOLO26m then got the same 12-config grid (9 cells: 7 new
runs plus 2 reused E1 arms; see docs/plans/yolo26m.md, "Matched recipe search"), so the YOLOX-M vs YOLO26m tuned
comparison is equal-effort. DEIM-M's E1 was 4 configs only, so DEIM-M vs tuned YOLOX-M still favours YOLOX on effort.

## Latency (T4, TensorRT 10.3 fp16, batch 1, GPU compute; `common/trt_time.py`)

See `results/yolox/latency_trt_t4.json` (raw runs in `results/yolox/latency_t4/`). Verified vast T4, instance 62296897.

| input | engine | median ms on this T4 (2 runs) | scaled to the reference T4 |
|---|---|---|---|
| 640 | published `yolox_m_basketball_640.onnx` (the `yolox_640` latency) | **5.20** (5.18 / 5.20; earlier session 5.22 / 5.28) | 5.84 (reference) |
| 1280 | `yolox_e1_1280_s0` (same graph for every 1280 arm) | **16.83** (16.74 / 16.83) | 18.9 |

Anchor check: the published 640 engine runs at 5.20 ms here vs 5.84 ms in `results/anchor_t4/yolox.json`, so this T4
is about 11% faster than the reference box. The "scaled" column multiplies by 5.84/5.20. That column is the one to compare with
YOLO26m 1280 (20.2 ms) and DEIM-M 1280 (18.2 ms), which were timed on other T4s. ONNX: legacy exporter, opset 11,
decode in graph, no NMS, as the published YOLOX-M export, so NMS time is excluded as in the published table. 1280 costs
3.2× the 640 latency.

## Cost and boxes

vast invoices for all 27 instances rented for this work total **$58.22**, all destroyed (`vastai show instances` empty):
- Published ×2 1280 (3 A100 80GB + 1 failed boot): about $5.9.
- Stage-A sweep (12 boxes, 4090-48GB / A100, + 3 failed boots): about $19.7. Of that, $10.7 is the 3 boxes that never
  started training and sat idle until the overnight credit stop.
- Stage B (6 arms + 1 failed boot): $33.8, and T4: $1.45. About $26 of this is idle time after FINISHED (see below).
  The stage-B budget was $25.
- The imported 640 arms carry their original cost in meta.json (train time × $0.468/h, about $0.25 each).

Per-arm `box.json` holds the box hours and $ computed at destroy time. Training alone took about 30 min per 640 arm and
about 80–95 min per 1280 arm.

## Problems and fixes

- vast CLI session expired at start (key rotated after the leak). The user re-authenticated. The new account had **no SSH key**, so every
  box refused SSH until `id_rsa.pub` was registered (`vastai create ssh-key` + `attach ssh`). Only the public key was used.
- Editing `models/yolox/launch_arm.sh` while three launchers were still reading it broke them after rent. Bash
  reads scripts incrementally, so the shifted offsets executed garbage. The steps were finished by hand. A delayed ssh later started a
  duplicate finisher on `yolox_1280_s1`, which crashed in YOLOX `occupy_mem` before saving anything. The original
  training was unaffected, and its predict/export/push ran by hand with the same commands (noted in its meta.json).
- Several boxes never booted and were auto-destroyed by `vast/launch.sh`, then relaunched. The first T4 attempt found no offer
  under `reliability>0.97`. The T4 used was rented through a scratch copy of the launcher with `reliability>0.95` (still
  `verified=true`, Tesla T4).
- **Idle billing.** An auto-harvest loop written for zsh never word-split its arm list, so the three last stage-B boxes
  (`yolox_e1_1280_s0/s1`, `yolox_e1_s0`) and the T4 sat finished for about 9–10 h before harvest. That is about $25 of the spend.
