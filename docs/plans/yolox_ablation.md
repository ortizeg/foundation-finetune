# YOLOX-M accuracy ablation (started 2026-11-27)

Goal: close the gap to YOLO26m on basketball (test mAP@50:95 0.692 vs 0.719 at 640; 0.750 vs 0.771 at 1280) with
the research-map arms (A dual head + ProgLoss, B Dense O2O + MAL, C tiny-box rule, D DFL at 1280, E soft labels /
QFL, F output KD), after fixing the recipe and init.

**Protocol.**
- Recipe E1: train 800 ±5×32, select and score at 640, lr ×4, mixup 0.5, 200 epochs, AdamW.
  Code: YOLOX `main` with the adopted speed flags, incl. `cuda_graphs`.
- Seeds: 3 per arm, paired. Move to 5 if arms land inside seed noise; best-epoch val sd ≈ 0.4–0.7 pt.
- Selection on val (96 images) only. Test (94 images) stays sealed until the final comparison.
- Metrics: the harness's mAP, mAP@75, AP@0.85/0.95; AP for player, ball, number; tightness, measured on the
  best-scored matched box per GT: mean IoU, share ≥ 0.9, signed person edge offsets.
  Script: `models/yolox/ablation_table.py`.
- Machine: 8× RTX 4090, one seed per GPU (`models/yolox/wave_run.sh`), ~12.5 min per run.

## Wave 1: augmentation, init, COCO test size (2026-11-27, ~$7)

Raw: `results/yolox/ablation_w1/` (`table_valid.json`, per-arm dumps and logs).

| arm (val, 3 seeds) | mAP | Δ (per seed) | mAP75 | AP@0.85 | ball AP | number AP | share IoU ≥ 0.9 |
|---|---:|---|---:|---:|---:|---:|---:|
| **E1** (COCO `yolox_m.pth` init) | 67.30 ± 0.65 | | 77.54 | 45.81 | 57.48 | 55.31 | 40.89 |
| **o365init** (Objects365 → COCO checkpoint, 47.0 COCO AP) | **68.82 ± 0.42** | **+1.53** (+1.23 / +1.53 / +1.83) | 78.46 | **49.32** | 58.65 | **58.60** | **43.14** |
| hsvoff (no colour jitter) | 67.07 | −0.23 (−0.70 / −0.18 / +0.19) | 77.17 | 42.58 | 59.62 | 55.33 | 40.81 |
| scalenarrow (mosaic scale 0.75–1.25) | 66.76 | −0.53 (−0.37 / −0.79 / −0.43) | 77.16 | 42.27 | 57.67 | 56.92 | 40.92 |
| mos50 (mosaic 0.5) | 66.68 | −0.61 (−0.75 / −0.83 / −0.27) | 76.27 | 43.99 | 57.09 | 56.07 | 41.58 |
| scalewide (mosaic scale 0.1–2.0) | 66.52 | −0.78 (−1.54 / −0.34 / −0.45) | 76.18 | 42.55 | 56.99 | 53.83 | 40.14 |
| mos0 (no mosaic → no mixup or affine either) | 61.09 | **−6.20** (−6.76 / −5.89 / −5.96) | 67.95 | 33.36 | 46.56 | 52.30 | 36.05 |

- **The Objects365 → COCO init helps basketball: +1.5 pt val, positive in all three seeds.** That's beyond the seed
  spread, even though it tied on COCO (47.0 vs 46.9). The gain is largest at strict IoU (AP@0.85 +3.5, share
  ≥ 0.9 +2.3) and on numbers (+3.3). **New baseline init.**
- **Mosaic is essential:** −6.2 pt without it, ball −10.9. In YOLOX, turning mosaic off also removes mixup and the
  affine jitter. Half mosaic is −0.6 (negative in all seeds).
- **The current mosaic scale (0.5–1.5) is the best of the three tried.** Narrower and wider are both slightly worse.
- **HSV off is a tie overall** (ball +2.1, AP@0.85 −3.2). Keep colour jitter.
- **Tightness:** YOLOX person boxes are not shrunk (edge offsets ≈ 0%), so the strict-IoU gap is about ranking,
  as in `yolox_gap.md`.
- **COCO test-size check** on the Objects365 → COCO checkpoint: COCO val AP 47.0 / 47.2 / 47.4 / 47.3 / 46.5 at
  640 / 704 / 768 / 800 / 896. The +0.4 peak doesn't justify an 800-px COCO fine-tune; COCO stays at 640.
- The new-code E1 (val 67.30) matches the old-stack E1 (66.63) within seed noise.

**Decisions:** baseline = E1 recipe + Objects365 → COCO init. Augmentation unchanged. Next: arms C (tiny-box rule)
and E (soft labels / QFL) on the single SimOTA/loss path (YOLOX PR #24), then A → B, D at 1280, F.
Notes for later: 5 seeds if arms land within ~1 pt; an 800-px COCO fine-tune only if a later need appears.

## Wave 2: arms C and E on the Objects365 → COCO init (2026-11-27, ~$5 incl. a bad host)

First attempt on vast machine 149082 (California): a CUDA "unspecified launch failure" on one GPU, a loader-worker
segfault, then every process segfaulted at once. Results discarded (`results/yolox/ablation_w2_badhost_149082/`);
machine listed in `vast/bad_machines.txt`. `wave_run.sh` now requires a clean exit plus the "Training of experiment is
done" line (an earlier best checkpoint no longer counts as finished) and retries a failed job once. Rerun on the wave-1
host (machine 148978), YOLOX `main` at PR #25. Raw: `results/yolox/ablation_w2/`.

| arm (val, 3 seeds) | mAP | Δ vs base (per seed) | mAP75 | AP@0.85 | ball AP | number AP | share IoU ≥ 0.9 |
|---|---:|---|---:|---:|---:|---:|---:|
| base (E1 + Objects365 → COCO init) | 67.88 ± 0.47 | | 77.14 | 47.71 | 56.86 | 59.02 | 43.04 |
| **ctiny** (`tiny_px 16`, `tiny_min_k 2`) | **68.47 ± 0.39** | **+0.59** (+0.30 / +0.59 / +0.87) | 78.39 | 47.31 | **58.70** | 58.37 | 44.08 |
| eboth (`soft_cls_cost 1 qfl_cls 1`) | 67.88 | 0.00 (−0.09 / −0.31 / +0.39) | 77.81 | 47.74 | 56.44 | 58.01 | 43.22 |
| eqfl (`qfl_cls 1`) | 67.73 | −0.15 (−0.13 / −0.54 / +0.21) | 78.24 | 47.62 | 56.85 | 58.67 | 42.96 |
| ecost (`soft_cls_cost 1`) | 67.08 | −0.80 (−0.63 / −1.85 / +0.08) | 76.91 | 46.00 | 54.84 | 58.33 | 43.10 |

"Tiny" = max(w, h) < 16 input px: 84% of balls and 93% of numbers at the 800-px training scale, nothing else (rims
≥ 24 px). 12 px, the first idea, would have caught only 6% of balls.

**Refactor control** (`results/yolox/refactor_control/`): this wave's base came in ~1 pt below wave 1's identical arm
on every seed, so the pre-refactor `main` (8543259) and current `main` were run side by side on the same host, seeds
0–3: **68.67 vs 68.58 (Δ −0.09; per seed +0.61 / −1.11 / −0.13 / +0.28)**. The refactor is equivalent. The same
config, code and host also gave 68.58 here against 67.88 in wave 2 (seeds 0–2: 68.81 / 68.30 / 68.69 vs 67.91 /
68.33 / 67.39): **run-to-run noise is about ±0.5–1 pt per run even on paired seeds** (CUDA graphs + non-deterministic
cuDNN are not bit-reproducible), so seed pairing does not remove it.

Reading:
- **C helps a little, as designed:** +0.6 overall with the ball +1.8, mAP75 +1.3 and more boxes at IoU ≥ 0.9,
  positive in all three seeds. But +0.6 is inside the noise found above. It needs 5+ seeds (with the base
  re-run alongside) before adoption.
- **E on its own does not help this head.** QFL ties, both together tie, the soft cost alone is −0.8 (ball −2.0).
  That matches earlier QFL/DINOX results on basketball. It stays on the list only as a stack on A (dual head), which
  is the placement the research map gave it.
- Wave-to-wave comparisons are not reliable at the ~1 pt level; compare within a wave, against a base run in it.

## Wave 3: A (dual head) + C confirmation (2026-11-27, ~$3)

Utah host (machine 10058), YOLOX `main` at #26. Raw: `results/yolox/ablation_w3/`. New columns, from raw (pre-NMS)
candidates (`predict.py --raw`): per-GT Spearman of score vs IoU over same-class candidates with IoU ≥ 0.5
("rank ρ"), and the IoU gap between the tightest candidate and the top-scored one ("tight gap").

| arm (val) | seeds | mAP | Δ vs base (per seed) | AP@0.85 | share IoU ≥ 0.9 | rank ρ | tight gap | top-scored IoU |
|---|---|---:|---|---:|---:|---:|---:|---:|
| base | 5 | 68.45 | | 48.65 | 43.29 | +0.20 | 2.60 | 85.34 |
| ctiny | 5 | 68.30 | −0.15 (+0.19 / −0.58 / +0.20 / −0.37 / −0.18) | 47.47 | 41.85 | +0.21 | 2.62 | 85.23 |
| dual, o2o NMS-free | 3 | 66.24 | **−2.26** (−2.20 / −2.97 / −1.59) | 41.51 | 40.53 | −0.16 | **0.33** | 84.87 |
| dual, o2m + NMS | 3 | 65.96 | −2.53 (−2.98 / −3.13 / −1.49) | 40.61 | 39.72 | | | |

- **C is not confirmed.** With 5 seeds it is −0.15 with mixed signs; wave 2's +0.6 was noise. Not adopted.
- **A loses 2.3 pt on basketball.** It does what it was designed to do: the kept box is almost the tightest candidate
  (gap 2.60 → 0.33). But the candidates themselves are looser (top-scored IoU 85.3 → 84.9, AP@0.85 −7), and the o2m
  branch also drops 2.5 pt. Leading explanation: ProgLoss ends at 0.1 weight on o2m, which starves the shared towers
  of dense supervision on 464 images; YOLO26 / YOLOv10 train the dual head for hundreds of COCO epochs.
  Wave 4 tests constant 0.5 / 0.5 and an end point of 0.5 / 0.5.

## Incident: COCO NaN from fp16 area overflow (fixed, YOLOX #28)

The first COCO ablation arm (base) was NaN in the IoU loss from iteration 1; every step was skipped by the
GradScaler, so nothing trained (~$2 lost). Cause: N6's `iou_nosync` (#22) replaced `torch.prod` with `w * h`. Under
autocast `torch.prod` runs in fp32, but a plain multiply runs in fp16, so boxes over ~256 × 256 px overflow 65504
(inf − inf = NaN). Basketball boxes stay under ~160 px, so every basketball run (waves 1–3 included) was unaffected.
Fix: `IOUloss` in fp32, with a regression test on large fp16 boxes. The COCO driver now stops an arm after 5 NaN
log lines. Lesson: the equivalence tests used fp32 CPU data and small synthetic boxes. Dtype/autocast behaviour
needs tests with fp16 inputs at real data scales.

## Wave 4: relative objectness target + dual-head weighting (2026-11-27, ~$3)

Raw: `results/yolox/ablation_w4/`. Same Utah host, YOLOX `main` at #27/#28.

| arm (val) | seeds | mAP | Δ vs base (per seed) | mAP75 | AP@0.85 | ball AP | rank ρ | tight gap |
|---|---|---:|---|---:|---:|---:|---:|---:|
| base | 5 | 67.76 | | 77.20 | 46.91 | 56.33 | +0.20 | 2.66 |
| **objrel** (`obj_rel_target 1`) | 5 | **68.17** | **+0.41** (+0.51 / −0.12 / +1.04 / −0.30 / +0.91) | 78.41 | 47.05 | **58.91** | +0.20 | 2.57 |
| dualend55, o2o (ProgLoss → 0.5 / 0.5) | 3 | 67.60 | −0.24 (−2.04 / +1.34 / −0.02) | 78.06 | 44.90 | 57.68 | +0.08 | 0.35 |
| dualend55, o2m + NMS | 3 | 67.84 | 0.00 (−1.47 / +1.38 / +0.08) | 78.26 | 45.22 | 57.89 | | |
| dualconst, o2o (0.5 / 0.5 throughout) | 3 | 67.34 | −0.50 (−0.65 / −0.59 / −0.27) | 76.93 | 44.19 | 59.51 | −0.09 | 0.42 |
| dualconst, o2m + NMS | 3 | 66.95 | −0.89 | 77.13 | 43.08 | 58.96 | | |

- **objrel: +0.4, ball +2.6, mAP75 +1.2, 3 of 5 seeds positive.** That's within the ±0.5–1 pt run-to-run noise. And
  the mechanism it targets did not move: rank ρ +0.20 → +0.20, tight gap 2.66 → 2.57. So the gain, if real, is not
  coming from better ranking. Not adopted on this evidence; candidate for a COCO arm.
- **Dual head: keeping more o2m weight recovers most of A's loss** (−2.3 with ProgLoss to 0.1 / 0.9 → −0.2 / −0.5
  with 0.5 / 0.5 at the end). That supports the starved-towers explanation. It still doesn't beat base on basketball.
  The o2o branch keeps picking nearly the tightest candidate (gap ≈ 0.4), but those candidates are looser (AP@0.85
  −2 to −3). Ball AP is up in every dual variant (+1.4 to +3.3).
- **Net after four waves:** on basketball val, nothing beats the E1 + Objects365 → COCO baseline by more than the
  noise. The Objects365 init (+1.5, wave 1) is the only clear gain. The COCO ablation (running, one box per arm)
  will say whether these changes help with 118k images.

## COCO ablation switched to YOLOX-S (2026-11-28)

The M COCO arms were stopped. The COCO ablation now runs on YOLOX-S (depth 0.33, width 0.50, ~9 M params). That's
about 2× faster per run, so even with a fresh S Objects365 pretrain the paper ablation finishes sooner and costs less.

- **S Objects365 pretrain:** 20 epochs, 8× RTX 4090, ~6 h. **Objects365 val5k AP 18.9.** Exp
  `exps/perf/yolox_s_objects365_pretrain.py` (YOLOX #29). Log: `results/yolox/o365_s_e20/`. The checkpoint is kept
  locally (not in git).
- **COCO arms (running, one 8× 4090 box each, ~$28/h total):** base, dual (`dual_head 1`), ctiny
  (`tiny_px 16 tiny_min_k 2`), eqfl (`qfl_cls 1`), eboth (`soft_cls_cost 1 qfl_cls 1`), objrel (`obj_rel_target 1`).
  Each is an 80-epoch fine-tune from the S Objects365 checkpoint with `exps/perf/yolox_s_coco_ft_o365.py`, scored on
  val2017; dual is scored o2o NMS-free and o2m with NMS. Winners get confirmed on M before they go to basketball.

### COCO-S results (2026-11-28, val2017, 1 seed each, ~$60 incl. two bad hosts)

Raw: `results/yolox/coco_abl_s/` (checkpoints kept locally, not in git). YOLOX `main` at #29. About 45 min per arm on
a good 8× 4090 host.

| arm | AP | Δ | AP50 | AP75 | APs | APm | APl | AR100 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **base** | **40.2** | | 58.8 | 43.7 | 23.8 | 44.2 | 51.9 | 58.1 |
| ctiny (`tiny_px 16 tiny_min_k 2`) | 40.2 | ±0.0 | 58.8 | 43.4 | 23.4 | 44.4 | 52.0 | 58.2 |
| objrel (`obj_rel_target 1`) | 40.2 | ±0.0 | 58.7 | 43.7 | 23.6 | 44.2 | 52.2 | 58.0 |
| eboth (`soft_cls_cost 1 qfl_cls 1`) | 38.7 | −1.5 | 55.9 | 42.1 | 22.4 | 42.8 | 49.2 | 56.9 |
| dual, o2m + NMS | 38.1 | −2.1 | 57.1 | 40.9 | 23.4 | 42.0 | 48.3 | 56.6 |
| dual, o2o NMS-free | 37.4 | −2.8 | 55.7 | 40.3 | 22.6 | 41.4 | 46.9 | 57.9 |
| eqfl (`qfl_cls 1`) | 33.6 | −6.6 | 50.8 | 36.9 | 20.0 | 37.0 | 41.6 | 54.8 |

- **Nothing beats base.** ctiny and objrel tie exactly, so their basketball deltas were noise. COCO noise is about
  ±0.2 AP, so the losses of 1.5 or more are real.
- **ctiny:** SimOTA already gives tiny GTs candidates, because it accepts points within 2.5 strides of the centre. The
  STAL-style fix targets TAL's centre-inside-box rule, which YOLOX doesn't have.
- **eqfl:** no NaNs, but conf_loss sits about 1 to 1.3 above base for the whole run. YOLOX scores a box as obj × cls,
  with obj still trained to 1. An IoU-quality class target then fights objectness and lowers loose boxes' scores
  twice.
- **dual:** it loses even with 118k images, mostly APl (−4 to −5). It needs a from-scratch or long schedule, not an
  80-epoch fine-tune from an o2m checkpoint.
- **Hosts:** 45551 hung in D-state I/O wait at startup (now in `bad_machines.txt`). 10058 and 9488 ran 2–3× slower,
  so the objrel arm was restarted on a finished fast box.

**Next (agreed 2026-11-28):** a clean-room TAL assigner (TOOD paper) as a COCO-S ladder: tal; tal with no
objectness (quality folded into cls); then +STAL and +dual on top. If that doesn't help: pretrain the full combined
pipeline on Objects365, fine-tune on COCO, and if it beats base, ablate by adding one change at a time.

### TAL ladder on COCO-S (2026-11-28, ~$45 incl. slow hosts)

YOLOX #30: a clean-room TAL assigner from the TOOD paper, plus the joint score. Same protocol: 80 epochs from the S
Objects365 checkpoint, val2017, 1 seed. **base2** (a base rerun) scored 40.4, against 40.2 before. That puts COCO
noise at about ±0.2, and the base used below is the mean, 40.3.

| arm | AP | Δ | AP50 | AP75 | APs | APm | APl | AR100 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| base (mean of 2) | 40.3 | | 58.9 | 43.7 | 23.6 | 44.4 | 51.9 | 58.0 |
| tal (`tal 1`, YOLOX losses kept) | 39.5 | −0.8 | 58.0 | 42.8 | 21.6 | 44.0 | 53.8 | 55.5 |
| taljoint (`tal 1 tal_joint 1`) | 37.0 | −3.3 | 54.5 | 39.5 | 20.1 | 40.4 | 48.6 | 53.0 |
| talstal (+ `tiny_px 16`) | 37.0 | −3.3 | 54.9 | 39.4 | 19.9 | 40.5 | 47.7 | 53.0 |
| taldual, o2m + NMS | 35.9 | −4.4 | 54.6 | 38.3 | 19.9 | 39.7 | 46.3 | 52.0 |
| taldual, o2o NMS-free | 35.8 | −4.5 | 53.5 | 38.5 | 20.2 | 39.2 | 45.9 | 51.7 |

- **TAL assignment itself nearly ties SimOTA (−0.8) and shows TAL's usual trade-off:** APl +1.9, APs −2.0. Only
  anchor centres inside the box are candidates, so small boxes get few, which is what STAL fixes.
- **The joint score cost another −2.5, and that loss is my design, not the paper's.** It was normalised by the
  number of positives, so the score loss came out about 4× weaker than base's obj + cls (0.7 vs 2.5 at the end). The
  box loss also treated all 13 positives per gt equally (IoU loss 2.8 vs 2.1 early). Fix: `tal_weighted` (YOLOX #31)
  weights each positive's box loss by t̂ and normalises by Σt̂.
- The eval already keeps boxes down to 0.001 confidence, so the recall drop is real, not a threshold cut.
- **Cost:** TAL is free. On one 4090 a head step takes 16.6 ms with SimOTA, 16.7 ms with TAL and 17.0 ms with the joint
  score (B 16, 640 px, 40 gts per image). Most of tonight's hosts ran 2–3× slower than the morning's, which explains
  the long runs.
- **Next:** talw (weighted joint score), talstal2 (plain TAL + STAL) and talwstal (both fixes together).

### Loss-balance fixes (2026-11-29, ~$20)

| arm | AP | Δ | AP50 | AP75 | APs | APm | APl | AR100 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| base (mean of 2) | 40.3 | | 58.9 | 43.7 | 23.6 | 44.4 | 51.9 | 58.0 |
| **talw** (`tal 1 tal_joint 1 tal_weighted 1`) | **41.1** | **+0.8** | 59.7 | 44.6 | 24.0 | 45.5 | 54.3 | 58.2 |
| **talwstal** (talw + `tiny_px 16`) | **41.2** | **+0.9** | 59.9 | 44.6 | 23.9 | 45.3 | 54.5 | 58.3 |
| talstal2 (`tal 1 tiny_px 16`) | 39.5 | −0.8 | 58.1 | 42.7 | 21.3 | 43.9 | 52.9 | 55.8 |
| eqfl2 (`qfl_cls 1 qfl_norm 1`, value-matched) | 35.1 | −5.2 | 54.3 | 38.3 | 20.5 | 39.1 | 44.4 | 54.8 |

- **First win: TAL + joint score + TOOD-style weighting = +0.8 to +0.9**, from two runs on different hosts (4× the
  noise). The gain shows on every metric and most on APl (+2.5). Weighting alone took taljoint from 37.0 to 41.1, so
  the unweighted joint loss was the problem, not TAL.
- **STAL-style `tiny_px 16` does nothing**, on plain TAL or on talw. TAL's small-object loss on plain TAL (−2.0 APs)
  is not about gts under 16 px. With the weighted joint score APs is back at base level anyway.
- **eqfl's −6.6 is mostly structural.** Value-matched scaling recovers only +1.5, and objectness loss stays above
  base all run. Training cls toward IoU while obj targets 1 makes them fight. The same quality target on the joint
  score obj × cls works (talw).
- **Lesson (protocol):** a changed loss form must keep the replaced loss's scale (published normalisation, or
  value-matched), and the starting loss magnitude must be checked at real data scale before launch. The first
  qfl_norm (#32) inflated the loss ~30×. It was caught at epoch 2 and fixed in #33.
- **Ops:** killing `yolox.tools.train` leaves the DDP ranks (`multiprocessing.spawn`) running on the GPUs, so kill
  those too. They slowed eqfl2 about 2.5× until removed.
