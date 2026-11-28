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
