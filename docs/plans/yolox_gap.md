# Why tuned YOLOX-M trails tuned YOLO26m, and the cheapest ways to narrow it (2026-11-24)

Follow-up to `docs/plans/yolox.md`. Tuned test mAP@50:95 (3 seeds): YOLO26m 0.729 / 0.784 vs YOLOX-M
0.692 / 0.746 at 640 / 1280, a gap of 3.7 / 3.8 pt, with YOLO26m ahead on 3 of 3 clips at both sizes.
The question: **where does YOLOX-M lose, why, and how much comes back cheaply?** The candidate
explanations to test: post-processing (NMS), box regression, label assignment, and an unfinished lr search.

Rules (fixed before any P1/P2 score):
- Every choice is made on **val** (mean over 3 seeds, harness mAP@50:95). Test is reported for every arm
  and variant that runs, but never used to choose.
- Post-processing variants (P1) are deployable only if they cost no extra forward pass. Flip TTA (2×) and
  seed-WBF (3×) are reported as disclosed upper bounds, not as a YOLOX-M row.
- A training knob (P2) "helps" if its val mean beats the E1 val mean by more than 0.010. That is about 2 SE
  of a 3-vs-3 seed difference at YOLOX's seed sd of about 0.006.
- Published rows are not replaced. Anything adopted becomes a disclosed extra row.

## P0: diagnose from existing dumps (free, done)

`models/yolox/gap/diag.py`, 3 tuned seeds per model, own COCO-style AP (matches the harness to 4 decimals),
output in `results/yolox/_gap/p0_test.json`. Test, YOLO26m minus YOLOX-M:

| | 640 | 1280 |
|---|---:|---:|
| mAP@50:95 | +3.7 | +3.8 |
| mAP@50 | +1.4 | +1.6 |
| mAP@75 | +5.0 | +4.3 |
| player AP50 / AP50:95 | +3.7 / +6.8 | +4.2 / +7.0 |
| ball AP50:95 | +1.3 | +4.5 |
| referee / rim / number AP50:95 | +3.9 / +2.2 / +4.4 | +3.1 / +2.0 / +2.5 |
| mean IoU of true positives (every class) | +1.3 to +1.7 | +0.9 to +1.4 |
| **player recall, crowd IoU > 0.45 (n = 109)** | **+21** (0.68 vs 0.89) | **+27** (0.63 vs 0.90) |
| player recall, crowd IoU (0.2, 0.45] (n = 253) | +3.6 | +3.6 |
| player recall, isolated or crowd ≤ 0.2 (n = 582) | −0.4 to −0.8 | −0.6 to −0.8 |

Crowd IoU is the GT player's max IoU with another GT person (player or referee). Recall is measured at each
model's best-F1 threshold.

Reading:
1. **Two separate deficits.** (a) Crowded players: on isolated players YOLOX-M equals or beats YOLO26m, but on
   players overlapping another person at IoU > 0.45 it finds 21–27 pt fewer. That is the whole player AP50 gap.
   (b) Box tightness: the true positives' mean IoU is 1–2 pt lower on **every** class, which costs mAP@75
   (+4–5 pt) and so mAP@50:95. Player is the largest single contributor (6.8 of the 18.6 per-class points at 640).
2. **The crowd deficit has the NMS signature.** Greedy per-class NMS at IoU 0.45 deletes the second of two
   players whose boxes overlap more than 0.45, so it is lost even when the network fired on both. YOLO26m
   runs no NMS.
3. **Protocol asymmetry, small.** YOLO26m dumps keep conf ≥ 0.001 (max 300), YOLOX-M dumps conf > 0.01. Re-scoring
   YOLO26m at 0.01 costs it 0.3–0.4 pt, so about 0.4 of the 3.7 pt gap is the conf floor, not the model.

## P1: post-processing on raw outputs (no retraining, local CPU)

`models/yolox/gap/raw_dump.py` reads each tuned arm's published ONNX (decode in graph, no NMS) and stores every
candidate with score > 0.001, for the original and the h-flipped image. `models/yolox/gap/post.py` re-applies
post-processing offline. Check: NMS 0.45 at conf > 0.01 on the raw seed-0 test candidates reproduces the published
dump exactly (0.6851). Disclosure: that same smoke test also scored two variants on seed-0 **test** (NMS 0.65 at conf 0.001: 0.6916; flip-WBF 0.55: 0.6971) before this doc was committed. Selection still uses val only.

Variants: NMS IoU 0.45–0.8 at conf 0.001 with max-det 300 (YOLO26m's protocol), player-only NMS IoU, Gaussian
Soft-NMS, flip TTA (NMS or WBF), and 3-seed WBF. The best zero-cost variant on val is reported on test for both sizes.

### P1 results

Val sweep: `results/yolox/_gap/p1_valid_{640,1280}.{log,json}`. Mean of 3 seeds, own AP; the soft-NMS test dumps were
re-scored by the harness and match to 4 decimals. Val mAP rises monotonically with NMS IoU up to 0.8, the grid edge.
Gaussian Soft-NMS (σ 0.3, per class, floor 0.001, max-det 300) beats every hard-NMS IoU at both sizes, so it is
the selected zero-cost variant.

| post-processing | val 640 | test 640 | val 1280 | test 1280 |
|---|---:|---:|---:|---:|
| published (NMS 0.45, conf > 0.01) | 0.6663 | 0.6920 | 0.7400 | 0.7459 |
| NMS 0.45, conf 0.001, max-det 300 (YOLO26m's floor) | 0.6685 | 0.6935 | 0.7412 | 0.7478 |
| NMS 0.8, conf 0.001 | 0.6755 | 0.7005 | 0.7482 | 0.7554 |
| **Soft-NMS σ 0.3 (selected)** | **0.6795** | **0.7059** | **0.7519** | **0.7588** |
| flip TTA + WBF 0.7 (2× forward) | 0.6909 | 0.7118 | 0.7563 | 0.7650 |
| 3-seed WBF 0.6 (3× forward) | 0.6839 | 0.7104 | 0.7618 | 0.7702 |
| *tuned YOLO26m (reference)* | | *0.7290* | | *0.7839* |

Test, YOLO26m minus YOLOX-M, published vs Soft-NMS post-processing:

| | 640 published → soft | 1280 published → soft |
|---|---:|---:|
| mAP@50:95 | +3.7 → **+2.3** | +3.8 → **+2.5** |
| mAP@50 | +1.4 → +0.5 | +1.6 → +0.7 |
| mAP@75 | +5.0 → +3.3 | +4.3 → +2.7 |
| player AP50 | +3.7 → +0.2 | +4.2 → +0.5 |

Reading: post-processing (greedy NMS at 0.45) accounts for about 1.4 of the 3.7 points (≈ 37%) and almost all of
the player AP50 gap. The crowded-player deficit was NMS, not the network. What's left (about 2.3–2.5 pt) is
mostly box tightness (mAP@75), plus the 0.3–0.4 pt from YOLO26m's conf floor, which Soft-NMS's 0.001 floor
now matches. Even 2× flip TTA or a 3-seed ensemble leaves YOLOX-M 1.4–1.9 pt behind a single YOLO26m. Soft-NMS
costs no extra forward pass, but its CPU time grows with the candidate count, so its latency has not been measured.

## P2: training knobs (vast, one box per arm, 3 seeds each, in parallel)

All on the 640 E1 recipe (`sw_s800_lr4_mx50`), through `models/yolox/yolox_m_basketball_merged5_gap.py`. With
defaults, that exp gives losses identical to the published exp; each knob only changes its own term (checked on CPU).

| arm | knob | targets |
|---|---|---|
| `gap_giou` | `iou_loss_type giou` (published: 1 − IoU²) | box tightness |
| `gap_reg10` | `reg_weight 10` (published 5) | box tightness |
| `gap_l1` | `l1_from_start 1` (published: L1 only in the last 30 no-aug epochs) | box tightness |
| `gap_ota` | `simota_topk 20 center_radius 2.5` (published 10 / 1.5) | crowded players (more positives per GT) |
| `gap_lr8` | `basic_lr_per_img` ×8 (published grid edge was ×4) | unfinished lr search |
| `gap_lr16` | ×16 | same |

Each arm predicts val and test once from YOLOX's val-selected `best_ckpt.pth` and exports ONNX, so P1's best
post-processing can be applied to it as well. Stage 2 (after stage 1): combine the knobs that help, then run the
combination at 1280 (3 seeds).

Budget: stage 1 is 18 boxes at about $0.6 each (about 50 min each on an A100 or 4090), about $11. Stage 2 is about $15.
Every box is harvested and destroyed as soon as it finishes (the last YOLOX run lost $26 to idle boxes).

### P2 stage-1 results

All arms are 3 seeds on the 640 E1 recipe through the gap exp. Every arm's test was predicted once, and nothing
was chosen on test. Own AP, matching the harness to 4 decimals. Val is scored with the published post-processing
(the plan's rule); test is reported both ways.

| arm | val mean | Δ val vs E1 | test (published NMS) | test (Soft-NMS 0.3) | test mAP@75 (Soft-NMS) |
|---|---:|---:|---:|---:|---:|
| **E1 baseline** | 0.6663 | | **0.6920** | **0.7059** | 0.822 |
| `gap_lr16` lr ×16 | 0.6850 | **+1.9** | 0.6885 | 0.7021 | 0.834 |
| `gap_reg10` reg weight 10 | 0.6776 | +1.1 | 0.6839 | 0.6980 | 0.817 |
| `gap_ota` topk 20, radius 2.5 | 0.6748 | +0.8 | 0.6741 | 0.6903 | 0.801 |
| `gap_giou` GIoU | 0.6728 | +0.7 | 0.6864 | 0.7001 | 0.821 |
| `gap_lr8` lr ×8 | 0.6725 | +0.6 | 0.6822 | 0.6960 | 0.821 |
| `gap_lr32` lr ×32 (seed 0 only; s1/s2 never started) | 0.6724 | +0.6 | | | |
| `gap_l1` L1 from epoch 0 | diverged | | | | |
| *YOLO26m tuned* | | | *0.7290* | | *0.855* |

Reading:
- **No training knob moves test.** lr ×16 and reg ×10 pass the val rule (+1.9, +1.1). On test, every arm is at or
  below E1 (−0.4 to −1.8 pt), inside or near the test seed spread (sd ≈ 0.008). On val, lr peaks at ×16
  (×8 0.673, ×16 0.685, ×32 0.672).
- **Val does not predict test here.** Each arm selects its checkpoint on the same 96 val images it is compared
  on, so val deltas of 1–2 pt are partly selection noise. Any further knob needs a selection that does not reuse
  val (cross-validation over train+val clips, for example), or it will repeat this.
- Soft-NMS adds +1.3–1.6 pt on top of every trained arm, so the post-processing gain is independent of training.
- `gap_l1` diverged: the L1 target `log(w / stride)` hits `inf` on mosaic-clipped boxes from epoch 18 (all 3 seeds),
  likely why YOLOX only enables L1 after mosaic stops. Fixing it would mean editing YOLOX code, so it was dropped.
  Logs are in `results/yolox/gap_l1_s*/`.
- Cost about $13 of vast credit, including about $2 of duplicate boxes. The launcher's retry wrapper re-rented a box
  whenever a hung post-`STARTED` ssh dropped. Never wrap `launch_arm.sh` in a retry loop. Checkpoints and ONNX are in
  private HF `ortizeg/ffm-yolox-gap_<knob>_s<seed>`.

### Box tightness: ranking or regression? (`models/yolox/gap/rank_vs_reg.py`, test, 3 seeds)

For each GT box, over the raw candidates of its class: the tightest candidate the network produced (max IoU),
the highest-scoring candidate overlapping the GT (what NMS keeps), and a score-weighted vote of its neighbours.

| class (640) | tightest | top-scored | vote | share ≥ 0.75 IoU: tightest / top |
|---|---:|---:|---:|---|
| player | 0.916 | 0.886 | 0.887 | 0.963 / 0.906 |
| ball | 0.845 | 0.811 | 0.812 | 0.856 / 0.767 |
| referee | 0.924 | 0.905 | 0.907 | 0.982 / 0.971 |
| rim | 0.891 | 0.866 | 0.865 | 0.986 / 0.957 |
| number | 0.828 | 0.797 | 0.797 | 0.812 / 0.720 |

At 1280 the pattern is the same: a 2–3 pt IoU gap between tightest and top-scored. In every class, a box about 3 IoU
points tighter than the kept one already exists among the candidates, but it scores lower. YOLO26m's kept player
boxes average 0.916 IoU, the same as YOLOX-M's *tightest* candidate. So a good part of the tightness gap is
**ranking**: YOLOX-M's score (obj × cls) does not track localisation quality. Box voting doesn't fix it, since
it averages in the loose boxes too. Caveat: the max over many candidates is an optimistic oracle, so the true
ranking headroom is below the 3-pt gap.

### P3: rescoring the existing heads (free, no training)

Score = obj^α × cls, Soft-NMS 0.3, E1 seeds (`post.py --only soft0.3_a*`, results `p3_rescore_*.json`):

| α | val 640 | test 640 | val 1280 | test 1280 |
|---|---:|---:|---:|---:|
| 1 (YOLOX default) | 0.6795 | 0.7059 | 0.7519 | 0.7588 |
| 0.75 | 0.6795 | 0.7066 | 0.7524 | 0.7592 |
| 0.5 | 0.6796 | 0.7068 | 0.7526 | 0.7591 |
| 0.25 | 0.6783 | 0.7049 | 0.7519 | 0.7579 |
| 0 (cls only) | 0.6573 | 0.6769 | 0.7256 | 0.7265 |

No reweighting helps (≤ 0.1 pt, within noise); ranking by cls alone loses about 3 pt. Why, per GT on test 640
(`iou_corr.py`): mean Spearman between candidate IoU (candidates ≥ 0.5 IoU) and each score —

| class | obj | cls | obj × cls |
|---|---:|---:|---:|
| player | +0.23 | +0.18 | +0.23 |
| ball | +0.39 | +0.21 | +0.39 |
| referee | +0.17 | +0.05 | +0.16 |
| rim | +0.47 | +0.35 | +0.47 |
| number | +0.22 | −0.02 | +0.23 |

Both heads track localisation quality only weakly, and the class head, despite its IoU-scaled target, tracks it
*worse* than objectness. The ranking headroom is real but no mix of the existing scores reaches it; it needs a
score trained for it (IoU-aware objectness / quality focal loss), which is a head change and a retrain.

### P2 stage 3: head changes (test, 640, Soft-NMS 0.3 unless noted)

E1 reference: Soft-NMS 0.7059 (3 seeds), mAP75 0.822; YOLO26m mAP75 0.855.

| arm | change | seeds | val Soft-NMS | test published | test Soft-NMS | test mAP75 |
|---|---|---:|---:|---:|---:|---:|
| E1 | baseline | 3 | | 0.6920 | 0.7059 | 0.822 |
| gap_qiou | objectness target = IoU (BCE) | 3 | | 0.6874 | 0.7010 | 0.816 |
| gap_qfl | objectness = quality focal loss on IoU | 2 (s0 lost) | 0.6911 | 0.6968 | 0.7053 (E1 same seeds 0.7094) | 0.815 |
| gap_noaug60 | no-aug tail 15 → 60 epochs | 3 | 0.6828 | 0.6871 | 0.7012 | 0.823 |
| gap_tal | TOOD task-aligned assigner (clean-room) | 3 | 0.6666 | 0.6746 | 0.6871 | 0.803 |

Nothing beats E1 on test. QFL's published-NMS number is the best of any arm (+0.5 pt), but under Soft-NMS it trails
E1 on the same seeds by 0.4 pt. The TAL assigner loses 1.9 pt. Its candidates are sparser (fewer than 5 candidates
at IoU ≥ 0.5 for most GTs, so `iou_corr.py` covers only 325 GTs), which is the intended effect of TAL but did not
translate into ranking quality on this dataset with YOLOX's schedule. IoU-aware objectness leaves the score–IoU
correlation unchanged (player 0.22, ball 0.35, rim 0.50), and the longer no-aug tail does too (0.25 / 0.37 / 0.47).
Conclusion: the 3.7 pt gap is not closed by YOLOX-side loss or assignment changes at this budget.

## Status

- [x] P0 diagnosis
- [x] P1 post-processing sweep, val → test (Soft-NMS 0.3: gap 3.7 → 2.3 at 640, 3.8 → 2.5 at 1280)
- [x] P2 stage 1: no knob moves test; val gains are selection noise
- [ ] P2 stage 2: not run (stage 1 gave nothing to combine on test)
- [x] P3 rescoring: no gain; existing scores correlate weakly with IoU
- [x] P2 stage 3: QFL / IoU objectness / long no-aug tail / TAL assigner: none beats E1 on test
- [ ] Write-up: where and why YOLOX-M lags, and what closes it
