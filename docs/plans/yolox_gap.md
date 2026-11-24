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

## Status

- [x] P0 diagnosis
- [ ] P1 post-processing sweep, val → test
- [ ] P2 stage 1 (needs a vast 2FA session)
- [ ] P2 stage 2
- [ ] Write-up: where and why YOLOX-M lags, and what closes it
