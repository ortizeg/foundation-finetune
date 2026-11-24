# YOLO26m fine-tuned on merged5

Published recipe (reference): `yolo26m.pt`, 300 ep, imgsz 640, batch 8 (nbs 64), AdamW lr0 0.000714,
momentum 0.9, wd 5e-4, warmup 3 ep, lrf 0.01 linear, close_mosaic 10, patience 100, Ultralytics default aug,
deterministic (Ultralytics 8.4.21). Reference seeds `default_s0-2` are the taxonomy-ablation merged5 runs.
All numbers are harness mAP@50:95 (`common/score.sh`), 96 val / 94 test images.

## Round 2

Stack: Ultralytics 8.4.21 + torch 2.15.0/cu13 on vast RTX 4090 boxes. Weights on private HF
`ortizeg/ffm-yolo26m-<arm>`; per-arm `meta.json` in `results/yolo26m/<arm>/`.

**Stack-effect caveat.** `e1_lr1` is the published recipe unchanged, yet on the new stack it scores
0.6880 val, about 1.5 pt under the old-stack seeds (0.7023 mean). Compare round-2 arms with each other,
not with the old-stack references, unless the gap is well over 1.5 pt.

### E1: equal-effort sweep (val only, seed 0, 640)

| arm | change | val |
|---|---|---|
| e1_lr05 | lr0 x0.5 | 0.6866 |
| e1_lr1 | lr0 x1 (published recipe) | 0.6880 |
| **e1_lr2** | lr0 x2 (0.001428) | **0.6941** |
| e1_ep450 | lr0 x1, 450 ep (early-stopped ep374, best 229) | 0.6906 |

Winner W = lr2. The lead picked it before ep450 finished; ep450 then came in below it, so the choice holds.
Spreads between arms (≤0.75 pt) are about the size of seed noise.

### E1 seeds at 640 (W)

| | s0 | s1 | s2 | mean ± sd |
|---|---|---|---|---|
| W val | 0.6941 | 0.6989 | 0.7045 | 0.6992 ± 0.0052 |
| W test | 0.7112 | 0.7218 | 0.7232 | 0.7188 ± 0.0065 |
| default (old stack) val | 0.7035 | 0.6994 | 0.7042 | 0.7023 ± 0.0026 |
| default (old stack) test | 0.7134 | 0.7200 | 0.7150 | 0.7161 ± 0.0034 |

W on the new stack matches the published recipe on the old stack (val -0.3 pt, test +0.3 pt): the sweep
recovered roughly the stack loss, and nothing more.

### E2: 1280 input (W, batch 8 fits on 24 GB)

| seed | val | test | best ep |
|---|---|---|---|
| s0 | 0.7607 | 0.7723 | 233 |
| s1 | 0.7572 | 0.7681 | 271 |
| s2 | 0.7603 | 0.7722 | 266 |
| mean ± sd | 0.7594 ± 0.0019 | 0.7708 ± 0.0024 | |

+6.0 pt val / +5.2 pt test over W at 640, far outside seed noise: the clear round-2 gain.
Latency (best seed by val, s0): see `results/yolo26m/latency_trt_t4.json` and below.

T4, TensorRT 10.3 fp16, batch 1, GPU compute (`common/trt_time.py`): **20.2 ms median** (p99 21.8 ms;
first run 19.7 ms) at 1280, vs the published 5.85 ms at 640, about 3.4x slower for +5-6 pt.
ONNX exported on the box (opset 17, simplify); T4 box ~0.2 h x $0.167 ≈ $0.04, destroyed.

### E3: data subsets (W, epochs scaled to ≥60% of full-run steps)

| subset | train img | epochs | val | test |
|---|---|---|---|---|
| frac25_draw0 | 163 | 498 | 0.6626 | 0.6867 |
| frac25_draw1 | 141 | 580 (stopped 276) | 0.6151 | 0.6304 |
| frac50_draw0 | 254 | 327 | 0.6798 | 0.7172 |
| frac50_draw1 | 250 | 327 | 0.6419 | 0.6842 |
| full (W s0-2) | 464 | 300 | 0.6992 | 0.7188 |

Draw-to-draw spread (4-5 pt at both fractions) is as large as the 25%→50% step, so one draw per fraction
would mislead; with two draws, half the data costs about 3.8 pt val, a quarter about 6.0 pt.

### Cost

About $11 of the $20 budget on 4090 boxes (finished arms + sweep + ~$1.2 dead boots), plus the T4 timing box.

## Matched recipe search (vs YOLOX-M) — 2026-11-23/24

Gives YOLO26m the same 12-config grid YOLOX-M got: train scale {640, 800 train → 640 predict} × lr0 {×1, ×2, ×4 of
0.000714} × mixup {0.0 (Ultralytics default), 0.5}. Seed 0, val only, harness mAP@50:95 on the val dump predicted at
640 with the same predict.py. Everything else follows the E1 recipe (300 ep, AdamW, batch 8, nbs 64, close_mosaic 10,
patience 100). New arms ran on RTX 4090 with `cache=disk`, like the E1 seeds. The weights were not pushed. Arms are in
`results/yolo26m/sw_<cfg>/`.

| config | val mAP@50:95 | val ball AP50 | source |
|---|---|---|---|
| **s800_lr1_mx50** | **0.7126** | 0.865 | new (winner) |
| s800_lr2_mx50 | 0.7110 | 0.865 | new |
| s640_lr1_mx50 | 0.7102 | 0.831 | new |
| s640_lr2_mx50 | 0.7085 | 0.866 | new |
| s800_lr4_mx50 | 0.7061 | 0.883 | new |
| s800_lr2_mx0 | 0.6972 | 0.848 | new |
| s640_lr2_mx0 | 0.6941 | 0.856 | reused `yolo26m_e1_lr2` (E1 recipe) |
| s640_lr4_mx0 | 0.6939 | 0.834 | new |
| s640_lr1_mx0 | 0.6880 | 0.857 | reused `yolo26m_e1_lr1` |
| s800_lr1_mx0, s800_lr4_mx0, s640_lr4_mx50 | — | — | **skipped**: boxes stopped when the vast account ran out of credit mid-run |

The reused arms match the grid exactly: their args.yaml files differ only in lr0 and name (640, mixup 0.0, 300 ep).
Mixup 0.5 accounts for most of the gain: all five mixup arms beat every mixup-0 arm, by +1.4 to +2.2 pt at matched
lr. Training at 800 adds little (about +0.3 pt at matched lr and mixup). The 450-epoch variant of the winner was **skipped**
for time (the lead's call; YOLOX skipped its schedule variant too). The host of s800_lr1_mx50 and s800_lr2_mx50 went
offline after FINISHED. Their val dumps were already fetched; their sweep checkpoints were lost, and stage B retrains
anyway.

### Stage B: winner recipe (lr ×1, mixup 0.5), 3 seeds, test predicted once per arm

| arms | train → predict | val mean ± sd | test mean ± sd | test ball AP50 | GPU |
|---|---|---|---|---|---|
| `yolo26m_e1b_s{0,1,2}` | 800 → 640 | 0.7101 ± 0.0079 | **0.7290 ± 0.0015** | 0.856 | A100 PCIe 40GB |
| `yolo26m_e1_s{0,1,2}` (E1, lr ×2, 640) | 640 → 640 | 0.6992 ± 0.0052 | 0.7188 ± 0.0065 | 0.837 | RTX 4090 |
| `yolo26m_e1b_1280_s{0,1,2}` | 1600 → 1280 | 0.7646 ± 0.0036 | **0.7839 ± 0.0068** | 0.934 | A100 SXM4 40GB |
| `yolo26m_1280_s{0,1,2}` (E2, lr ×2) | 1280 → 1280 | 0.7594 ± 0.0019 | 0.7708 ± 0.0024 | — | RTX 4090 |

Per seed (val / test): e1b s0 0.7179/0.7277, s1 0.7022/0.7287, s2 0.7101/0.7307; e1b_1280 s0 0.7645/0.7764,
s1 0.7611/0.7858, s2 0.7682/0.7895. The 1600 → 1280 arms follow the YOLOX ×2 rule. Batch 8 fit at 1600 (30 GB peak),
so there was no batch-4 fallback. The matched search gains about +1.0 pt test at 640 and +1.3 pt at 1280. That is
larger than the seed sd, but on 94 test images it is still small. The GPU type changed from the E1/E2 arms
(A100 vs 4090), which is a minor confound. Private HF: `ortizeg/ffm-yolo26m-yolo26m_e1b_{s0,s1,s2,1280_s0,1280_s1,1280_s2}`.
No new T4 timing: the 1280 engine is the same network at the same input, so `latency_trt_t4.json` (20.2 ms) stands.

Cost: about $6 for the sweep (7 logged arms $3.3, plus 3 skipped arms and failed or flaky boots) and about $7.5 for
stage B ($7.1 logged plus one replaced box), about $13–14 in total.
