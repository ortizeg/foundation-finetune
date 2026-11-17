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
