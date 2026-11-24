# YOLO26m matched recipe search (vs YOLOX-M): handoff

Status: DONE 2026-11-24 ~08:05 UTC. All 6 final arms collected, test predicted once, private HF verified, all ffm-yolo26m boxes destroyed. Results in docs/plans/yolo26m.md (Matched recipe search).

## Stage A (done)
- Grid: train scale {640, 800 train/640 predict} x lr {x1, x2, x4 of 0.000714} x mixup {0.0, 0.5}; seed 0, val only, cache disk, RTX 4090.
- Reused: yolo26m_e1_lr1 (= s640_lr1_mx0), yolo26m_e1_lr2 (= s640_lr2_mx0); args.yaml differ only in lr0/name.
- New: results/yolo26m/sw_<cfg>/ (7 arms, all with meta.json). SKIPPED (boxes stopped when the vast account ran out of credit): s800_lr1_mx0, s800_lr4_mx0, s640_lr4_mx50.
- Winner: sw_s800_lr1_mx50, val 0.7126 (E1 recipe lr2 = 0.6941).
- 450-epoch variant SKIPPED for time (lead's call; YOLOX skips its counterpart too).

## Stage B (done)
- yolo26m_e1b_s{0,1,2}: train 800, predict 640, lr x1, mixup 0.5, A100 PCIE. Boxes ffm-yolo26m-yolo26m_e1b_s*.
- yolo26m_e1b_1280_s{0,1,2}: train 1600, predict 1280 (x2 rule), same recipe, A100 SXM4. Boxes ffm-yolo26m-yolo26m_e1b_1280_s*.
- On-box finisher: train -> predict valid + test once -> push private HF ortizeg/ffm-yolo26m-<arm> -> FINISHED.
- Collect: models/yolo26m/fetch_arm.sh <label> <arm>; make_meta.py results/yolo26m/<arm> <dph> "<gpu>" --box-hours H --predict-imgsz {640|1280}; destroy box.
- Leftover boxes: `vastai show instances` (labels ffm-yolo26m-*). Destroy anything you find.

## Code changes (default-preserving)
train.py --mixup; run_arm.sh PRED_IMGSZ, PUSH_HF; make_meta.py --predict-imgsz, --no-hf, mixup/cache in recipe.
