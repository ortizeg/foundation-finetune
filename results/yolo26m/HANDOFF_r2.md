# yolo26m round 2 handoff (E1 / E2 / E3)

Agent was cut off mid-run. State at handoff (2026-11-17 ~18:10Z). Budget $20; spent so far ~$3.5
(sweep boxes, see ledger below); 10 boxes alive at ~$4.3/h total.

## Published recipe (verified)
yolo26m.pt, 300 ep, imgsz 640, batch 8 (nbs 64), AdamW lr0 0.000714, momentum 0.9, wd 5e-4,
warmup 3 ep (warmup_bias_lr 0), lrf 0.01 linear, close_mosaic 10, patience 100, Ultralytics default aug,
deterministic. Source: YOLOX/training_results/taxonomy_ablation/yolo26m/5c_seed*/args.yaml (Ultralytics 8.4.21).
Round-2 stack on vast: ultralytics 8.4.21 + torch 2.15.0/cu13 (pip resolved it; now pinned in setup_box.sh).

## Done (local, scored with common/score.sh, harness val mAP@50:95)
| arm | val | test | note |
|---|---|---|---|
| default_s0/1/2 (taxonomy-ablation merged5 seeds, default recipe) | 0.7035 / 0.6994 / 0.7042 | 0.7134 / 0.7200 / 0.7150 | reference, meta.json written |
| yolo26m_e1_lr05 (lr0 x0.5) | 0.6866 | - | HF pushed |
| yolo26m_e1_lr1 (lr0 x1, = default recipe on new stack) | 0.6880 | - | HF pushed |
| yolo26m_e1_lr2 (lr0 x2) | 0.6941 | - | HF pushed; **E1 winner (lead decision, made before ep450 finished)** |
| yolo26m_e1_ep450 (lr x1, 450 ep) | 0.6906 | - | early-stopped ep374 (best 229); below lr2 so decision holds; meta written, box destroyed |
| yolo26m_e1_s0 (= lr2 run, seed 0) | 0.6941 | 0.7112 | test predicted once from _ckpt/yolo26m_e1_lr2.pt; meta written |
| yolo26m_frac50_d0 | 0.6798 | 0.7172 | 327 ep budget, best ep261; meta written, box destroyed |
| yolo26m_frac25_d0 | 0.6626 | 0.6867 | 498 ep budget, best ep481; meta written, box destroyed |
| yolo26m_frac25_d1 | 0.6151 | 0.6304 | 580 ep budget, early-stopped 276 (best 176); meta written, box destroyed |
Checkpoints of finished sweep arms: results/yolo26m/_ckpt/<arm>.pt (also on private HF ortizeg/ffm-yolo26m-<arm>).
Note: lr1 on the new stack scores 1.5 pt under the same recipe's old-stack seeds on val; flag in the report.

## Boxes (labels ffm-yolo26m-r2-*, env files in vast/instances/)
- 61104159 e1_ep450: training (`/workspace/yolo26m_e1_ep450.log`, finisher `/workspace/finish.log`; predicts valid, pushes HF).
- 61106035 e1_s1, 61106065 e1_s2, 61106092 1280_s0, 61106117 1280_s1, 61106163 1280_s2,
  61106183 frac25_d0, 61106220 frac25_d1, 61106250 frac50_d0, 61106287 frac50_d1:
  rented by models/yolo26m/prep_box.sh, running setup_box.sh (log /workspace/setup.log, local
  scratchpad y26/prep_<run>.log prints SETUP_DONE). NO training started on them yet: they wait for the winner.
  If a box never boots, destroy it and rerun `models/yolo26m/prep_box.sh <label>`.

## Steps left
1. When ep450 prints FINISHED: `models/yolo26m/fetch_arm.sh ffm-yolo26m-r2-e1_ep450 yolo26m_e1_ep450`; destroy 61104159.
2. Winner W = max harness val among lr05 / lr1 / lr2 / ep450 (currently lr2 = `--lr-mult 2`; ep450 = `--lr-mult 1 --epochs 450`).
3. yolo26m_e1_s0 = the winner's sweep run: predict test ONCE (copy results/yolo26m/_ckpt/<winner>.pt to a box,
   `python predict.py --weights ... --split test --imgsz 640 --out test.json`), copy its valid.json/results.csv, score.
4. Start (each `ENVS="PREDICT_TEST=1" models/yolo26m/start_remote.sh <label> <arm> <W flags> ...`):
   - e1_s1 / e1_s2: `<W> --seed 1|2 --cache disk`, arms yolo26m_e1_s1/2
   - 1280_s{0,1,2}: `ENVS="PREDICT_TEST=1 IMGSZ=1280"`, `<W> --seed k --cache disk`, arms yolo26m_1280_s{k}
     (batch 8 at 640 used 4.8 GB; if 1280 OOMs on 24 GB use `--batch 4`, nbs 64 keeps the effective batch; record it)
   - frac: `<W> --data /workspace/data/subsets/fracXX_drawY/yolo/data.yaml --cache disk --epochs E`,
     E (>=60% of full-run steps; W's epochs x): frac25_d0 (163 img) 498, frac25_d1 (141) 580, frac50_d0 (254) 327,
     frac50_d1 (250) 327 for a 300-epoch W (multiply by 1.5 if W = ep450). Arms yolo26m_frac{25,50}_d{0,1}.
   cache disk = same pixels, deterministic, only faster (sweep ran uncached).
5. Per arm when FINISHED: fetch_arm.sh (scores valid+test), `python models/yolo26m/make_meta.py results/yolo26m/<arm> <dph> "RTX 4090" --box-hours H [--subset fracXX_drawY]`, destroy box.
6. E2 latency: export the best 1280 seed to ONNX (`YOLO(best).export(format="onnx", imgsz=1280, opset 17, simplify)`),
   on a T4 box: `python common/trt_time.py model.onnx --shape images:1x3x1280x1280 --out results/yolo26m/latency_t4_1280.json`
   (pip tensorrt-cu12==10.3.0 torch); compare to published 5.85 ms @640.
7. Append "Round 2" section to docs/plans/yolo26m.md (file not yet created).

## Cost ledger (box-hours x $/h)
lr05 1.08h x 0.477; lr2 1.07h x 0.382; lr1 0.86h x 0.408; three dead boots (~0.3-0.4h each x ~0.43);
ep450 61104159 0.382/h running.


## Round-2 continuation (2026-11-17 ~19:25Z): lead picked W = lr2 (`--lr-mult 2`, 300 ep)
ep450 finished later at val 0.6906 < 0.6941, so the choice holds (no "ep450 beat lr2" note needed).
All arms below run W with PREDICT_TEST=1 (on-box run_arm.sh: train, predict valid+test once, push HF, FINISHED in /workspace/finish.log).
Local drivers: scratchpad y26/drive.sh (waits for prep_box SETUP_DONE, re-rents up to 3x, then start_remote.sh); logs y26/drive_<run>.log, y26/start_<run>.log.

| label (ffm-yolo26m-r2-*) | instance | arm | flags | state |
|---|---|---|---|---|
| e1_s1 | 61112042 | yolo26m_e1_s1 | --seed 1 --cache disk | training (started 19:08Z) |
| e1_s2 | 61107910 | yolo26m_e1_s2 | --seed 2 --cache disk | training (started 19:17Z) |
| 1280_s0 | 61115094 | yolo26m_1280_s0 | IMGSZ=1280 --seed 0 --cache disk, batch 8 | training (started 19:20Z) |
| 1280_s1 | 61106117 | yolo26m_1280_s1 | IMGSZ=1280 --seed 1, batch 8 (fits on 24 GB) | training |
| 1280_s2 | 61106820 | yolo26m_1280_s2 | IMGSZ=1280 --seed 2, batch 8 | training |
| frac50_d1 | (re-renting; see vast/instances/ffm-yolo26m-r2-frac50_d1.env) | yolo26m_frac50_d1 | --data .../frac50_draw1/yolo/data.yaml --epochs 327 | 4 dead boots so far; driver restarted 19:25Z |
Destroyed: 61104159 (ep450), 61106250 (frac50_d0), 61107975 (frac25_d1), 61109859 (frac25_d0), plus ~12 dead boots
(offers 61050583/61050586 on host 115.75.223.236 often never become reachable).
Check all: `bash models/yolo26m/poll.sh`. If frac50_d1 driver logs GAVE UP again, run `models/yolo26m/prep_box.sh ffm-yolo26m-r2-frac50_d1`
then `ENVS="PREDICT_TEST=1" models/yolo26m/start_remote.sh ffm-yolo26m-r2-frac50_d1 yolo26m_frac50_d1 --lr-mult 2 --data /workspace/data/subsets/frac50_draw1/yolo/data.yaml --cache disk --epochs 327`
(start_remote's ssh can stay open after launching; kill the local process once the arm log shows epochs).

## What is left
1. Per running arm, when finish.log says FINISHED: `models/yolo26m/fetch_arm.sh <label> <arm>` (scores valid+test);
   `python3 models/yolo26m/make_meta.py results/yolo26m/<arm> <dph> "RTX 4090" --box-hours H [--subset frac50_draw1]`
   (dph/hours from `vastai show instances --raw`); `vastai destroy instance <id> -y`; append to the ledger.
2. E2 latency: export the best 1280 seed (by val) to ONNX at 1280 (opset 17, simplify); rent a T4;
   `python common/trt_time.py model.onnx --shape images:1x3x1280x1280 --out results/yolo26m/latency_t4_1280.json` (fp16;
   pip tensorrt-cu12==10.3.0 torch); compare to published 5.85 ms @640. Destroy the T4.
3. Write docs/plans/yolo26m.md "Round 2": E1 sweep table (lr05 0.6866 / lr1 0.6880 / lr2 0.6941 / ep450 0.6906 val), winner lr2
   chosen by the lead before ep450 finished; E1 s0-s2 val/test mean±sd vs default_s0-2; E2 1280 seeds + T4 latency; E3 frac curves;
   flag that lr1 on the new stack (ultralytics 8.4.21 + torch 2.15/cu13) scores ~1.5 pt under the old-stack seeds on val.
Budget: ~$5.2 spent on finished arms + sweep, ~$1.2 dead boots; running boxes ~$2.6/h. Projected total ~$11-12 of $20.

## Finisher r2 (2026-11-17 ~19:40Z)
- yolo26m_1280_s1 DONE: val 0.7572 / test 0.7681 mAP@50:95 (best ep271/300). Fetched+scored, meta written ($0.83, 1.70h x 0.490), box 61106117 DESTROYED.
  (env file vast/instances/ffm-yolo26m-r2-1280_s1.env switched to direct IP 211.110.104.37:50114.)
- Still training (finish.log only "start"): 1280_s2 61106820 (98.142.241.142:21866), e1_s2 61107910 (1.193.138.121:35187),
  e1_s1 61112042 (1.193.138.121:36489), 1280_s0 61115094 (47.224.206.51:33725), frac50_d1 61115808 (1.193.138.121:35923, started 19:30Z).
- Finisher r2 round 2 (~20:00Z): yolo26m_1280_s2 DONE val 0.7603 / test 0.7722 (best ep266; $0.84, 1.95h x 0.431), box 61106820 DESTROYED.
  yolo26m_e1_s1 DONE val 0.6989 / test 0.7218 (best ep263; $0.46, 1.18h x 0.390), box 61112042 DESTROYED.
  Both HF repos pushed from box, verified private. Env files switched to direct IPs.
- Still running: e1_s2 61107910, 1280_s0 61115094, frac50_d1 61115808.
- Finisher r2 round 3 (~20:20Z): yolo26m_e1_s2 DONE val 0.7045 / test 0.7232 (best ep290; $0.82, 2.10h x 0.39), box 61107910 DESTROYED.
  yolo26m_frac50_d1 DONE val 0.6419 / test 0.6842 (best ep226/326; $0.37, 0.96h x 0.39), box 61115808 DESTROYED. HF repos verified private.
- Still running: 1280_s0 61115094 (47.224.206.51:33725).
