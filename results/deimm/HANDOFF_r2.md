# DEIM-M round 2 (E1 equal-effort + E2 1280): handoff

Code: `models/deimm/` (configs/, setup_box.sh, run_arm.sh = on-box auto-finisher, predict.py,
select_ckpt.py, push_hf.py, finish_local.sh, make_meta.py, t4_run.sh, UPSTREAM.txt).
Upstream DEIM @ 09d35d5, COCO DEIM-D-FINE-M checkpoint (gdrive 18Lj2a6U..., sha256 2b6cd058...)
copied to each box at /workspace/ckpts/. Local copy of the checkpoint:
/private/tmp/claude-501/-Users-ortizeg-1Projects-------Next-Play-code-object-detection-eval/acd6c292-13b0-415a-aa20-8ba88f3e3924/scratchpad/deimm_ckpt/deim_dfine_m_coco.pth

## E1 sweep (done, all 4 boxes destroyed, scored, meta written)

| Arm | Config | Val | Test | Box $ |
|---|---|---|---|---|
| e1_lr05 | lr x0.5 | 0.6987 | 0.6793 | 0.58 |
| e1_lr1 | published recipe (merged5) | 0.7069 | 0.6932 | 0.38 |
| **e1_lr2 = e1_s0** | lr x2 (8e-4 / backbone 8e-5) | **0.7108** | 0.6942 | 0.41 |
| e1_long | lr x1, 160 ep, milestones x4/3 | 0.7039 | 0.6962 | 0.78 |

Selected on val: **lr2**. Other spend: 1280 memory smoke on an A100 (~$0.45; max mem 56 GB at
bs16, so 1280 needs an 80 GB card), a 4090 with dead networking (~$0.14), a failed copy (~$0.04),
a 4090 with broken CUDA (e1_s2 first try, $0.20).

## Phase 2 boxes (e1_s1/e1_s2 finished and destroyed; 1280 arms running; each runs `run_arm.sh` -> FINISHED <arm> in /workspace/finish.log)

Box details are in `vast/instances/ffm-deimm-r2-<arm>.env` (INSTANCE_ID, SSH_HOST, SSH_PORT).

| Arm | Config, seed | Instance | GPU, $/h | Logs on box |
|---|---|---|---|---|
| e1_s1 | deimm_bball_lr2, 1 | 61108609 | 4090, 0.382 | DONE: val 0.7065 / test 0.7017, meta written, HF pushed locally (box had no net), DESTROYED |
| e1_s2 | deimm_bball_lr2, 2 | 61110754 | 4090, 0.369 | DONE: val 0.7047 / test 0.7044, meta written, HF pushed, DESTROYED |
| 1280_s0 | deimm_bball_1280_lr2, 0 | 61109964 | A100 80GB, 1.009 | /workspace/run_1280_s0.log, /workspace/train_1280_s0.log |
| 1280_s1 | deimm_bball_1280_lr2, 1 | 61110052 | A100 80GB, 1.09 | /workspace/run_1280_s1.log, /workspace/train_1280_s1.log |
| 1280_s2 | deimm_bball_1280_lr2, 2 | 61107323 | A100 80GB, 1.09 | /workspace/run_1280_s2.log, /workspace/train_1280_s2.log |

## Local steps left, per finished arm

```bash
cd foundation-finetune
bash models/deimm/finish_local.sh <arm>     # refuses unless FINISHED; pulls dumps, scores into results/deimm/<arm>/
# box hours: vastai show instance <id>  ((now - start_date)/3600) ; then
python3 models/deimm/make_meta.py <arm> --cfg <cfg> --seed <s> --imgsz <640|1280> --dph <dph> --box-hours <h> --note "..."
vastai destroy instance <id>                # only after HF push is confirmed: grep '^pushed' /workspace/run_<arm>.log
```

T4:
- 640: DONE, box destroyed. `results/deimm/latency_t4/`: e1_lr2 6.78 ms median (p99 6.93),
  published deim_m_640.onnx anchor on the same box 6.72 ms (p99 6.88), published 6.61.
- 1280: after a 1280 arm finishes, `models/deimm/onnx/deimm_1280_s0_1280.onnx` is pulled by
  finish_local.sh. Rent a T4 and time it with `bash models/deimm/t4_launch.sh ffm-deimm-r2-t4_1280 models/deimm/onnx/deimm_1280_s0_1280.onnx`
  (then poll /workspace/t4/t4.log for T4DONE and scp /workspace/t4/trt_*.json to results/deimm/latency_t4/),
  or by hand: copy the ONNX to /workspace/t4/ and run `bash /workspace/ffm/models/deimm/t4_run.sh`
  (static 1x3x1280x1280). Then destroy the T4 box.

Then fill the "Round 2" section of `docs/plans/deimm.md` (E1 seeds mean ± sd, 1280 seeds, latency, cost).
Per-box costs are in `results/deimm/costs_r2.tsv`. Spend so far is about $3.7: E1, the T4 at 640 and the failed boxes.
The 1280 epochs run at about 80 s on these A100s, CPU-bound on data loading, so each 1280 run takes about 3 h.
Projected total is about $14 against the $20 budget. Note: `models/deimm/onnx/*.onnx` (77 MB each) are local copies.
They are also in the HF repos, so don't commit them.

Note: 1280 boxes may lack outbound net too (e1_s1 did). If `grep ^pushed` is empty, scp /workspace/hf/<arm>/ locally and push with HF_KEY (private, assert).

## Finisher r2 (~20:20Z)
- 1280_s0 DONE: val 0.7756 / test 0.7887 mAP@50:95. Pulled+scored (finish_local.sh), meta written ($1.84, 1.82h x 1.009),
  HF ortizeg/ffm-deimm-1280_s0 pushed from box, verified private. Box 61109964 DESTROYED. ONNX for T4 1280 timing now local.
- Still running: 1280_s1 61110052, 1280_s2 61107323 (both 77.244.249.98).
