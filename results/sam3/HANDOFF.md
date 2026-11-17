# SAM 3 handoff (training in flight)

Written 2026-11-17 ~03:35 EST by the launch thread. Both arms are training concurrently on
one A100. Everything below is what remains.

## Box

- vast instance **61041501**, label `ffm-sam3`, A100 SXM4 80 GB, **$1.26/h**, rented 03:12 EST.
- `cd foundation-finetune && source vast/instances/ffm-sam3.env`
- ssh: `ssh -i ~/.ssh/id_rsa -o StrictHostKeyChecking=no -p 34522 root@ssh5.vast.ai`
  (use `ssh -n ...` for one-shot commands; without `-n` the harness backgrounds them).
- zsh does not word-split `$S`: write the ssh command out, don't store it in a variable.
- Setup is done (`setup_box.sh`: upstream at `/workspace/sam3`, `sam3.pt` in the HF cache).

## Budget

$8 for this thread (brief: $12 total incl. T4). At $1.26/h the A100 costs ~$0.30 per
14 min. Concurrent training is ~8 min/epoch for `full` (1.8-2.3 s/step, 232 steps) and a
bit less for `peft`; 20 epochs max = ~2.7 h = ~$3.4. Spent at handoff: ~$0.5.
If the clock gets tight, kill `full` early: `best.pt` is always the best val epoch so far.

## Runs (started 08:16 / 08:19 UTC)

| Arm | Log | Run dir | Trainable |
|---|---|---|---|
| full | `/workspace/full.log` | `/workspace/runs/full` | 838,210,869 / 838,210,869 |
| peft | `/workspace/peft.log` | `/workspace/runs/peft` | 38,510,901 / 838,210,869 (4.59%) |

Command used: `nohup bash models/sam3/train.sh <arm> 20 5 2 8` (20 epochs max, patience 5,
batch 2, 8 workers). Memory: full 21.6 GB alone, both together ~31 GB.

Watch: `grep -h "\[ffm\]" /workspace/{full,peft}.log | grep -E "val mAP|early stop"` and
`pgrep -af train.py`. Training is done when the process is gone; check the tail for a
Traceback.

## Selection rule (already implemented, do not redo)

`FFMTrainer` (models/sam3/ffm_sam3/trainer.py) validates on merged5 `valid` every epoch,
reads upstream's COCO mAP@50:95, saves `/workspace/runs/<arm>/checkpoints/best.pt`
(trainable tensors + buffers) on improvement, and early-stops after 5 val passes
without improvement. Record: `/workspace/runs/<arm>/logs/ffm_selection.json`
(`best_val_AP`, `best_epoch`). Upstream's own `checkpoint.pt` in the same dir is not used.

## Remaining steps

1. Wait until both `train.py` processes exit. Read `ffm_selection.json` for each arm.
2. Predict valid, then test **exactly once** per arm (do not re-run test):
   ```
   ssh -n ... 'cd /workspace/ffm && for a in peft full; do for s in valid test; do python models/sam3/predict.py --ckpt /workspace/runs/$a/checkpoints/best.pt --split $s --out /workspace/out/$a/$s.json; done; done'
   ```
   (~30 s per split.) Sanity: our valid score should match `best_val_AP` within ~0.01
   (upstream's evaluator and the harness scorer differ slightly).
3. Copy back to `results/sam3/<arm>/` : `valid.json`, `test.json`, and the train log
   (`scp ... root@ssh5.vast.ai:/workspace/<arm>.log results/sam3/<arm>/train.log`; also
   grab `/workspace/runs/<arm>/logs/ffm_selection.json` and `val_stats.json`).
4. Score locally (the only numbers to report):
   ```
   common/score.sh results/sam3/<arm>/valid.json valid results/sam3/<arm>/valid_metrics.json
   common/score.sh results/sam3/<arm>/test.json  test  results/sam3/<arm>/test_metrics.json
   ```
5. Private HF push from the box, each arm:
   ```
   ssh -n ... 'cd /workspace/ffm && python models/sam3/push_hf.py --arm <arm> --ckpt /workspace/runs/<arm>/checkpoints/best.pt --extra /workspace/runs/<arm>/logs/ffm_selection.json /workspace/sam3/sam3/train/configs/ffm/sam3_ffm_<arm>.yaml'
   ```
   It creates `ortizeg/ffm-sam3-<arm>` with `private=True` and asserts privacy (derived
   from gated Meta weights: must stay private). Note the full-arm best.pt is ~1.7 GB (bf16?
   check size) and the peft one much smaller.
6. **Destroy the A100**: `vastai destroy instance 61041501 -y`; confirm with
   `vastai show instances --raw` that no `ffm-sam3` remains.
7. T4 latency (better arm by val; both if cheap):
   ```
   vast/launch.sh ffm-sam3-t4 'gpu_name=Tesla_T4 num_gpus=1' pytorch/pytorch:2.7.1-cuda12.8-cudnn9-devel 60
   source vast/instances/ffm-sam3-t4.env
   ssh -n ... 'bash /workspace/ffm/models/sam3/setup_box.sh'
   ssh -n ... 'cd /workspace/ffm && python -c "from huggingface_hub import hf_hub_download as d; print(d(\"ortizeg/ffm-sam3-<arm>\", \"best.pt\", token=open(\"/root/.hf_token\").read().strip()))"'
   ssh -n ... 'cd /workspace/ffm && python models/sam3/latency.py --ckpt <path> --arm <arm> --out /workspace/latency_t4.json'
   ```
   fp16 autocast: the T4 has no bf16; `patch_vit_mlp` picks fp16 for the fused kernel
   when bf16 is unsupported (check the `[ffm] patched vitdet.addmm_act ... fused dtype
   torch.float16` log line). Model is ~838M params (~1.7 GB fp16): fits a 16 GB T4, no
   quantization needed. push_hf.py uploads the checkpoint as `best.pt` (trainable tensors
   only; `load_finetuned` overlays it on the base `sam3.pt`, which setup_box.sh fetches).
   scp to `results/sam3/latency_t4.json`, then `vastai destroy instance <t4 id> -y`.
8. `results/sam3/<arm>/meta.json` per arm, in the same shape as
   `results/llmdet/peft/meta.json`: model `facebook/sam3` (sam3.pt), upstream
   `facebookresearch/sam3@eef6839`, prompts `player, ball, referee, rim, number`, arm
   definition (table in the plan doc), trainable/total params, 1008 px, recipe (plan
   doc "Recipe"), epochs_max 20, epochs_run, selected epoch, seed 0, GPU
   "NVIDIA A100-SXM4-80GB (vast.ai)", train hours, dph 1.26, cost, decode
   (score = sigmoid(logit) x sigmoid(presence), >= 0.01, top 300, no NMS), val and test
   metrics from the local score files, HF repo.
9. Update `docs/plans/sam3.md`: status -> done, delete "blocked" wording, fill Results
   (zero-shot val, peft/full val + test, latency), cost, and the deviations/problems below.

## Results so far

- Zero-shot val (scored with common/score.sh): **mAP@50:95 0.4791, mAP@50 0.7309**,
  `results/sam3/zeroshot/{valid.json,valid_metrics.json}`. 96 images, 300 boxes each.
  No zero-shot test was run (val only, per plan).
- Val mAP@50:95 per epoch (upstream evaluator, monitoring only), at 03:29 EST:

  | Epoch | full | peft |
  |---|---|---|
  | 1 | 0.6296 (08:21 UTC) | 0.6221 (08:24 UTC) |
  | 2 | 0.6628 (08:28 UTC) | 0.6304 (08:29 UTC) |

  Pace when concurrent: full ~7.2 min/epoch, peft ~5 min/epoch. Worst case (no early
  stop, 20 epochs) peft ends ~10:00 UTC (05:00 EST), full ~10:45 UTC (05:45 EST).
  A100 total then ~2.9 h incl. setup + ~15 min post-processing = **~$3.9**, plus T4
  ~$0.2. Inside the $8 thread budget.

## Notes / deviations to record in the plan doc

- Both arms trained concurrently on one A100 (slows each ~2x per step, same total).
- No separate smoke train run: the real `full` run served as the smoke test (first steps,
  memory and the epoch-1 val pass were checked before launching `peft`).
- The `[ffm] epoch N` counter in the log: check whether it is 0- or 1-based before
  writing `selected_epoch` (first val line reads "epoch 1" after the first train epoch).
