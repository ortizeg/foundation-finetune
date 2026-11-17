# SAM 3 round 2 handoff (E4 `mid`)

Written 2026-11-17 ~17:00 UTC by the launch thread. One run, on its own box, with an on-box
auto-finisher. Budget for sam3+owlv2 round 2: $10 total.

## Box

| Instance | Label | GPU | $/h | Arm | ssh |
|---|---|---|---|---|---|
| 61098062 | `ffm-sam3-r2-mid` | A100 SXM4 80 GB | 1.21 | `mid` | `ssh -n -i ~/.ssh/id_rsa -o StrictHostKeyChecking=no -p 10364 root@ssh8.vast.ai` (direct: 80.188.223.202, port from `vastai show instance 61098062`) |

Rented 16:44 UTC. Train started 16:49 UTC.

## Arm

`mid` = `peft` freeze + the last 8 of the 32 PE ViT trunk blocks (`blocks.24`-`blocks.31`) trainable,
at upstream's vision-backbone lr 2.5e-5 with upstream's layer-wise decay 0.9 (unchanged
`layer_decay_param_modifier` in `sam3_ffm.yaml`). Text encoder frozen. Everything else as round-1
`peft`/`full` (same config, 20 epochs max, patience 5, batch 2, seed 0).
Trainable / total: **149,771,573 / 838,210,869 (17.87%)** (from the trainer log).
Code: `models/sam3/ffm_sam3/build.py` (`mid` in `FROZEN_PREFIXES` + `_mid_trainable`), driver
`models/sam3/run_mid.sh`. Speed alone on the A100: ~0.65 s/step, 232 steps/epoch, ~9 GB, ~4 min/epoch incl. val, so at
most ~1.4 h of training (20 epochs) and ~$1.8-2 for the box. Val (upstream evaluator): epoch 1 0.6304, epoch 2 0.6505.

## Logs on the box

- `/workspace/finish.log` - milestones; ends with `FINISHED` (or `FAILED ...`).
- `/workspace/run_mid.log` (driver), `/workspace/mid.log` (training), `/workspace/predict_mid.log`, `/workspace/push_mid.log`
- `/workspace/runs/mid/logs/ffm_selection.json` (best epoch, val history), `/workspace/runs/mid/checkpoints/best.pt`
- Dumps: `/workspace/out/mid/{valid,test}.json` (test predicted once, by the finisher).
- HF: private `ortizeg/ffm-sam3-mid` (push_hf.py asserts private).

## Local steps left (after `FINISHED` in finish.log)

```
cd foundation-finetune
scp -i ~/.ssh/id_rsa -P 10364 root@ssh8.vast.ai:/workspace/out/mid/valid.json results/sam3/mid/valid.json
scp -i ~/.ssh/id_rsa -P 10364 root@ssh8.vast.ai:/workspace/out/mid/test.json results/sam3/mid/test.json
scp -i ~/.ssh/id_rsa -P 10364 root@ssh8.vast.ai:/workspace/mid.log results/sam3/mid/train.log
scp -i ~/.ssh/id_rsa -P 10364 root@ssh8.vast.ai:/workspace/runs/mid/logs/ffm_selection.json results/sam3/mid/
scp -i ~/.ssh/id_rsa -P 10364 root@ssh8.vast.ai:/workspace/runs/mid/logs/val_stats.json results/sam3/mid/
common/score.sh results/sam3/mid/valid.json valid results/sam3/mid/valid_metrics.json
common/score.sh results/sam3/mid/test.json  test  results/sam3/mid/test_metrics.json
vastai destroy instance 61098062 -y
```
Then `results/sam3/mid/meta.json` in the shape of `results/sam3/peft/meta.json` (arm `mid`,
arm_definition above, trainable 149,771,573 / total 838,210,869, epochs_run = len(history),
selected_epoch = best_epoch (1-based), optimizer steps = 232 x epochs_run, GPU
"NVIDIA A100-SXM4-80GB (vast.ai)", dph 1.21, hours = rent 16:44 UTC -> destroy, hf_repo
`ortizeg/ffm-sam3-mid`, subset id: full train (464 images, fraction 1.0)), and append a
"Round 2" section to `docs/plans/sam3.md` (light / mid / full ladder: peft 0.7020, full 0.7367 test).
