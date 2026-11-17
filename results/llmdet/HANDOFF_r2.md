# llmdet round-2 handoff (E3 data scaling of `peft`, E4 `mid`)

Rented 2026-11-17 ~15:00 UTC, one box per run, all with image pytorch/pytorch:2.5.1-cuda12.4-cudnn9-devel,
set up by `models/llmdet/setup_box.sh` (torch 2.5.1+cu124, torchvision 0.20.1, transformers 4.57.1,
kernels 0.10.5, no accelerate). Each run was launched by `models/llmdet/run_r2.sh <run> <arm> [subset]`,
which starts `train.py` and the on-box finisher `auto_finish.sh` (train -> predict valid+test ONCE
from best/ -> push best/ to private `ortizeg/ffm-llmdet-<run>` -> `FINISHED <run>` in /workspace/finish.log).

| Run | Box id | Label | GPU | $/h | ssh (use `-p` for ssh, `-P` for scp) |
|---|---|---|---|---|---|
| peft_frac25_d0 | 61097984 | ffm-llmdet-r2-peft_frac25_d0 | A40 48GB | 0.502 | `-p 11648 root@ssh4.vast.ai` |
| peft_frac25_d1 | 61097985 | ffm-llmdet-r2-peft_frac25_d1 | RTX 5880 Ada 48GB | 0.556 | `-p 23170 root@ssh2.vast.ai` |
| peft_frac50_d0 | 61097982 | ffm-llmdet-r2-peft_frac50_d0 | RTX 6000 Ada 48GB | 0.622 | `-p 18604 root@ssh6.vast.ai` |
| peft_frac50_d1 | 61098082 | ffm-llmdet-r2-peft_frac50_d1 | RTX 6000 Ada 48GB | 0.622 | `-p 30804 root@ssh4.vast.ai` |
| mid | 61097983 | ffm-llmdet-r2-mid | A100 SXM4 80GB | 1.100 | `-p 17307 root@77.244.249.98` (direct IP; the proxy ssh5:30126 timed out) |

Per-box files: plan `/workspace/<run>.plan`, train log `/workspace/<run>.log`, finisher log
`/workspace/finish.log`, outputs `/workspace/runs/<run>/{history.json,valid.json,test.json,best/}`,
subset definition `/workspace/data/subsets/<subset>/subset.json`.

Epoch caps (E3): cap = ceil(2320 / steps_per_epoch) so the cap's optimizer steps equal the full
run's 20-epoch cap (20 x 116); patience 5 may not stop before min_epochs = ceil(0.6 x 2088 /
steps_per_epoch), i.e. >= 60% of the full seed-0 peft run's 2088 steps (18 epochs).

| Run | Subset | Images (fraction) | steps/epoch | cap | min epochs |
|---|---|---|---|---|---|
| peft_frac25_d0 | frac25_draw0 | 163 (0.351) | 40 | 58 | 32 |
| peft_frac25_d1 | frac25_draw1 | 141 (0.304) | 35 | 67 | 36 |
| peft_frac50_d0 | frac50_draw0 | 254 (0.547) | 63 | 37 | 20 |
| peft_frac50_d1 | frac50_draw1 | 250 (0.539) | 62 | 38 | 21 |
| mid | full | 464 (1.0) | 116 | 20 | 0 |

## Remaining local steps (per run, from the foundation-finetune repo root on the Mac)

Wait for `FINISHED <run>` and `pushed ortizeg/ffm-llmdet-<run> True` in the box's /workspace/finish.log.
Do NOT re-run predict on test.

```bash
bash   # the steps below are bash, not zsh
R=peft_frac25_d0; SUB=frac25_draw0; ARM=peft    # mid: R=mid; SUB=; ARM=mid
. vast/instances/ffm-llmdet-r2-$R.env; D=results/llmdet/$R; mkdir -p $D
scp -i ~/.ssh/id_rsa -P $SSH_PORT root@$SSH_HOST:/workspace/runs/$R/{valid.json,test.json,history.json} $D/
scp -i ~/.ssh/id_rsa -P $SSH_PORT root@$SSH_HOST:/workspace/$R.log $D/train.log
scp -i ~/.ssh/id_rsa -P $SSH_PORT root@$SSH_HOST:/workspace/finish.log $D/finish.log
[ -n "$SUB" ] && scp -i ~/.ssh/id_rsa -P $SSH_PORT root@$SSH_HOST:/workspace/data/subsets/$SUB/subset.json $D/subset.json
common/score.sh $D/valid.json valid $D/valid_metrics.json
common/score.sh $D/test.json test $D/test_metrics.json
vastai destroy instance $INSTANCE_ID -y      # then confirm absent in `vastai show instances --raw`
python models/llmdet/make_meta.py $R --arm $ARM --round 2 --gpu "<GPU> (vast.ai)" --dph <$/h> \
  --hf-repo ortizeg/ffm-llmdet-$R ${SUB:+--subset $SUB --subset-json $D/subset.json} \
  --notes "Round 2 (E3 data scaling | E4 mid), seed 0, own box <id>. Test predicted once."
```

meta.json `train_hours`/`cost_usd_train_compute` cover training only; box $ = box lifetime x $/h
(take `duration` from `vastai show instances --raw` just before destroying).

Then append a "Round 2" section to docs/plans/llmdet.md: E3 table (subset, images/fraction, cap,
epochs run, selected epoch, optimizer steps, val/test mAP@50:95, test mAP@50) with the 100% row =
peft seeds 0/1/2 (0.7756 / 0.7695 / 0.7856 test); E4 ladder peft / mid / full (trainable params
38.96M / 100.40M / 343.05M); cost table per box; HF repos; code changes (train.py `--train-root`,
`--min-epochs`, `mid` arm; auto_finish.sh cap/min args; run_r2.sh; setup_box.sh; make_meta.py).
Delete this file when done.

## Status 2026-11-17 ~17:40 UTC (finisher round 2)

DONE (scp'd, scored, meta.json written, box destroyed and confirmed absent):
peft_frac50_d0 (61097982), peft_frac25_d1 (61097985), peft_frac50_d1 (61098082).

LEFT (still running, use direct IP for ssh/scp; the env-file proxy hosts may fail):
- peft_frac25_d0, box 61097984, direct `50.217.254.167` port 40269. At epoch 28 of cap 58 (min 32), ~97 s/epoch.
- mid, box 61097983, direct `77.244.249.98` port 17307. Training at step 2320/2320 (epoch 20 = cap); predict + HF push pending.
For each: wait for FINISHED in /workspace/finish.log, then run the per-run steps above (scp, score, destroy, make_meta), then the docs/plans/llmdet.md Round 2 section, then delete this file.
