# mmgdino round 2 handoff (E3 data scaling, E4 mid)

Each box runs `models/mmgdino/run_r2.sh <run> <arm> <epochs> [subset]` detached. It does:
pip pins (transformers 4.57.3, scipy 1.17.1, pycocotools) → train (seed 0, peft recipe, bs 4,
lr 1e-4, val every 2 ep, patience 5) → predict valid + test ONCE from `best/` → push to
private `ortizeg/ffm-mmgdino-<run>` → `FINISHED <run>` in `/workspace/finish.log`.
(`NO best/` or `HF PUSH FAILED` also go to finish.log.)

Code changes vs round 1 (`models/mmgdino/train.py`): `--train-dir` (subset train split; val
stays merged5/valid) and `--arm mid` (peft + Swin-B `encoder.layers[3]` + `hidden_states_norms.stage4`
at lr x 0.1 = 1e-5; BERT frozen; stages 1-3 + BERT in eval mode, stage 4 in train mode).
Defaults unchanged, so round-1 commands reproduce.

First launch crashed at epoch 2 (no pycocotools in the image); all runs were relaunched from
scratch with pycocotools added to run_r2.sh. Two original boxes (61097868, 61098161) never
left "loading" and were destroyed (~$0 billed) and replaced.

## Boxes

ssh: `ssh -i ~/.ssh/id_rsa -p <port> root@<host>` (envs in `vast/instances/ffm-mmgdino-r2-<run>.env`)

| Run | Instance | GPU | $/h | host:port | Epoch cap | Subset | Train log |
|---|---|---|---|---|---|---|---|
| peft_frac25_d0 | 61097838 | RTX A6000 | 0.517 | ssh4.vast.ai:39436 | 70 | frac25_draw0 (163 img, 0.351) | /workspace/peft_frac25_d0.log |
| peft_frac25_d1 | 61099470 | L40S | 0.622 | 95.3.33.46:44240 | 80 | frac25_draw1 (141 img, 0.304) | /workspace/peft_frac25_d1.log |
| peft_frac50_d0 | 61099511 | RTX 6000 Ada | 0.701 | ssh2.vast.ai:25744 | 46 | frac50_draw0 (254 img, 0.547) | /workspace/peft_frac50_d0.log |
| peft_frac50_d1 | 61098218 | RTX 6000 Ada | 0.701 | 89.221.67.144:16671 | 46 | frac50_draw1 (250 img, 0.539) | /workspace/peft_frac50_d1.log |
| mid | 61098103 | RTX 6000 Ada | 0.622 | ssh4.vast.ai:32766 | 40 | full train (464) | /workspace/mid.log |

Runner stdout: `/workspace/run_r2.log`. Run dir: `/workspace/runs/<run>/` (train_log.jsonl,
best/selection.json, valid.json, test.json).

Epoch caps (E3): full peft cap = 116 steps/ep x 40 = 4640 optimizer steps. Subset caps keep
>= 60% of that: frac25_d0 40x70 = 2800 (60.3%); frac25_d1 35x80 = 2800 (60.3%); frac50_d0
63x46 = 2898 (62.5%); frac50_d1 62x46 = 2852 (61.5%). Warmup (200 iters), cosine over the cap,
eval every 2 epochs, patience 5 evals: all unchanged.

## Local steps left (per run, once finish.log says FINISHED)

```bash
cd "/Users/ortizeg/1Projects/⛹️‍♂️ Next Play/code/foundation-finetune"
R=<run>; source vast/instances/ffm-mmgdino-r2-$R.env; D=results/mmgdino/$R; mkdir -p $D
for f in valid.json test.json train_log.jsonl best/selection.json; do
  scp -i ~/.ssh/id_rsa -P $SSH_PORT root@$SSH_HOST:/workspace/runs/$R/$f $D/; done
scp -i ~/.ssh/id_rsa -P $SSH_PORT root@$SSH_HOST:/workspace/$R.log $D/train.log
common/score.sh $D/valid.json valid $D/valid_metrics.json
common/score.sh $D/test.json test $D/test_metrics.json
# hours = last "done" event hours in train_log.jsonl; $ = box $/h x box lifetime
python3 models/mmgdino/make_meta.py $R <train_hours> <cost_usd> '{"experiment":"E3|E4", ...}'
vastai destroy instance $INSTANCE_ID -y
```

make_meta.py maps the arm by `arm.split("_")[0]` (`peft_frac*` -> peft; `mid` entry added,
lr_mult 0.1 on stage 4). Note its `gpu` field is hard-coded "RTX A6000": override it in extra. Add to meta extra: subset id, n_images, image_fraction (from
`/workspace/data/subsets/<id>/subset.json`), steps_per_epoch, max_steps, steps run, % of full,
GPU name. Then append the "Round 2" section to docs/plans/mmgdino.md.

## Health (all relaunched with pycocotools; first val check passed on every box)

Epoch-2 val mAP (pycocotools monitor): frac25_d0 0.487, frac25_d1 0.478, frac50_d0 0.594,
frac50_d1 0.590, mid 0.620. mid params: 62,432,867 trainable / 232,976,283 (26.8%); peak
alloc ~33 GB. Fleet burn ~$3.16/h; expected ~1-1.5 h per run, ~$5 total of the $10 cap.

## Status 2026-11-17 ~17:48 UTC (finisher round 2)

DONE + box DESTROYED (scored, meta.json written with real GPU via extra override; subset.json copied):
- peft_frac50_d1 (61098218): val 0.683 / test 0.694, best ep 16, 0.48 h, ~$0.61
- peft_frac25_d1 (61099470): val 0.681 / test 0.699, best ep 38, 0.60 h, ~$0.45
- peft_frac50_d0 (61099511): val 0.698 / test 0.735, best ep 18, 0.52 h, ~$0.51

STILL RUNNING (not finished at check), use direct IP:
- peft_frac25_d0 (61097838): ssh -p 41276 root@82.79.85.125; ep 38/70, last val 0.709
- mid (61098103): ssh -p 41891 root@95.3.33.46; ep 23/40, no FINISHED yet
Note: the ssh4 proxy ports in the table above are stale; use the direct IP:port.
Docs/plans Round 2 section still to be written once all five are done.
