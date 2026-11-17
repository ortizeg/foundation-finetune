# OWLv2 round 2 handoff (E4 `mid`)

Written 2026-11-17 ~17:15 UTC by the launch thread. One run, on its own box, with an on-box
auto-finisher. Budget for sam3+owlv2 round 2: $10 total.

## Box

| Instance | Label | GPU | $/h | Arm | ssh |
|---|---|---|---|---|---|
| 61098063 | `ffm-owlv2-r2-mid` | RTX A6000 48 GB | 0.526 | `mid` | `ssh -n -i ~/.ssh/id_rsa -o StrictHostKeyChecking=no -p 45176 root@82.76.166.173` (direct IP; proxy: `-p 21886 root@ssh9.vast.ai`) |

Rented 16:43 UTC. Driver started 16:45 UTC (deps, split-forward check, cache, train).

## Arm

`mid` = the selected `peft` config (detector final layer_norm + class/box/objectness heads, head lr
1e-3, wd 1e-4, batch 8, 60 epochs, eval every 2 epochs, AdamW 5% warmup + cosine, clip 1.0) + the
LAST 6 of the 24 ViT-L/14 encoder layers (layers 18-23) and the vision post-layernorm at lr 5e-6,
wd 0.05 (the `full` arm's tower settings). Text tower frozen, 5 prompt embeddings fixed. Seed 0,
full train set (464 images, flip-doubled cache).
- Speed: the frozen prefix (embeddings, pre-LN, layers 0-17) is constant, so its hidden states are
  cached once (`cache.py --prefix-layers 18`, fp32 forward stored fp16, as the peft tokens). The
  trainable suffix runs bf16 autocast with activation checkpointing (as `full`); eval and predict run fp32.
  The split forward was checked equal to `owl.backbone_tokens` (max abs diff 0.0) on the box.
- First attempt OOMed in backward at batch 8 (eager attention's fp32 softmax over 5185 tokens,
  12.8 GB per layer). Fix: the checkpointed suffix runs per 4-image chunk (`--mid-chunk 4`) and
  the heads + loss see the whole 8-image batch, so the optimisation is still exactly batch 8;
  plus `expandable_segments`. Restarted 16:56 UTC (old log `/workspace/mid_oom_bs8.log`; the
  `FAILED train` line at 16:55 in finish.log is that attempt). ~42 GB used, 3.8 min/epoch,
  so 60 epochs + 30 evals ends ~21:00-21:30 UTC; then predict + push ~10 min.
  Expected box cost ~4.7 h x $0.526 = ~$2.5.
- Post-LN (2,048 params) is included: it sits after layer 23 and the full arm trains it.
- Trainable / total: **80,574,215 / 437,610,760 (18.41%)** (first line of `/workspace/mid.log`).
- Code: `models/owlv2/{owl.py (vision_prefix/vision_suffix), cache.py (--prefix-layers), train.py (--arm mid), make_meta.py, run_mid.sh}`.

## Logs on the box

- `/workspace/finish.log` - milestones; ends with `FINISHED` (or `FAILED ...`).
- `/workspace/run_mid.log` (driver), `/workspace/cache.log`, `/workspace/mid.log` (training),
  `/workspace/predict_mid.log` (has the monitor mAP per split), `/workspace/push_mid.log`.
- `/workspace/runs/mid/{best.pt,history.json,summary.json,hf/}`; dumps `/workspace/out/mid/{valid,test}.json`
  (test predicted once, by the finisher). HF: private `ortizeg/ffm-owlv2-mid`.

## Local steps left (after `FINISHED` in finish.log)

```
cd foundation-finetune
scp -i ~/.ssh/id_rsa -P 45176 root@82.76.166.173:/workspace/out/mid/valid.json results/owlv2/mid/valid.json
scp -i ~/.ssh/id_rsa -P 45176 root@82.76.166.173:/workspace/out/mid/test.json results/owlv2/mid/test.json
scp -i ~/.ssh/id_rsa -P 45176 root@82.76.166.173:/workspace/mid.log results/owlv2/mid/train.log
scp -i ~/.ssh/id_rsa -P 45176 root@82.76.166.173:/workspace/runs/mid/history.json results/owlv2/mid/
scp -i ~/.ssh/id_rsa -P 45176 root@82.76.166.173:/workspace/runs/mid/summary.json results/owlv2/mid/
common/score.sh results/owlv2/mid/valid.json valid results/owlv2/mid/valid_metrics.json
common/score.sh results/owlv2/mid/test.json  test  results/owlv2/mid/test_metrics.json
vastai destroy instance 61098063 -y
python3 models/owlv2/make_meta.py mid results/owlv2/mid/summary.json "RTX A6000 48GB (vast.ai, \$0.526/h)" <hours> <cost> "round 2 E4; frozen prefix cached at layer 18"
```
make_meta.py writes val metrics only: add `test_metrics`, steps (summary `steps`), subset
(full train, fraction 1.0) by hand, and append a "Round 2" section to `docs/plans/owlv2.md`
(ladder: peft 0.5408, full 0.6121 test, seed 0).
