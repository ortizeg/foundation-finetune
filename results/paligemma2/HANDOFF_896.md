# Handoff: paligemma2 `peft_896` (896 px recipe check) and the train-fit audit

Approved by the user: (1) train-fit audit on a 4090, (2) one `peft` retrain at 896 px,
VALID only. **Do not predict test** (needs a further approval). Budget: $6 total.

## Boxes

| label | instance | GPU | ssh | what runs |
|---|---|---|---|---|
| ffm-paligemma2-896 | 61107948 | A100 SXM4 80GB, ~$1.06/h | `ssh -i ~/.ssh/id_rsa -p 36856 root@ssh3.vast.ai` (direct `77.244.249.98:17160` was flaky) | `models/paligemma2/run_896.sh` (on-box finisher) |
| ffm-paligemma2-audit | 61107949 | RTX 4090, ~$0.37/h | `ssh -i ~/.ssh/id_rsa -p 18378 root@ssh5.vast.ai` | `/workspace/audit_box.py peft full` |

## 896 box: what the finisher does

`run_896.sh`: setup → smoke (4 steps, 8 val images, bs 2 × accum 4; falls back to bs 1 × 8 on
OOM) → `train.py --arm peft --model-id google/paligemma2-3b-pt-896 --bs 2 --accum 4`
(effective batch 8, 15 ep, eval from ep 3, patience 4, same as `peft`), wrapped in a
4.5 h `timeout` budget cap → `predict.py` on **valid** from `best/` → `push_hf.py` to
private `ortizeg/ffm-paligemma2-peft_896` → `FINISHED` in `/workspace/finish.log`.

Logs: `/workspace/finish.log` (milestones), `/workspace/train.log`, `/workspace/smoke.log`,
`/workspace/predict_valid.log`, `/workspace/gpumem.log`. Outputs: `/workspace/valid.json`,
`/workspace/runs/peft_896/{best,history.json,best_epoch.txt}`.

## Local steps left once `FINISHED` appears

```
B=(-i ~/.ssh/id_rsa -P 36856); H=root@ssh3.vast.ai
mkdir -p results/paligemma2/peft_896
scp "${B[@]}" $H:/workspace/valid.json $H:/workspace/train.log $H:/workspace/runs/peft_896/history.json results/paligemma2/peft_896/
common/score.sh results/paligemma2/peft_896/valid.json valid results/paligemma2/peft_896/valid_metrics.json
# meta.json: copy peft/meta.json fields, set model_id pt-896, image_size 896x896 (4096 image
# tokens), batch 2 x accum 4, epochs_run/selected_epoch from history.json, hours/$ from
# finish.log, hf_repo ortizeg/ffm-paligemma2-peft_896, no test_metrics.
vastai destroy instance 61107948
```

Audit box: `scp` `/workspace/audit/*.json` and `/workspace/audit.log` into
`results/paligemma2/audit/trainfit/`, score `peft_train60.json`/`full_train60.json` with
`score_vlm_metrics` against train GT filtered to `train_subset.json`, then
`vastai destroy instance 61107949`.

## Checks at 896

- Loc format is resolution independent (1024 bins on the squashed image), so the longest
  target is still 160 tokens + EOS and `MAX_NEW=320` still has 2x slack.
- Sequence length is about 4096 image + 12 prefix + up to 160 suffix tokens, slightly over
  Gemma-2's 4096 sliding window on the local layers. This is the released 896 config
  (`sliding_window: 4096`) and is used as-is.
- Trainable params at 896: 9,046,272, same as 448 (smoke test).
