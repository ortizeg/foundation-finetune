# MM-GDINO E6 (640, matched augmentation) handoff — COMPLETE (2026-11-19)

Experiment: docs/plans/round2.md "E6". Train scales = round-1 scales x 0.45 (short 302..403, long cap 720),
in-loop val + predict exactly as E5 (short 800, long cap 640 -> 640x360). Auto-finisher: models/mmgdino/run_e6.sh
(train -> predict valid+test once -> push private HF ortizeg/ffm-mmgdino-peft_640aug_s<seed> -> FINISHED in
/workspace/finish.log). Budget $4.

| run | instance | env file | logs on box |
|---|---|---|---|
| peft_640aug_s0 | 61387339 | vast/instances/ffm-mmgdino-e6-peft_640aug_s0.env | /workspace/run_e6.log, /workspace/peft_640aug_s0.log, /workspace/runs/peft_640aug_s0/train_log.jsonl, /workspace/finish.log |
| peft_640aug_s1 | 61387395 | vast/instances/ffm-mmgdino-e6-peft_640aug_s1.env | same pattern |
| peft_640aug_s2 | 61387459 | vast/instances/ffm-mmgdino-e6-peft_640aug_s2.env | same pattern |

Started ~05:48 UTC 2026-11-19 (A6000 $0.444/$0.444/$0.517 per h); train_shapes logged and healthy on all three.

Steps left (per run, after FINISHED appears in /workspace/finish.log):
1. `. vast/instances/<label>.env`; scp -i ~/.ssh/id_rsa -P $SSH_PORT root@$SSH_HOST:/workspace/runs/<run>/{valid.json,test.json,train_log.jsonl,best/selection.json} results/mmgdino/<run>/ ; also /workspace/<run>.log.
2. `common/score.sh` into results/mmgdino/<run>/ (same invocation as peft_640_s*).
3. `python models/mmgdino/make_meta.py <run> <hours> <cost> '<extra json>'` with extra: image_size (E6 rule),
   input_shape/train_shapes from the train_log `train_shapes` event, predict_input_shape [1,3,384,640], experiment "E6", notes.
4. Confirm HF repo private; `vastai destroy instance <id>`; `vastai show instances` (leave 61224507 and ffm-llmdet-*/paligemma boxes alone).
Docs: append "E6 (640, matched augmentation)" to docs/plans/mmgdino.md; NIGHT_LOG lines in results/NIGHT_LOG.md.

## Status: COMPLETE (2026-11-19 ~06:40 UTC)
- s0/s1/s2: dumps, logs, metrics and meta.json in results/mmgdino/peft_640aug_s<seed>/; HF private (verified); boxes destroyed (confirmed with vastai show instances).
- docs/plans/mmgdino.md "E6 (640, matched augmentation)" written; NIGHT_LOG updated. Cost ~$1.23.
- Open: clustered CIs (E6 vs E5, E6 vs YOLO26m/DEIM-M at 640) for round2.md §6.
