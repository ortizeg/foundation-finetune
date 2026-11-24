# MM-GDINO E5 (640) handoff — COMPLETE (2026-11-19)

Experiment: docs/plans/round2.md "E5". Resize change only: `--max-size 640` for train, in-loop val and
predict (1920x1080 -> 640x360; batch tensor padded to 384x640). Auto-finisher: models/mmgdino/run_e5.sh
(train -> predict valid+test once -> push private HF ortizeg/ffm-mmgdino-peft_640_s<seed> -> FINISHED in
/workspace/finish.log). Budget $6.

| run | instance | ssh | logs |
|---|---|---|---|
| peft_640_s0 | 61365920 | vast/instances/ffm-mmgdino-e5-peft_640_s0.env | /workspace/peft_640_s0.log, /workspace/runs/peft_640_s0/train_log.jsonl, /workspace/finish.log |
| peft_640_s1 | 61365983 | vast/instances/ffm-mmgdino-e5-peft_640_s1.env | same pattern |
| peft_640_s2 | 61366024 | vast/instances/ffm-mmgdino-e5-peft_640_s2.env | same pattern |
| trt (T4) | not yet rented | label ffm-mmgdino-e5-trt | /workspace/trt/run_e5.log |

Steps left (per run, after FINISHED):
1. scp /workspace/runs/<run>/{valid.json,test.json,train_log.jsonl,best/selection.json} -> results/mmgdino/<run>/
2. common/score.sh into results/mmgdino/<run>/ ; write meta.json (copy peft_s1/meta.json shape; image_size =
   long side 640, input_shape from the train_log `input_shape` event and predict.py's first stdout line).
3. Check HF repo private; destroy the box; `vastai show instances`.
T4: vast/launch.sh ffm-mmgdino-e5-trt 'gpu_name=Tesla_T4 num_gpus=1'; run models/mmgdino/trt/t4_run_e5.sh
(needs the s0 HF push); scp /workspace/trt/*640* + run_e5.log -> results/mmgdino/trt/e5_640/; score the TRT
and PT fp32 valid dumps; add block `e5_640` to results/mmgdino/latency_trt_t4.json; destroy.
Docs: append "E5 (640)" to docs/plans/mmgdino.md; NIGHT_LOG lines in results/NIGHT_LOG.md.
Do NOT touch ffm-llmdet-* boxes or the unlabeled RTX 5090 (61224507).

## Status: COMPLETE (2026-11-19 ~04:25 UTC)
- s0/s1/s2: dumps, logs, metrics and meta.json in results/mmgdino/peft_640_s<seed>/; HF private; boxes destroyed.
- T4 61371397: results/mmgdino/trt/e5_640/, block e5_640 in latency_trt_t4.json; destroyed.
- docs/plans/mmgdino.md "E5 (640)" written; NIGHT_LOG updated. Cost ~$1.24.
- Open: clustered CIs for the E2 "both directions" table (round2.md report step).
