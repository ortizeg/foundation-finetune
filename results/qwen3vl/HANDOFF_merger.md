# HANDOFF: qwen3vl merger-unfrozen rerun (in progress)

Boxes (vast.ai; destroy when done, confirm with `vastai show instances`):
- 4B `peft_4b_merger`: instance 61153375, L40S, label ffm-qwen3vl-merger4b,
  `ssh -i ~/.ssh/id_rsa -p 36750 root@ssh9.vast.ai` (env: vast/instances/ffm-qwen3vl-merger4b.env)
- 8B `peft_merger`: instance 61156200 (first try 61153376 never booted, auto-destroyed), A100-SXM4-80GB,
  label ffm-qwen3vl-merger8b, `ssh -i ~/.ssh/id_rsa -p 36402 root@ssh8.vast.ai` (env: vast/instances/ffm-qwen3vl-merger8b.env), $1.117/h, finisher started ~25 min after the 4B

On-box: /workspace/finisher.sh <model> <run> (nohup, log /workspace/finisher.log, prints FINISHED):
pip vllm 0.34.0 / transformers 5.22.2 / peft 0.21.3 -> audit mk_merger.py patch -> train 5 ep
(/workspace/train.log, ckpt /workspace/ckpt/<run>/epoch_k incl. merger.pt) -> merge_pred.py + predict.py val per epoch
-> /workspace/preds/<run>/epoch_k_valid.json. Runs: 4B run=p4m, 8B run=p8m.

Remaining:
1. Pull val dumps, score with common/score.sh, argmax val mAP@50:95 selects epoch.
2. `bash /workspace/test_pred.sh <model> <run> <ep>` ONCE -> epoch_<ep>_test.json; score locally.
3. Write results/qwen3vl/{peft_merger,peft_4b_merger}/{valid,test}.json, *_metrics.json, meta.json, train.log.
4. Push /workspace/ckpt/<run>/epoch_<ep> to private HF ortizeg/ffm-qwen3vl-<arm> (models/qwen3vl/push_hf.py asserts private).
5. Destroy both boxes. Append "Corrected recipe (merger unfrozen)" to docs/plans/qwen3vl.md; one line to results/NIGHT_LOG.md.

State at handoff: the 4B was training (epoch 3, step 122/290, 14.5 min in, trainable 120,901,632, which matches the audit).
The 8B finisher was in its pip install. Neither box had a val dump yet. Scratch helpers (`bx` ssh wrapper, `sweep.sh`
val scorer, finisher.sh/test_pred.sh copies) are in the session scratchpad, which is not durable. The on-box copies are in /workspace.
Spend so far is about $0.6 (4B L40S $0.80/h, about 40 min; 8B A100 $1.12/h, about 10 min; the failed first 8B box billed little or nothing).
Expected totals are 4B about $1 and 8B about $2.5, under the $5 cap.

## Update 2026-11-17 ~20:57 EST
- 4B p4m DONE except push/destroy: val sweep ep1-5 = 0.467/0.512/0.541/0.499/0.553 -> ep5 selected. Test predicted ONCE
  (ep5) = 0.588 (val 0.553). results/qwen3vl/peft_4b_merger/{valid,test}.json + metrics + train.log written; meta.json pending.
  HF push of /workspace/ckpt/p4m/epoch_5 -> ortizeg/ffm-qwen3vl-peft-4b-merger in progress ON BOX (egress ~100 KB/s, 270 MB).
  Do NOT re-run test_pred.sh on the 4B.
- 8B p8m: trained, val predict running (ep1 0.471, ep2 0.524).
- ~21:05 EST: 8B p8m FINISHED. Val sweep ep1-5 = 0.471/0.524/0.546/0.554/0.553 -> ep4 selected.
  test_pred.sh p8m 4 LAUNCHED ONCE (log /workspace/test_pred.log). Do NOT relaunch; just pull epoch_4_test.json.
- ~21:25 EST: COMPLETE. 8B test (ep4) 0.570, 4B test (ep5) 0.588. Both pushed (private, verified) and both boxes
  (61153375, 61156200) destroyed, confirmed via `vastai show instances`. Docs + NIGHT_LOG updated. Nothing remaining.
