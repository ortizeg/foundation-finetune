# mmgdino peft seeds 1, 2 handoff
**s2 DONE 12:27 UTC** (collected, scored val 0.7173 / test 0.7465, box destroyed, meta written). Only s1 remains.
 (queue item 3; use only if the seeds thread dies)
Two RTX A6000 boxes, rented 10:53 UTC 2026-11-17; first launch died (scipy missing for the Hungarian matcher;
`pip install transformers==4.57.3 pycocotools scipy` -> scipy 1.17.1); relaunched s1 11:05, s2 11:08 UTC by `models/mmgdino/run_seed.sh <seed>`
(exact run_all.sh peft command, only `--seed` changes: `train.py --arm peft --out /workspace/runs/peft_s<N>
--epochs 40 --bs 4 --accum 1 --seed <N>`; torch 2.5.1+cu124, transformers 4.57.3, model revision b32293f confirmed).
- s1: instance 61059387 (ffm-mmgdino-s1), $0.422/h, `ssh -i ~/.ssh/id_rsa -p 22989 root@209.137.198.14`
- s2: instance 61059666 (ffm-mmgdino-s2), $0.517/h, `ssh -i ~/.ssh/id_rsa -p 45425 root@82.76.166.173`
Healthy: ep2 val 0.626 (s1) / 0.623 (s2) vs seed 0 0.638; ~38 GB, ~2.7 min/epoch, same pace as seed 0.
Note: s2 had a loss spike in epoch 14 (epoch loss 24.9 vs ~6, no nonfinite iters; val 0.009 at ep14) and recovered
(ep16 0.708, ep18 0.717). Kept as-is (same recipe, no restart); mention it in the plan doc.
Seed 0 took 1.6 h (36 epochs); expect the end around 12:50 UTC.
After training, run_seed.sh itself predicts valid AND test once into /workspace/runs/peft_s<N>/{valid,test}.json
and pushes best/ to private `ortizeg/ffm-mmgdino-peft_s<N>`. Wait for `FINISHED peft_s<N>` in /workspace/run_s<N>.log.
Do NOT touch ffm-mmgdino-t4 (another thread).

Remaining steps per seed N (foundation-finetune repo root, on the Mac):
1. `source vast/instances/ffm-mmgdino-sN.env; O="-i $SSH_KEY -P $SSH_PORT"; R=root@$SSH_HOST; D=results/mmgdino/peft_sN; mkdir -p $D`
   `scp $O $R:/workspace/runs/peft_sN/{valid.json,test.json,train_log.jsonl} $D/`;
   `scp $O $R:/workspace/runs/peft_sN/best/selection.json $D/`; `scp $O $R:/workspace/peft_sN.log $D/train.log`.
   (Do NOT fold the options and host into one "$S:" variable: scp then treats the key file as a local source
   and copies ~/.ssh/id_rsa into $D. Check `ls $D` has no id_rsa.)
   Check `grep pushed $D/train.log` shows `ortizeg/ffm-mmgdino-peft_sN`. Do NOT re-run predict on test.
2. `common/score.sh $D/valid.json valid $D/valid_metrics.json`; `common/score.sh $D/test.json test $D/test_metrics.json`.
3. `vastai destroy instance <id> -y`; confirm with `vastai show instances --raw`.
4. meta.json: `python3 models/mmgdino/make_meta.py peft_sN <train_hours from selection/train_log> <dph*box_hours> '{"notes": "Seed-N repeat of peft (queue item 3), own A6000 (label ffm-mmgdino-sN). Test predicted once."}'`
   (make_meta.py maps peft_sN -> arm peft, run peft_sN, hf ortizeg/ffm-mmgdino-peft_sN; it uses the local python3 on the Mac.)
5. docs/plans/mmgdino.md: seed table (seed | val | test | test mAP50 | selected/run epochs), mean +- sd.
6. results/QUEUE.md item 3 -> [x]; delete this file.
