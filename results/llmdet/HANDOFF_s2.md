# llmdet peft seed-2 handoff (queue item 4; use only if the s2 thread dies)
Box 61043877 (label ffm-llmdet-s2), A100 80GB PCIe, $0.889/h, rented 08:33 UTC 2026-11-17.
`ssh -i ~/.ssh/id_rsa -p 20794 root@ssh9.vast.ai`
Launched 08:34 UTC by `models/llmdet/watch_s2.sh`: identical to peft_s1 except `--seed 2`
(`train.py --arm peft --batch 2 --accum 2 --epochs 20 --patience 5 --seed 2 --out /workspace/runs/peft_s2`),
torch 2.5.1+cu124, transformers 4.57.1, kernels 0.10.5 (deformable-detr snapshot a4431ff2 confirmed), no accelerate.
Healthy: 27.2 GB, ~142 s/epoch, ep1 val 0.652. Expect the end around 09:35 UTC.
The on-box watcher (`auto_finish.sh peft peft_s2`, log /workspace/finish_peft_s2.log) applies the
patience-5 / epoch-20 rule, predicts valid AND test once into /workspace/runs/peft_s2/{valid,test}.json,
and pushes best/ to private `ortizeg/ffm-llmdet-peft_s2`. Wait for "FINISHED peft_s2" there.

Remaining steps (from the foundation-finetune repo root, on the Mac):
1. `S="-i $HOME/.ssh/id_rsa -P 20794 root@ssh9.vast.ai"; D=results/llmdet/peft_s2`
   `scp $S:/workspace/runs/peft_s2/{valid.json,test.json,history.json} $D/` and
   `scp $S:/workspace/peft_s2.log $D/train.log`. Check finish log says `pushed ortizeg/ffm-llmdet-peft_s2 True`.
   Do NOT re-run predict on test.
2. `common/score.sh $D/valid.json valid $D/valid_metrics.json` and `common/score.sh $D/test.json test $D/test_metrics.json`.
3. `vastai destroy instance 61043877 -y`; confirm with `vastai show instances --raw` (no ffm-llmdet-s2).
4. `python models/llmdet/make_meta.py peft_s2 --arm peft --gpu "NVIDIA A100 80GB PCIe (vast.ai)" --dph 0.889 --seed 2 --hf-repo ortizeg/ffm-llmdet-peft_s2 --notes "Seed-2 repeat of the peft arm (follow-up queue item 4), alone on its own A100 (label ffm-llmdet-s2). Test predicted once."`
5. docs/plans/llmdet.md: add row `| peft, seed 2 | <val> | <test> | <test mAP50> | <best> / <epochs run> (...) |` under seed 1;
   update the seed-spread sentence, the cost table (one more line: A100 $0.889/h x box hours), the HF repo list and the Files list (`watch_s2.sh`, `peft_s2`).
6. Delete this file.
