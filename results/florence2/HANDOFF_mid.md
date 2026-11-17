# florence2 `lora_all64` handoff (follow-up queue item 1)

State when written: training launched and healthy on vast instance **61041553**
(label `ffm-florence2-mid`, RTX A6000, $0.517/h, started 2026-11-17 ~08:11 UTC).
If `results/florence2/lora_all64/test_metrics.json` exists, everything below is done.

- Arm: LoRA r=64 / alpha=128 / dropout 0.05 on all 192 linear layers of the language
  encoder-decoder layers (self-attn, cross-attn q/k/v/out_proj, fc1, fc2), plus the
  connector as in `peft`. DaViT, embeddings and lm_head are frozen.
  **Trainable 36,804,608 / 811,068,416 (4.54%)**.
- Code: `models/florence2/train.py --arm lora_all64` (new `LORA_ARMS` table, regex
  `LORA_TARGET_ALL`). Everything else is the `peft` recipe: 768 px, batch 8, lr 2e-4, wd 0,
  40 epochs max, eval every 2, patience 4, seed 0.
- Box: `ssh -i ~/.ssh/id_rsa -p 33666 root@ssh8.vast.ai` (env: `vast/instances/ffm-florence2-mid.env`).
  Log `/workspace/lora_all64.log`. Run dir `/workspace/runs/lora_all64/` (`best/`, `summary.json`, `train.log`).

## Remaining steps

1. Wait for `DONE best ...` in `/workspace/lora_all64.log` (`summary.json` appears).
2. Predict each split ONCE (greedy, as for peft):
   ```
   cd /workspace/ffm/models/florence2
   python predict.py --ckpt /workspace/runs/lora_all64/best --split valid --out /workspace/runs/lora_all64/valid.json
   python predict.py --ckpt /workspace/runs/lora_all64/best --split test  --out /workspace/runs/lora_all64/test.json
   ```
3. Push privately: `python push_hf.py /workspace/runs/lora_all64/best ortizeg/ffm-florence2-lora_all64`
4. scp `valid.json test.json train.log summary.json` to `results/florence2/lora_all64/`.
5. Score locally:
   `common/score.sh results/florence2/lora_all64/valid.json valid results/florence2/lora_all64/valid_metrics.json`
   (and the same for test).
6. Destroy: `vastai destroy instance 61041553 -y`, then confirm with `vastai show instances`.
7. Write `results/florence2/lora_all64/meta.json` (copy of `peft/meta.json` with arm
   definition, trainable params, seed 0, selected epoch, history from summary.json, cost
   = box hours x 0.517, hf_repo).
8. Append a `lora_all64` section to `docs/plans/florence2.md` (arm row, val/test,
   per-class test AP50, cost) and mark item 1 `[x]` in `results/QUEUE.md`.
Done: see docs/plans/florence2.md lora_all64 section; all steps complete.
