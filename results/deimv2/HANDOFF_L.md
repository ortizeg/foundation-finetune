# deimv2 L handoff (DEIMv2-L, DINOv3 ViT-S/16; both arms training concurrently)

**Box** 61030160 `ffm-deimv2l`, RTX A6000 48 GB, 16 cpu, $0.557/h, rented 06:33 UTC 2026-11-17.
`ssh -i ~/.ssh/id_rsa -p 41584 root@71.241.245.11` (also in vast/instances/ffm-deimv2l.env).
Do NOT touch box 61025918 `ffm-deimv2` (the M run; its own HANDOFF.md).
Launched 06:35 UTC, ~40 s/epoch each (concurrent, 32.7 GB used), 120 epochs -> ETA ~08:00-08:15 UTC.
Logs `/workspace/l_{peft,full}.log`; per-epoch JSON `/workspace/out/l_{peft,full}/log.txt`
(`test_coco_eval_bbox[0]` = val mAP50:95). Launch cmd (cwd /workspace/DEIMv2):
`python3 train.py -c configs/deimv2/deimv2_l_bball_<arm>.yml --use-amp --seed=0 -t /workspace/ckpts/deimv2_l_coco.pth`

**Setup facts** (already done on the box): `models/deimv2/setup_box_l.sh` (runs setup_box.sh, then
wraps HF `Intellindust/DEIMv2_DINOv3_L_COCO` @6ce90ce1 -> /workspace/ckpts/deimv2_l_coco.pth, 32.63M
tensors-params). Backbone weights come from that COCO checkpoint (weights_path=/nonexistent, as in M);
the gated Meta DINOv3 ViT-S file was not needed. COCO zero-shot sanity check on val (person->player,
ball->ball): interaction_indexes [5,8,11] (upstream) 0.1244 vs [3,7,11] 0.1038 -> kept [5,8,11].
Tuning load: only class heads + denoising_class_embed re-init (5 classes) and decoder.up/reg_scale.
Params: model 32.13M; `peft` trainable 10.85M (DINOv3 ViT-S frozen, ~21.3M); `full` all (log says 32.45M
trainable, counts some buffers-like params; model total 32.13M). Recipe = upstream L (lr 5e-4 head,
backbone 1.25e-5, wd 1.25e-4, EMA, AMP) with M's shortened schedule: bs16, warmup 50 it, 120 ep,
flat 64, aug policy [4,64,108], mixup [4,64], copyblend [4,108], matcher change 96. Upstream L is 68 ep /
warmup 2000 / bs32. Smoke test done: epoch-3 full ckpt -> predict.py valid -> common/score.sh =
0.4974 (upstream eval said 0.497), so predict + dump format + scorer agree. Early val: peft 0.432 @ep3,
full 0.497 @ep3. Smoke dumps live only in scratch, not results/.

## Remaining steps (finisher)
1. Wait for both arms to finish (`grep -c "Total time" /workspace/l_*.log` = 120, or processes gone:
   `pgrep -f deimv2_l_bball`). Check for Traceback/OOM in the logs.
2. Pick the checkpoint per arm by VAL only: compare best_stg1.pth vs best_stg2.pth (upstream prints
   `best_stat` in the log; best_stg2 exists only if stage 2 (epochs >= 108) beat stage 1). Use the max
   val mAP50:95 from log.txt to decide which file holds it.
3. Predict valid, then test ONCE, per arm:
   `cd /workspace/ffm/models/deimv2 && python3 predict.py --cfg /workspace/DEIMv2/configs/deimv2/deimv2_l_bball_<arm>.yml --ckpt /workspace/out/l_<arm>/best_stgX.pth --split valid --out /workspace/l_<arm>_valid.json`
   (same with `--split test --out /workspace/l_<arm>_test.json`).
4. scp to `results/deimv2/l_<arm>/{valid.json,test.json}` and `/workspace/l_<arm>.log` -> `train.log`
   (also copy `/workspace/out/l_<arm>/log.txt` as `epoch_log.jsonl`). Score locally:
   `common/score.sh results/deimv2/l_<arm>/valid.json valid results/deimv2/l_<arm>/valid_metrics.json`
   and the same for test. Valid score must match the log's val mAP for that epoch (sanity).
5. Push to PRIVATE HF from the box: `ortizeg/ffm-deimv2-l_<arm>` with the selected .pth, the config yml
   (and deimv2_dinov3_l_coco.yml + base includes or just note upstream commit f005f50):
   `python3 -c "from huggingface_hub import create_repo,upload_folder; t=open('/root/.hf_token').read().strip(); create_repo('ortizeg/ffm-deimv2-l_<arm>',private=True,exist_ok=True,token=t); upload_folder(repo_id='ortizeg/ffm-deimv2-l_<arm>',folder_path='<dir>',token=t)"`
6. Destroy: `vastai destroy instance 61030160 -y`; confirm with `vastai show instances`.
   Cost so far: $0.557/h from 06:33 UTC; record dph x hours. L budget $6.
7. T4 latency (the better arm by val, or both): rent `vast/launch.sh ffm-deimv2l-t4 'gpu_name=Tesla_T4 num_gpus=1'`
   (or reuse a deimv2 T4 session if the M finisher has one up, only if it is labeled for deimv2), run
   `bash /workspace/ffm/models/deimv2/setup_box_l.sh`, pull the ckpt from HF, then
   `cd /workspace/ffm/models/deimv2 && python3 latency.py --cfg /workspace/DEIMv2/configs/deimv2/deimv2_l_bball_<arm>.yml --ckpt <pth> --name "DEIMv2-L (<arm>)" --out /workspace/latency_t4_l.json`
   -> `results/deimv2/latency_t4_l.json` (keep M's latency_t4.json separate). Optional TRT as in HANDOFF.md
   (published DEIMv2-L TRT fp16 on T4 ~10.5 ms per upstream README). Destroy T4.
8. Write `results/deimv2/l_<arm>/meta.json` (model DEIMv2-L, backbone dinov3_vits16, init HF repo+rev,
   upstream commit, config, selected ckpt + epoch + val mAP, trainable/total params, GPU, wall time,
   cost, HF repo).
9. Append an "L variant" section to `docs/plans/deimv2.md`: why L (DINOv3 ViT-S, gated weights now
   available; the M run uses the distilled ViT-Tiny+), arm definitions + param counts above, recipe and
   schedule deviation (same as M), val/test table per arm next to M, cost, latency, deviations
   (backbone from COCO ckpt not Meta file; interaction_indexes choice; val annotation id 0 warning from
   torchvision only affects upstream's in-training eval, not common/score.sh), problems.
