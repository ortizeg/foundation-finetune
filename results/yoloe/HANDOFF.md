# yoloe thread: handoff (keep updated; delete when finished)

Box: vast instance 61024533 (`ffm-yoloe`, RTX 4090, ~$0.42/h),
`ssh -i ~/.ssh/id_rsa -p 39226 root@ssh6.vast.ai`. Box cannot reach github.com or
openaipublic.azureedge.net: weights (yoloe-26x-seg.pt, yolov8x-worldv2.pt,
mobileclip2_b.ts, weights/clip/ViT-B-32.pt) were scp'd into `/workspace/w` (the cwd
every job runs from). `train.py` monkeypatches out the AMP check (it downloads yolo26n.pt).

Runs land in `/workspace/runs/<name>/` (best.pt = val-selected), logs `/workspace/<name>.log`.
Queues on the box, chained by `*.done` flags:
1. `queue.sh`: yoloe_full (done, val 0.774 scored), yoloe_peft (done), yoloworld_full, yoloworld_peft  (1280)
2. `queue2.sh`: peft lr sweeps yoloe_peft_lr1e-2, yoloworld_peft_lr3e-3 (1280)
3. `queue3.sh`: yoloe_full_640, yoloe_peft_640 (lead request: resolution confound)
4. `final_valid.sh`: predicts valid for all runs into `/workspace/out/<run>_valid.json`

## Remaining steps
1. When `/workspace/final_valid.done` exists: scp each `<run>_valid.json` to
   `results/yoloe/<arm>/valid.json`, score: `common/score.sh valid.json valid valid_metrics.json`.
2. Select per peft arm the lr with the higher scored val mAP@50:95 (1e-3 vs sweep lr);
   the chosen run is the arm (`yoloe_peft`, `yoloworld_peft`). Record the sweep in the plan doc.
3. Test ONCE per arm (six arms: yoloe_{peft,full}, yoloworld_{peft,full}, yoloe_{full,peft}_640):
   `python /workspace/ffm/models/yoloe/predict.py --weights /workspace/runs/<run>/weights/best.pt --split test --out /workspace/out/<arm>_test.json --imgsz <1280|640>`
   (PYTHONPATH=/workspace/ffm/models/yoloe, cwd /workspace/w), scp back, score with `test`.
4. Copy `results.csv`, `ffm_train_meta.json`, log tail (`tail -c 20000 | tr '\r' '\n' | tail -200` → train.log)
   per arm; `python models/yoloe/make_meta.py results/yoloe/<arm> 0.4222 "RTX 4090"`.
5. HF push (private) for each selected arm: `python /workspace/ffm/models/yoloe/push_hf.py /workspace/runs/<run> ortizeg/ffm-yoloe-<model>-<arm>[-640]`.
6. `vastai destroy instance 61024533 -y`; confirm with `vastai show instances`.
7. T4: `vast/launch.sh ffm-yoloe-t4 'gpu_name=Tesla_T4 num_gpus=1'`, pip install
   ultralytics==8.4.163 opencv-python-headless (uninstall opencv-python, libxcb missing),
   pull best.pt of yoloe_full (1280) and yoloe_full_640 from HF, run
   `models/yoloe/latency.py --weights ... --imgsz 1280|640 --label ... --out ...` for both,
   write `results/yoloe/latency_t4.json` (list or dict of both), destroy.
8. Write `docs/plans/yoloe.md`.
