# smolvlm2 handoff (training running; finish when both logs end)
Box 61024701 RTX A6000 $0.42/h — `ssh -p 40328 root@192.54.244.15` (proxy drops). RESTARTED 07:14 UTC (02:14 EST) with fixed val monitor; ETA ~05:15 EST (12 ep, eval every 2, patience 3). First attempt aborted (in /workspace/aborted_v1): coco_map returned -1.0 (pycocotools 2.0.11 summarize uses maxDets=100, not in [1,10,300]) so best/ was never saved; at ep2 the real AP50 was ~0.001 (format learned, localisation not).
Logs /workspace/{peft,full}.log; runs /workspace/run_<arm>/{best,valid.json,history.json,best_epoch.json,train_meta.json}.
From /workspace/ffm/models/smolvlm2 on the box:
1. If an arm OOMed: `nohup python train.py --arm <arm> --out /workspace/run_<arm> --epochs 12 > /workspace/<arm>.log 2>&1 &` after the other ends.
2. `python predict.py --arm <peft|full> --ckpt /workspace/run_<arm>/best --split <valid|test> --out /workspace/out/<arm>/<split>.json` (test once).
3. `python predict.py --arm zeroshot --split valid --out /workspace/out/zeroshot/valid.json`
4. `python push_hf.py <arm> /workspace/run_<arm>/best` (private)
5. scp to results/smolvlm2/<arm>/; `common/score.sh <dump> <split> results/smolvlm2/<arm>/<split>_metrics.json`
6. `vastai destroy instance 61024701 -y`
7. T4 `ffm-smolvlm2-t4`: `python latency.py --arm <arm> --ckpt <dir> --out latency_t4.json` (1 pass), destroy.
8. meta.json per arm + docs/plans/smolvlm2.md with deviations: connector unfrozen+unquantised (Q1 never actually unfroze it); LoRA text-only q,k,v,o (Q1 also hit SigLIP); manual grad-ckpt instead of prepare_model_for_kbit_training (breaks inputs_merger on transformers 5.2); inputs_merger dtype patch; llm_int8_skip_modules full path; full arm fp32 master + bf16 autocast + AdamW8bit; selection on pycocotools val; latency 1 pass; single seed (Q1 range 58.5–94.5%); 0–1000 grid ceiling 0.964 val; zero-shot on 2 imgs = all zero-area boxes.
Versions: transformers 5.2.0, peft 0.18.1, bitsandbytes 0.49.2, torch 2.5.1.

## UPDATE 05:12 EST — training STOPPED MANUALLY at epoch 8 (both arms)
Val mAP@50:95 (fixed monitor) every 2 epochs: peft 0.0003 / 0.0012 / 0.0005 / 0.0009; full 0.0004 / 0.0002 / 0.0007 / 0.0003 — at the floor, no trend. Stopped to save ~1 h of box time; record this rule in meta.json ("manual stop: 4 val passes all < 0.002"). best/ dirs exist from the fixed monitor. Remaining: steps 2–8 above (predict valid+test once from run_<arm>/best, zero-shot val, push private HF, score, destroy box, T4 latency with 1 pass, meta.json, plan doc).
