# deimv2 handoff (training running; both arms ~1 min/epoch, 120 epochs, ETA ~08:30 UTC = 03:30 EST)
Box 61025918 RTX 4090 $0.474/h — `ssh -i ~/.ssh/id_rsa -p 37196 root@ssh1.vast.ai`. Logs /workspace/{peft,full}.log; per-epoch /workspace/out/<arm>/log.txt.
Model DEIMv2-M, distilled DINOv3 ViT-Tiny+ (ungated), 18.2M params; init Intellindust/DEIMv2_DINOv3_M_COCO @c5db2fc via models/deimv2/hf_to_pth.py; upstream f005f50 (UPSTREAM.txt). peft = finetune:False backbone frozen 8.57M/18.24M; full = all 18.24M. Recipe = upstream M, shortened like published DEIM-M (bs16, warmup 50 it, 120 ep, flat to 64, no-aug 108, matcher 96). interaction_indexes [3,7,11] (val-chosen vs HF [5,8,11]). predict.py tolerates missing decoder.up/reg_scale only.
1. Pick higher of best_stg2/best_stg1 by val in log.txt.
2. `cd /workspace/ffm/models/deimv2 && python3 predict.py --cfg /workspace/DEIMv2/configs/deimv2/deimv2_m_bball_<arm>.yml --ckpt /workspace/out/<arm>/best_stgX.pth --split valid|test --out /workspace/<arm>_<split>.json` (test once)
3. scp → results/deimv2/<arm>/, common/score.sh. 4. Push private ortizeg/ffm-deimv2-<arm>. 5. Destroy box.
6. T4: models/deimv2/latency.py (PyTorch fp16). 7. Optional TRT: tools/deployment/export_onnx.py + `trtexec --fp16 --shapes=images:1x3x640x640,orig_target_sizes:1x2` in nvcr.io/nvidia/pytorch:24.08-py3 (TRT 10.3); published DEIM-M 6.61 ms.
8. meta.json, train.log, metrics, docs/plans/deimv2.md. setup_box.sh skips transformers/calflops (they upgrade torch).
