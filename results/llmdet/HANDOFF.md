# llmdet handoff (thread resumed 01:00 EST; use only if it dies)
Box 61022652 A100 PCIe $0.89/h — `ssh -i ~/.ssh/id_rsa -p 26344 root@ssh8.vast.ai`. Early-stop rule: patience 5 epochs or epoch 20 (kill process; best/ saved).
1. Wait for "DONE best_epoch=" (or apply rule) in /workspace/{peft,full}.log.
2. `cd /workspace/ffm/models/llmdet && python predict.py --ckpt /workspace/runs/<arm>/best --split valid|test --out /workspace/<arm>_<split>.json` (test once).
3. scp back; common/score.sh into results/llmdet/<arm>/.
4. Push /workspace/runs/<arm>/best to private ortizeg/ffm-llmdet-<arm>. 5. Destroy box.
6. T4: `python models/llmdet/latency.py --ckpt <hf repo> --name ... --out latency_t4.json`.
7. meta.json + docs/plans/llmdet.md. Recipe: HF transformers 4.57.1 port of iSEE-Laboratory/llmdet_large, prompt "player . ball . referee . rim . number .", AdamW 1e-4 cosine 200 warmup, clip 0.1, bs2x2, hflip, ms 480–800 short side, test 800/1333, top300 ≥0.01 no NMS; peft 38.96M/343.05M trainable; full backbone/text 0.1x lr, wd .05, drop-path .2; compiled deformable-attn kernel (kernels-community/deformable-detr) fp32; torch 2.5.1 pinned.
Val so far: peft ep1 .645 ep2 .674 ep3 .693; full ep1 .668 ep2 .694; zero-shot val .359.
