# Night log

## 2026-11-17 00:55 EST — $4.32 spent, burn $6.29/h
- llmdet: training both arms; val peft ep3 0.693, full ep2 0.694 (zero-shot val 0.359). Told to early-stop at patience 5 / ep 20.
- florence2: peft training, ep13, GPU 100%.
- mmgdino: peft training, ep6, GPU 100%.
- owlv2: peft sweep, best val 0.430 @ ep2.
- paligemma2: peft training, ep4 (gate opened 00:40).
- qwen3vl: 8B LoRA training, epoch 1.
- yoloe: smoke stage, weight downloads timing out, then retrying.
- deimv2: box refuses SSH; told to relaunch.
- smolvlm2: box came up empty (proxy SSH dropped during setup); told to finish setup via direct IP or relaunch.
- sam3: waiting on Meta HF approval.
- anchor-t4: TRT image not pulled within 15 min twice; relaunching with a 40 min wait. Launcher now falls back to direct-IP SSH.

## 2026-11-17 01:35 EST — $8.23 spent, burn $6.36/h; all boxes training, no stalls
- llmdet: peft ep7 val 0.720 (best so far). mmgdino: peft ep20 0.704 (best 0.709 @14). florence2: peft DONE 0.513; full ep12 (best 0.652).
- owlv2: peft sweep2 best 0.554 @54. deimv2-M: ep~10/120, ETA 03:30. qwen3vl: 4B/8B LoRA epoch 3 (4B ep1 val 0.477 official scorer).
- paligemma2: peft ep15 (best 0.284). yoloe: full ep47/80. smolvlm2: training, first val at ep2.
- DINOv3 gate OPEN → spawned DEIMv2-L run (box ffm-deimv2l). sam3 still 403. anchor-t4 still pulling TRT image.
- Reference: fine-tuned detectors scored on val (results/reference_detectors_valid_merged5.json): DEIM-M 0.695 best.
