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

## 2026-11-17 01:55 EST — $10.73 spent, burn $7.11/h; 12 boxes, no stalls
- yoloe: yoloe_full val **0.774** (official scorer) at imgsz=1280 — resolution confound vs 640 detectors; asked for 640 control runs. yoloworld_full ep27/80.
- paligemma2: peft DONE — val 0.293, **test 0.278** (ball AP50 0.21; 448px squash). zero-shot mix-448 val 0.008. full arm ep5; T4 latency box running.
- llmdet full ep10; mmgdino peft ep28; owlv2 sweep3; florence2 new peft1024 run (1024 px) ep2; qwen3vl 8B ep4; smolvlm2 training.
- deimv2-M training (GPU 0% at sample, log advancing); deimv2-L full ep21 val 0.603.
- anchor-t4 (pip TRT 10.3): YOLOX-M 5.84 ms vs published 5.68 (+2.6%); DEIM-M engine building.
- sam3 still 403.

- 02:00 anchor-t4 DONE: TRT 10.3 fp16 GPU-compute on vast T4 — YOLOX-M 5.84 ms (pub 5.68, +2.6%), DEIM-M 6.67 ms (pub 6.61, +0.9%); reruns within 0.4%. Box destroyed.
- 02:15 smolvlm2: FIXED + RESTARTED. Val monitor returned mAP -1.0 every eval (pycocotools 2.0.11 summarize() scores at maxDets=100, not in [1,10,300]) → best/ never saved, patience would have ended the run at ep6 with no checkpoint. Patched coco_map to read precision at maxDets=300 (GT self-score 0.998), restarted both arms (lost ~70 min, ~$0.5). ep2 real AP50 was ~0.001.
- 02:15 deimv2-M full best 0.671 @72; deimv2-L peft 0.617 @52; owlv2 sweep3 ep100 0.541; llmdet peft ep15; mmgdino ep35; paligemma2 full ep10; florence2 full1024 ep3; qwen3vl eval4b; yoloe peft lr1e-2 sweep.

## 2026-11-17 02:35 EST — $15.20 spent, burn $6.66/h; no stalls
- **mmgdino peft DONE: val 0.713, TEST 0.749** (above YOLO26m 0.716, the best published detector). full arm training (ep4 val 0.668).
- florence2 DONE both arms: peft val 0.512 / test 0.499; full val 0.672 / test 0.655. T4 latency box launching.
- paligemma2: peft test 0.278; full finished ep15; T4 latency (peft) running 42 min (slow generation, process alive).
- llmdet full ep17; deimv2-L peft 0.668 @86; deimv2-M training; owlv2 sweep3; qwen3vl eval 8B; yoloe 640 control (yoloe_full_640 ep40/80); smolvlm2 restarted run training.
- sam3 still 403.
- 03:00 yoloe DONE (all 6 arms, boxes destroyed, $1.11): test yoloe_full@1280 0.775, yoloe_full@640 0.737, yoloworld_full@1280 0.776, yoloworld_peft@1280 0.711, yoloe_peft(linear probe)@1280 0.414, @640 0.315. T4 fp16 PyTorch: YOLOE full 28.9 ms@640 / 57.3 ms@1280; YOLO-World full 80.6 ms@1280.

## 2026-11-17 03:15 EST — $19.20 spent, burn $5.15/h
- **llmdet DONE main arms: peft val 0.739 / TEST 0.776; full val 0.739 / TEST 0.785.** Thread now running peft seed 1 (queue item 4 [~]).
- deimv2 M (peft 0.682, full 0.688 val) + L (peft ~0.668, full 0.683 val) training FINISHED, boxes idle → spawned one deimv2 finisher (both variants, T4 PyTorch + TRT).
- **sam3 gate OPEN (sam3.pt 200)** → spawned sam3 launcher (queue item 5 [~]).
- florence2 main done → spawned lora_all64 middle-level run (queue item 1 [~]).
- mmgdino full ep15; owlv2 full ep6 (0.545); qwen3vl eval full; smolvlm2 training; paligemma2-t4 latency still running (82 min, slow generation); florence2-t4 latency running; owlv2-t4 booting.
- 03:30 florence2 main DONE ($1.04): peft test 0.499, full test 0.655; T4 fp16 PyTorch ~1.3 s/img (generation). 1024 px dropped on val. lora_all64 running on ffm-florence2-mid.
- 03:40 paligemma2 DONE ($2.75, boxes destroyed): peft test 0.278, full test 0.265 (448px squash limits ball/number); T4 fp16 ~9.9 s/frame.

## 2026-11-17 03:50 EST — $21.57 spent, burn $5.81/h
- deimv2 (finisher, T4 timing running): test M peft 0.670, M full 0.701, L peft 0.668, L full 0.695 — the frozen-DINOv3 arm loses ~3 pt (M) / ~3 pt (L); all ≈ DEIM-M 0.686.
- qwen3vl: 8B LoRA val 0.517 / test 0.548; 4B LoRA val 0.504 / test 0.533. Full 4B run in progress (ep1).
- sam3 TRAINING both arms on A100 (zero-shot val 0.479; ep2 full 0.663 / peft 0.630). HANDOFF written; ETA ~05:45.
- llmdet peft seed 1 finished on box (thread to collect / run seed 2). mmgdino full ep21; owlv2 full best 0.577 @7 (T4 box idle waiting); florence2-mid ep14; smolvlm2 training.
- 04:00 llmdet DONE ($2.9): peft s0 test 0.776, full 0.785, peft s1 0.770; T4 fp16 ~735-744 ms. Spawned peft seed 2.

## 2026-11-17 03:55 EST — $23.52 spent, burn $5.80/h; no stalls
- owlv2 full ep9 val 0.610 (up from peft 0.554); sam3 ep6; llmdet-s2 ep7; florence2-mid ep31; mmgdino full retry lr5e-5 ep2; qwen3vl full-4B ep3; smolvlm2 training; deimv2 T4 (TRT build) running.
- 04:10 florence2 lora_all64 DONE ($0.45): test 0.492 vs peft 0.499 vs full 0.655 — more LoRA capacity on the language side changes nothing; frozen DaViT is the bottleneck (ball AP50 0.29→0.34 vs 0.65 full).

## 2026-11-17 04:15 EST — $25.44 spent, burn $5.16/h; no stalls
- llmdet-s2 ep16; sam3 ep9; mmgdino full(lr5e-5) ep7; owlv2 final_full running; qwen3vl full-4B ep5/6; smolvlm2 training; deimv2 T4 TRT build.
- 04:32 llmdet peft seed 2 DONE (lead finished it): val 0.735, test 0.786; seeds 0/1/2 test 0.776/0.770/0.786 (mean 0.777 ± 0.008). Box destroyed. deimv2 T4 done (finisher writing up). NOTE: unlabelled RTX PRO 6000 comfy box 61049246 ($1.59/h) is NOT ours — left alone; inflates credit-based spend.
- 04:40 deimv2 DONE ($2.49 finisher-reported, all boxes destroyed): test M peft 0.670, M full 0.701, L peft 0.668, L full 0.695. T4 TRT fp16: M 11.08 ms, L 13.16 ms (DEIM-M 6.67 on same protocol); PyTorch e2e 66 / 71 ms.

## 2026-11-17 04:55 EST — $29.16 spent (incl. the non-project comfy box), burn $4.40/h; no stalls; all ffm HF repos private
- owlv2: peft val 0.557 / test 0.541; full val 0.624 / test 0.612. Thread now running extra peft seeds.
- qwen3vl: full (4B, LLM full FT, vision frozen) val 0.539 / test 0.541 vs LoRA-4B 0.533, LoRA-8B 0.548. T4 latency box setting up. Queue item 2 skipped (no gap).
- sam3 ep15; mmgdino full(lr5e-5) ep18; smolvlm2 training.

## 2026-11-17 05:12 EST — $30.63 spent (incl. non-project comfy box), burn $4.40/h
- sam3 training DONE both arms (peft best val 0.667 @7, early-stopped; full best.pt saved) → spawned sam3 finisher.
- smolvlm2 STOPPED manually at ep8: val mAP 0.0002–0.0012 for 4 passes per arm (format learned, no localisation) → spawned finisher (predict best/, zero-shot, T4, destroy).
- mmgdino full(lr5e-5) ep23 (seeds 1–2 queued after); owlv2 extra peft seeds; qwen3vl T4 latency installing.

## 2026-11-17 05:35 EST — $32.27 spent (incl. non-project comfy box), burn $3.64/h; no stalls
- **sam3: peft (4.6% trainable) val 0.668 / test 0.702; full val 0.709 / test 0.737** (zero-shot val 0.479). A100 destroyed; T4 latency running.
- smolvlm2 finisher running (T4 latency + predictions). qwen3vl T4 still pip-installing (slow CUDA-13 wheel downloads, driver 580 OK). mmgdino full(lr5e-5) ep29; owlv2 peft seeds.
- 05:45 sam3 DONE ($2.75, boxes destroyed): T4 fp16 full @1008px 1137 ms median.

## 2026-11-17 05:55 EST — $33.26 spent (incl. non-project comfy box), burn $2.67/h
- **mmgdino main DONE: peft val 0.713 / test 0.749; full val 0.713 / test 0.744** (zero-shot val 0.396). T4 latency running. Spawned peft seeds 1–2 (queue item 3 [~]).
- smolvlm2: peft test 0.0003, full test 0.0002, zero-shot val 0.000 (format without localisation). T4 latency running.
- qwen3vl T4 box gone; latency file not yet in results (thread still alive). owlv2 peft seeds running (~0.556).
- 06:05 mmgdino main DONE ($2.31; own boxes destroyed): Swin-B, peft 16% trainable test 0.749, full test 0.744 (full = lr1e-4 run ep14 ckpt, run diverged after ep16 and was stopped before test; lr5e-5 rerun peaked lower on val). T4 fp16 466 ms. Seed boxes ffm-mmgdino-s1/s2 belong to the seeds run (queue item 3).

## 2026-11-17 06:15 EST — $34.38 spent (incl. non-project comfy box), burn $3.33/h; no stalls
- owlv2 peft seeds: s0 0.541, s1 0.539, s2 0.541 test (val 0.557/0.556/0.556) — very stable. Now running full-arm seeds.
- mmgdino peft seeds 1–2 training (ep3 / ep1).
- smolvlm2 T4 latency still running (slow 1-pass generation). qwen3vl latency missing → asked thread.
- Report build running in object-detection-eval worktree.

## 2026-11-17 06:35 EST — $35.51 spent (incl. non-project comfy box), burn $3.49/h; no stalls
- mmgdino seeds ep10 / ep9; owlv2 full seeds (best 0.603 @6); qwen3vl T4 latency running (new T4); smolvlm2 T4 latency running 69 min (1-pass, ~40 s/img generation; process alive).
- 06:45 smolvlm2 DONE ($2.42, boxes destroyed): test 0.0003 / 0.0002; T4 21.4 s/frame.

## 2026-11-17 06:55 EST — $36.61 spent (incl. non-project comfy box), burn $3.26/h; no stalls
- mmgdino seeds ep17 / ep16; owlv2 full seeds ep7; qwen3vl T4 latency running (generation, 23 min).

## 2026-11-17 07:15 EST — $37.72 spent (incl. non-project comfy box), burn $3.26/h; no stalls
- mmgdino seeds ep25 / ep24 (on-box auto-finishers per HANDOFF_seeds.md); owlv2 full seed best 0.635 @8; qwen3vl T4 latency running 43 min (generation).

## 2026-11-17 07:35 EST — $38.77 spent (incl. non-project comfy box), burn $2.75/h; no stalls
- mmgdino peft seed 2 DONE: val 0.717 / test 0.747 (seed 0: 0.749). Seed 1 at ep32 (val 0.713).
- owlv2 full seed ep10; qwen3vl T4 latency 63 min (generation).

## 2026-11-17 07:55 EST — $39.64 spent (incl. non-project comfy box), burn $2.75/h; no stalls
- mmgdino seed1 ep40; owlv2 full seed best 0.645 @11; qwen3vl T4 latency 86 min (passes=1, 4B fp16 generation slow; on-box waiter).
- Report committed in object-detection-eval worktree (58ced7b); regenerate with `pixi run finetune-report` once remaining items land.
- 08:05 mmgdino seeds DONE ($1.66): peft test s0 0.749 / s1 0.761 / s2 0.747 (mean 0.752 ± 0.008). Boxes destroyed. A stray local copy of ~/.ssh/id_rsa made by the seeds thread was deleted before commit; verified absent from both repos history+trees; .gitignore now blocks key files.
- 08:20 owlv2 DONE ($4.64, boxes destroyed): peft test 0.541 (seeds 0.541/0.540/0.541), full test 0.612 (seed1 0.638); T4 fp16 1826 ms (600 ms CPU preprocessing).
- 09:15 qwen3vl DONE ($6.50, boxes destroyed): peft-8B test 0.548, full-4B 0.541, peft-4B 0.533; T4 fp16 4B 74.7 s/img (20-image subset; full protocol killed after 2.75 h).

## 2026-11-17 09:15 EST — ALL RUNS COMPLETE. No ffm-* instances remain.

## 2026-11-17 ~11:45 EST — follow-up round (user-requested)
- TensorRT fp16 T4 engines launched for sam3 (full), llmdet (peft), mmgdino (peft), owlv2 (full), yoloe (4 arms); brief in scratchpad trt_brief.md. VLMs excluded (need TensorRT-LLM for generation).
- TRAINING_SUMMARY.json being built (epochs, steps, hours, full_type taxonomy).
- PR plan: (1) object-detection-eval: push branch `foundation-finetune`, `gh pr create` against main. (2) foundation-finetune: create PRIVATE GitHub repo ortizeg/foundation-finetune; push the first scaffold commit as `main`, push everything else as branch `overnight-study`, open a PR. Never push key files; run a secret scan (grep for "PRIVATE KEY", hf_, api keys) before pushing.

## 2026-11-17 12:00 EST — round 2 launched (31 boxes, $16.4/h); project spend ~$37
- FIX: new boxes lacked pycocotools → mmgdino frac25_d0 crashed at first val. Installed pycocotools on all 24 reachable ffm boxes; launch.sh now installs it; mmgdino thread told to relaunch its runs. Boxes still loading at that moment get checked next watch.
- owlv2 TRT fp16: 424 ms GPU compute (vs 1826 ms PyTorch e2e); val -0.43..-0.50 pt (monitor); e2e + score.sh pending on box.

## 2026-11-17 12:35 EST — $55.7 credit-spent (~$43 project), burn $16.2/h; no stalls
- owlv2 TRT T4DONE → finisher spawned. owlv2 audit: REAL (train fit 0.693 vs val 0.557; capacity-limited).
- yoloe r2: frac50_d1 done; 3 China boxes never booted → relaunched US. Others running. llmdet/mmgdino/sam3/owlv2-mid/yolo26m/deimm r2 training. Audits running: smolvlm2, paligemma2, yoloe, florence2+qwen3vl.

## 2026-11-17 13:15 EST — ~$47 project spend, burn $14.6/h
- 6 r2 boxes FINISHED+idle (llmdet frac50_d0/frac25_d1/frac50_d1; mmgdino frac50_d1/frac25_d1/frac50_d0) → spawned llmdet + mmgdino finishers.
- Audits: owlv2 REAL, yoloe REAL, florence2 REAL (qwen3vl part still running on shared box); smolvlm2 + paligemma2 running.
- TRT: owlv2 done; sam3/llmdet/mmgdino/yoloe running. yolo26m/deimm E1 sweeps training; sam3/owlv2/llmdet/mmgdino mid training.

## 2026-11-17 14:20 EST — ~$54 project spend, burn $15/h
- sam3 mid + mmgdino mid FINISHED → finisher spawned. llmdet r2 complete. yolo26m: lead picked E1 winner lr0x2; seeds/1280/subsets launching. deimm sweep → seeds/1280 launching. paligemma2 user-approved train-fit check + 896 val-only retrain running.
- Audits: owlv2/yoloe/florence2/smolvlm2 REAL; qwen3vl running; paligemma2 provisional RECIPE (pending train-fit).
- TRT: owlv2 + yoloe done; sam3/llmdet/mmgdino running.

## 2026-11-17 ~16:00 EST — HANDOFF TO NEXT SESSION (lead context nearly full)
KEY FINDING: resolution explains most of the FM lead. YOLO26m @1280 seed1 test 0.768 (vs 0.716 @640); YOLOE/YOLO-World @1280 0.775/0.776; LLMDet (800x1333) 0.777-0.785; MM-GDINO 0.752. Equal-effort tuning barely moves baselines (YOLO26m lr2 0.711; DEIM-M 3 seeds ~0.700 vs published 0.686). FMs degrade more gracefully on weak data subsets (frac25_d1: YOLO26m 0.630 vs LLMDet 0.699 / MM-GDINO 0.699).
Done: all TRT (SAM 3 blocked; MM-GDINO slower w/o MSDA plugin — rerun with MultiscaleDeformableAttnPlugin_TRT is a cheap follow-up), all 6 audits (4 REAL; PaliGemma2 RECIPE 896 val-only run in flight; Qwen3-VL RECIPE: merger frozen — corrected-recipe run AWAITS USER APPROVAL ~$2.75).
Still running (watch cron finishes them): yolo26m e1_s1/e1_s2/1280_s0/1280_s2/frac50_d1, deimm 1280_s0/s1/s2 (HF push may fail — no outbound net), owlv2 mid, paligemma2 896.
User to-dos: approve/decline Qwen3-VL corrected recipe; rotate HF token (printed in a destroyed box's log); unlabelled comfy box 61049246 is not ours.
Next session: when runs land → extend report (round-2 tables: equal-effort, 640 vs 1280, data scaling, light/mid/full ladder, TRT table, audits, training budget, missing experiments), lead with the resolution-parity finding + 3-clip caveat, `pixi run finetune-report`, then open the PRs (plan above in this log).
- 16:30 yolo26m 1280_s2 test 0.772 (s1 0.768) — YOLO26m@1280 ≈ YOLOE/World@1280 (0.775/0.776), ~LLMDet (0.777). e1_s1 0.722.
- 17:00 deimm 1280_s0 test 0.789 (!) — DEIM-M@1280 ≥ every FM. yolo26m e1_s2 0.723, frac50_d1 0.684.
- 17:45 owlv2 mid test 0.509 (< peft 0.541; no gain). HF TOKEN ROTATED by user: old token (on running boxes) returns 401 → remaining box HF pushes will fail; finishers must push from the Mac using the fresh token: `zsh -ic 'printf %s "$HF_KEY"'` (session env is stale).
- 18:20 deimm 1280 3 seeds test 0.782 ± 0.011 (vs 0.700 @640); TRT T4 1280 18.2 ms. paligemma2 peft_896 VAL 0.447 (vs 0.293 @448; test not predicted — needs user OK). Remaining: yolo26m 1280_s0 only.
- 18:45 ALL ROUND-2 RUNS DONE. yolo26m 1280 3 seeds test 0.771 ± 0.002 (T4 TRT 20.2 ms). Watch cron stopped. Pending user: paligemma2 896 test predict (~$1), qwen3vl merger-unfrozen rerun (~$2.75). Then: report rewrite + PRs in a fresh session.

## 2026-11-17 ~19:00 EST — follow-ups (user-approved)
- Non-project ComfyUI box 61049246 destroyed at user request.
- Launched: paligemma2 peft_896 test predict; qwen3vl merger-unfrozen reruns (8B + 4B, test once); mmgdino TRT with MSDA plugin; sam3 TRT debug (time-boxed). Budget ~$12.
- 20:55 paligemma2 peft_896 TEST (once, user-approved): 0.4321 mAP@50:95 / 0.773 mAP@50 (448 peft test 0.278); valid re-predict reproduced 0.4465. Box 61153253 (A100 40GB) destroyed, ~$0.6. T4 latency at 896 is a follow-up.
- 21:01 sam3 TRT fixed: TRT 10.3 fp16 mis-computes ViT attn 5-D permute->proj GEMM on T4; export rewrite (--attn-out-3d). T4 fp16 432.1 ms GPU / 440.8 ms e2e (PyTorch 1137.5); val 0.7002 vs 0.7085 (-0.84 pt, high-IoU only). Box 61153702 destroyed, $0.40.
- 21:17 qwen3vl merger-unfrozen reruns DONE (test once each). peft_merger 8B ep4: val 0.554 / test 0.570 (old 0.548); peft_4b_merger 4B ep5: val 0.553 / test 0.588 (old 0.533). $2.72. HF private ffm-qwen3vl-{peft,peft-4b}-merger. Both boxes destroyed.
- ~03:00 mmgdino TRT MSDA plugin (MultiscaleDeformableAttnPlugin_TRT, TRT 10.3): fp16 GPU compute 143-161 ms (2 runs 12% apart) vs 594 GridSample, e2e 197 ms; val 0.6903 (-2.0 pt vs PT fp32 0.7103; fp32 norm/softmax 0.6846, plugin-fp32 build fails). Box 61153443 destroyed, ~$0.65. latency_trt_t4.json -> msda_plugin.

## 2026-11-18 ~23:00 EST — E5 LLMDet at 640 (long side 640 → 640x360, verified on box)
- peft_640 s0/s1/s2 test 0.696/0.697/0.693 = **0.695 ± 0.002** (val 0.681 ± 0.002) vs native 0.777 ± 0.008 (−8.2 pt). full_640 s0 test 0.696 (val 0.684) vs native 0.785. HF private ffm-llmdet-{peft_640_s0,s1,s2,full_640_s0}.
- T4 TRT fp16 @640 (peft_640_s0): 106.6 ms GPU / 112.8 ms e2e (native 334.8 / 344.4); TRT val 0.6747 (−0.75 pt vs PT). latency_trt_t4.json → e5_640.
- 5 boxes (4x A100 80GB + T4) destroyed, ~$3.2.
- 2026-11-19 ~04:25 UTC mmgdino E5 (640, long side 640 -> 640x360, padded 384x640; round-1 jitter collapses to fixed 640x360) DONE. peft_640 s0/s1/s2 val 0.567/0.578/0.584, test 0.569/0.568/0.586 -> test 0.574 ± 0.010 vs native 0.752 ± 0.008 (-17.8 pt; ball/number AP50 hit hardest). Test predicted once on box. HF private ffm-mmgdino-peft_640_s{0,1,2}.
- mmgdino E5 T4 TRT fp16 MSDA plugin, 1x3x360x640 unpadded: GPU 50.9 ms (3 runs 50.6-50.9) vs native 143-161; e2e 82.0 ms; val 0.5648 vs PT fp32 0.5681 (-0.3 pt). latency_trt_t4.json -> e5_640. Boxes 61365920/61365983/61366024/61371397 destroyed; E5 cost ~$1.24.
- 2026-11-19 ~05:48 UTC mmgdino E6 (640 + jitter restored: train short 302..403 = round-1 x 0.45, long cap 720; eval 640x360 as E5) launched: peft_640aug_s0/s1/s2 on A6000 61387339/61387395/61387459 (run_e6.sh on-box finisher). train_shapes (200 batches): 8 image sizes 537x302..716x403, 6-7 padded batch shapes 576x320..736x416.
- 2026-11-19 ~06:25 UTC llmdet E6 (640 + matched jitter: round-1 short 480..800/cap 1333 x r=640/1333 -> short 230..384, cap 640; eval 640x360 as E5). SHAPESTATS all seeds: 10 distinct train shapes, 230x409..360x640.
- peft_640aug s0/s1/s2 val 0.674/0.673/0.675, test 0.701/0.707/0.699 -> test **0.702 ± 0.004** vs E5 0.695 ± 0.002 (+0.7 pt; val -0.7 pt) vs native 0.777 ± 0.008 (-7.5 pt): the 640 drop is resolution, not lost jitter. HF private ffm-llmdet-peft_640aug_s{0,1,2}.
- Boxes 61387357/61387418/61387495 (A100 80GB) destroyed, ~$1.53.
- 2026-11-19 ~06:40 UTC mmgdino E6 DONE. peft_640aug s0/s1/s2 val 0.572/0.588/0.579, test 0.570/0.594/0.585 -> test 0.583 ± 0.012 vs E5 0.574 ± 0.010 (+0.9 pt, within seed noise) vs native 0.752 ± 0.008. The 640 drop is resolution, not lost jitter. Test predicted once on box; HF private ffm-mmgdino-peft_640aug_s{0,1,2}. Boxes 61387339/61387395/61387459 destroyed; ~$1.23.
- 2026-11-19 ~08:06 UTC paligemma2 peft_896 T4 latency (same protocol as 448: fp16, LoRA merged, greedy 320, 94x3x2, warmup 10): median 10,539 ms / p90 11,469 ms (runs 10,532/10,539) vs 448 9,925 / 11,432 (+6%). latency_t4_896.json. Box 61387276 destroyed, ~$0.48.
- 2026-11-24 ~08:05 UTC yolo26m matched recipe search (vs YOLOX-M) DONE. Sweep (seed 0, val): winner s800_lr1_mx50 0.7126 (E1 lr2 0.6941); mixup 0.5 drives it; s800_lr1_mx0/s800_lr4_mx0/s640_lr4_mx50 skipped (credit ran out), ep450 skipped. Final e1b (800->640) test 0.7290 ± 0.0015 (E1 0.7188); e1b_1280 (1600->1280) test 0.7839 ± 0.0068 (E2 0.7708). HF private ffm-yolo26m-yolo26m_e1b_*. All ffm-yolo26m boxes destroyed; ~$13-14.
- 2026-11-24 ~16:30 UTC YOLOX-M baseline DONE (docs/plans/yolox.md). Test mAP@50:95: published @640 0.6725 ± 0.0090 (imported taxonomy-ablation 5c seeds), E1 (sweep winner s800_lr4_mx50, lr x4) @640 0.6920 ± 0.0075, published x2 @1280 0.7499 ± 0.0050, E1 x2 @1280 0.7458 ± 0.0067; stage-A sweep 9/12 configs (3 train-640 configs skipped), 300-ep check skipped. T4 TRT fp16 (verified T4, anchor 5.20 vs 5.84 ref): 640 5.20 ms, 1280 16.83 ms (18.9 scaled). Spend $58.22. HF private ffm-yolox-{yolox_640,yolox_1280,yolox_e1,yolox_e1_1280}_s{0,1,2}. All ffm-yolox boxes destroyed.
