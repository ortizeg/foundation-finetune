# Round 2: equal-effort baselines, resolution parity, data scaling, middle light level

Requested 2026-11-17 after the overnight study. Same protocol as docs/PRD.md: merged5, val-only
selection, test predicted once per run, scored with common/score.sh, private HF, T4 latency
where noted. Results go in results/<slug>/<arm>/ like round 1.

## E1. Equal-effort baselines (YOLO26m, DEIM-M @640)
The fine-tuned foundation models got per-model selection: lr sweeps (OWLv2 5 runs, YOLOE peft
lr choice), reruns (MM-GDINO full, Qwen3-VL full), and 3 seeds on the headline light arms.
The published baselines got one run at the default recipe. Give them the same budget:
- a 4-config val sweep: lr ×{0.5, 1, 2} of the published recipe + one schedule variant
  (longer schedule / later mosaic close), selected on val mAP@50:95;
- 3 seeds (0, 1, 2) of the selected config, each predicted on test once.
Arms: `yolo26m_e1_s{0,1,2}`, `deimm_e1_s{0,1,2}`. The taxonomy-ablation merged5 seeds (default
recipe) are the "default recipe" reference.

## E2. Resolution parity (@1280)
YOLOE and YOLO-World gain ~4 pt at 1280. Retrain YOLO26m and DEIM-M at 1280 with the E1-selected
recipe, 3 seeds each (`yolo26m_1280_s*`, `deimm_1280_s*`), plus TensorRT fp16 T4 latency at 1280.

## E3. Data scaling (clip-grouped subsets)
`common/make_subsets.py` (built by vast/launch.sh at /workspace/data/subsets): 15 train clips;
`frac25` = 5 clips (30–35% of images), `frac50` = 8 clips (54–55%), two random draws each,
25% nested inside 50% within a draw. 100% = the existing runs. Val/test never subsampled.
Models (same recipe as their round-1 selected arm, seed 0, epochs scaled so total optimizer
steps are not cut below ~60% of the full run's): YOLO26m (E1 recipe @640), YOLOE full @640,
LLMDet peft, MM-GDINO peft. Arms: `<arm>_frac{25,50}_d{0,1}`.

## E4. Middle light level for the detectors
Light arm + the LAST stage of the image backbone trainable at a reduced lr; text encoder frozen.
- LLMDet, MM-GDINO: + Swin stage 4 (lr ×0.1). Arm `mid`.
- SAM 3: + last 8 of 32 ViT blocks (layer decay as upstream). Arm `mid`.
- OWLv2: + last 6 of 24 ViT layers (lr 5e-6). Arm `mid`.
- YOLOE @640: freeze backbone only; train neck + head. Arm `yoloe_mid_640`.
Record trainable/total params. One seed (0).

## Reporting
The report gets: an equal-effort table (baseline default vs E1 vs best foundation model, with
seed spreads and clustered CIs), a 640-vs-1280 table, a data-scaling plot/table (actual image
fraction on x, test mAP mean over draws on y, with both draws shown), and a light / mid / full
ladder per detector.

## E5: reverse resolution parity (grounding models at the baselines' 640) — added 2026-11-18

**Why.** E2 matched resolution in one direction only: the 640 px baselines were retrained at 1280. To support the claim that the grounding models' lead over the 640 px detectors came from resolution, those models also have to be run at the baselines' input size.

**Matched input.** The baselines letterbox to 640×640, so their long side is 640 and a 1920×1080 frame becomes about 640×360. The grounding models therefore train AND evaluate with **long side 640** (keep the aspect ratio, no upscaling of the short side; for 16:9 frames that is 640×360). Short side 640 would be about 1138×640, which is 3.2× the pixels and so not a match. Everything else is the round-1 recipe: same lr, epochs, LoRA/frozen config, early-stopping patience and prediction thresholds. Only the train and eval resize changes.

**Runs** (each on its own box, in parallel):
- LLMDet-large `peft_640` × seeds 0, 1, 2; LLMDet-large `full_640` × seed 0.
- MM-Grounding-DINO-B `peft_640` × seeds 0, 1, 2.

**Protocol.** Unchanged. Select the epoch on val only, predict test once, use a private HF repo, and write meta.json with the input size recorded. Also time the T4 TensorRT fp16 engine at the 640 input for one peft seed per model, reusing models/<slug>/trt (the MM-GDINO MSDA plugin path). That gives a latency for the same row.

**Report.** Add a "both directions" table to E2: per model, 640 vs native, test mean ± sd, clustered CI vs YOLO26m/DEIM-M at 640 and at 1280, and T4 ms.

## E6: E5 with matched augmentation (grounding models at 640, multi-scale jitter restored) — added 2026-11-19

**Why.** In E5 the 640 long-side cap sat below every round-1 train scale, so the multi-scale jitter collapsed to one fixed 640x360 and the 640 drop mixed resolution with lost augmentation. E6 restores the jitter at the 640 scale and isolates resolution.

**Rule.** Keep round 1's *relative* jitter. Rescale every round-1 train scale by r = (E5 eval long side) / (round-1 eval long side for a 1920x1080 frame) and use the result as the train scales. Eval stays a fixed long side of 640 (640x360), exactly as in E5. Train scales may exceed 640 only where round 1's exceeded its own eval scale. Keep everything else, including hflip and any crop, identical to E5/round 1. Log the actual set of train tensor shapes (min, max and count of distinct shapes over the first 200 batches) and record it in meta.json.

**Runs** (each on its own box, in parallel): LLMDet-large `peft_640aug` × seeds 0, 1, 2; MM-Grounding-DINO-B `peft_640aug` × seeds 0, 1, 2.

**Protocol.** Unchanged: select on val only, predict test once, push to a private HF repo, write meta.json. The engine input is unchanged from E5, so there is no new TRT timing; reuse the E5 640 latency.

**Report.** In §6, add E6 rows to the both-directions table, a clustered CI for E6 vs E5 (the augmentation effect), and E6 vs YOLO26m and DEIM-M at 640.

## Matched recipe search (vs YOLOX-M), YOLO26m — added 2026-11-24

YOLO26m got the YOLOX-M grid: train scale {640, 800→640} × lr {×1, ×2, ×4} × mixup {0, 0.5}. It ran seed 0, val
only; 7 arms were new, 2 were reused E1 arms, and 3 were skipped because the account ran out of credit. Winner:
800-train, lr ×1, mixup 0.5 (val 0.7126 vs E1 recipe 0.6941). Mixup drives the gain. The 450-ep variant was
skipped for time. Final 3 seeds, test predicted once each: `yolo26m_e1b_s*` (800→640) test **0.7290 ± 0.0015** vs E1
0.7188 ± 0.0065, and `yolo26m_e1b_1280_s*` (1600→1280) test **0.7839 ± 0.0068** vs E2 0.7708 ± 0.0024. The report's
equal-effort and 640-vs-1280 tables should use the e1b arms as the YOLO26m tuned baseline. Details, the full table and
costs are in docs/plans/yolo26m.md.

## YOLOX-M baseline (added 2026-11-23/24)

**Why.** YOLOX-M is the third conventional baseline of the published comparison (with YOLO26m and DEIM-M). It
gets the same E1/E2 treatment so every baseline has a 640 and a 1280 row. Details, sweep table and caveats are in
`docs/plans/yolox.md`.

**Arms** (merged5, val-only selection, test predicted once, private HF `ortizeg/ffm-yolox-<arm>`):
- `yolox_640_s{0,1,2}`: published recipe (fork `ortizeg/YOLOX` `feat/taxonomy-ablation`, train 800 ±5×32,
  select at 800, predict 640), **imported** from the taxonomy-ablation 5c seeds (old stack, not retrained).
- `yolox_1280_s{0,1,2}`: published recipe ×2 (train 1600 ±10×32 = 1280–1920, select at 1600, predict 1280).
- Stage-A sweep `sw_<cfg>` (seed 0, val only): train scale {800 ±5, 640 ±4} × lr {×1, ×2, ×4} × mixup {0.5, 0},
  selection at 640. 9 of 12 ran; the 3 skipped are all train-640 configs, the weaker half. Winner `s800_lr4_mx50`
  (lr ×4), val 0.670 vs 0.655 for the published recipe under the same 640 selection. The 300-ep check was skipped for time.
- `yolox_e1_s{0,1,2}` (winner @640) and `yolox_e1_1280_s{0,1,2}` (winner ×2 @1280).

**Result (test mAP@50:95, mean ± sd over 3 seeds).** Published @640 0.6725 ± 0.0090; E1 @640 0.6920 ± 0.0075;
published ×2 @1280 0.7499 ± 0.0050; E1 ×2 @1280 0.7458 ± 0.0067. YOLO26m E1 for reference: 0.7188 @640,
0.7708 @1280. The sweep gains +2.0 pt at 640 and nothing at 1280. YOLOX-M stays about 2–3 pt under YOLO26m at both sizes.

**Asymmetry to disclose.** YOLOX had a 12-config grid (9 run), versus a 4-config E1 sweep for YOLO26m and DEIM-M. All were selected on val only.
