# SAM 3 (detection head): fine-tuning plan and status

**Status: done.** The HF gate opened; both arms trained concurrently on one A100 SXM4 80 GB
(vast 61041501) on 2026-11-17, were selected on val, predicted on test once, pushed to private
HF repos, and timed on a T4. Results, cost and latency are under "Results".

## Model and size

- `facebook/sam3`, file `sam3.pt`: the SAM 3 image detector. 838.2M parameters with the
  segmentation head off (we only score boxes): Perception Encoder ViT trunk 446.2M,
  PE text encoder 353.5M, vision neck 7.8M, fusion encoder 9.5M, DETR decoder 11.6M
  (200 queries + presence token), geometry encoder 8.5M, scoring head 1.2M.
- There is one size. SAM 3.1 (`facebook/sam3.1`, also gated) changes only the video
  tracker (Object Multiplex); the image detector is the same, so SAM 3 is the right
  checkpoint.
- **No zero-shot row exists in object-detection-eval** for SAM 3, so one was added here on val
  only (no test leak; val mAP@50:95 0.4791): text prompts = the five merged5 class names `player, ball, referee,
  rim, number` (same names the fine-tuning uses as its category text), score >= 0.01,
  top 300.
- Upstream: https://github.com/facebookresearch/sam3 at `eef6839` (2026-11-13), see
  `models/sam3/UPSTREAM`.

## Arms

| Arm | Frozen | Trainable | Trainable / total |
|---|---|---|---|
| `peft` | PE ViT trunk (`backbone.vision_backbone.trunk`) + PE text transformer (`backbone.language_backbone.encoder`) | vision neck convs, text resizer, fusion encoder, DETR decoder + presence head, dot-product scoring, geometry encoder | 38,510,901 / 838,210,869 (4.59%) |
| `full` | nothing | everything (upstream's full fine-tune, layer-wise lr decay 0.9 on the trunk) | 838,210,869 / 838,210,869 |

Counts are from building the model offline (`enable_segmentation=False`) and from the
trainer's own summary in the CPU smoke run. The neck and resizer are the interfaces
between the frozen encoders and the detector, analogous to the "fusion" layers the PRD
lets the open-vocab detectors train.

## Recipe

Upstream's own fine-tune recipe, `configs/roboflow_v100/roboflow_v100_full_ft_100_images.yaml`
(the RF100-VL few-shot fine-tune), copied to `models/sam3/configs/sam3_ffm.yaml` with
every change marked `FFM:`. Both arms use the identical config; only the freeze differs.

- Box-only losses (L1 5.0, GIoU 2.0, IA-BCE focal 20.0 + presence 20.0, one-to-many
  aux matcher weight 2.0), Hungarian matcher. 1008 px square, random resize 480-1008 +
  pad, normalise 0.5/0.5. AdamW, wd 0.1, grad clip 0.1, bf16 AMP.
- lr (upstream `lr_scale 0.1`): transformer/heads 8e-5, vision backbone 2.5e-5 (with layer
  decay 0.9), text backbone 5e-6; inverse-sqrt schedule, 20-step warmup and cooldown.
- FFM changes: all 464 train images (upstream: 100); batch 2 on one GPU (upstream: 1/GPU on
  2 GPUs, same effective batch); 20 epochs max (upstream's 20); val on merged5 `valid`
  every epoch (upstream validates on test every 10 epochs); seed 0; val
  `category_chunk_size` 5 and maxdets 300.
- Selection: `ffm_sam3.trainer.FFMTrainer` (subclass of upstream `Trainer`) reads the val
  COCO mAP@50:95 that upstream's evaluator writes after each val pass, saves `best.pt`
  (trainable tensors + buffers only) on improvement, early-stops after 5 val passes
  without improvement. Upstream's `save_best_meters` does not work for detection
  (`PredictionDumper` has no `is_better`), and its checkpoints include optimizer state.
- Prediction (`predict.py`, `ffm_sam3/infer.py`): mirrors upstream `Sam3Processor`
  (1008x1008 resize, score = sigmoid(logit) x sigmoid(presence), cxcywh -> xyxy in
  original pixels). The five prompts run as one 5-query batch on one image encoding;
  text features computed once. score >= 0.01, top 300 per image across classes, no NMS
  (one-to-one DETR). Confidence is the model's own score.

## Launch (as run)

```bash
cd foundation-finetune
vast/launch.sh ffm-sam3 'gpu_name=A100_SXM4 gpu_ram>=79 num_gpus=1' \
    pytorch/pytorch:2.7.1-cuda12.8-cudnn9-devel 150
source vast/instances/ffm-sam3.env; S="ssh -i $SSH_KEY -p $SSH_PORT root@$SSH_HOST"
$S 'bash /workspace/ffm/models/sam3/setup_box.sh'           # pinned clone + deps + sam3.pt
# zero-shot val baseline
$S 'cd /workspace/ffm && python models/sam3/predict.py --split valid --out /workspace/out/zeroshot/valid.json'
# smoke: 2 images, then a 1-epoch train run of each arm (check memory / it/s)
$S 'cd /workspace/ffm && python models/sam3/predict.py --split valid --limit 2 --out /workspace/out/smoke.json'
# arms (concurrently if both fit in 80 GB, else peft first)
$S 'cd /workspace/ffm && nohup bash models/sam3/train.sh peft 20 5 2 8 > /workspace/peft.log 2>&1 &'
$S 'cd /workspace/ffm && nohup bash models/sam3/train.sh full 20 5 2 8 > /workspace/full.log 2>&1 &'
# after selection: valid + test (once) per arm, push to private HF
$S 'cd /workspace/ffm && for a in peft full; do for s in valid test; do python models/sam3/predict.py --ckpt /workspace/runs/$a/checkpoints/best.pt --split $s --out /workspace/out/$a/$s.json; done; done'
$S 'cd /workspace/ffm && python models/sam3/push_hf.py --arm peft --ckpt /workspace/runs/peft/checkpoints/best.pt --extra /workspace/runs/peft/logs/ffm_selection.json /workspace/runs/peft/config_resolved.yaml'
# T4: vast/launch.sh ffm-sam3-t4 'gpu_name=Tesla_T4 num_gpus=1' pytorch/pytorch:2.7.1-cuda12.8-cudnn9-devel 60
#     setup_box.sh, fetch best.pt from HF, python models/sam3/latency.py --ckpt best.pt --arm <arm> --out latency_t4.json
```

Expected cost: A100 SXM4 80 GB is ~$1.07/h on vast. If both arms run concurrently in
about 2-3 h plus setup and predictions, ~$3.5-4.5; T4 ~$0.15/h for ~1 h. Well under $12.
Fallback if the A100 pool is empty: H100 SXM (~$2.4/h) for fewer hours, or L40S 48 GB
(~$0.67/h) running the arms sequentially.

## Problems found (and fixes)

1. **Upstream's trainer cannot train the image trunk at this commit.** Since the SAM 3.1
   release, `vitdet.Mlp.forward` always calls `perflib.fused.addmm_act`, which raises
   `ValueError: Expected grad to be disabled` whenever autograd is on, and hard-codes a
   bf16 GEMM. `ffm_sam3.build.patch_vit_mlp` replaces it: plain `act(fc1(x))` with
   grad on, the fused kernel with grad off, in bf16 where supported else fp16 (a T4 has
   no bf16 GEMM). Applied in both training and prediction.
2. Undeclared dependencies: `psutil`, `einops`, `pycocotools`; `pkg_resources` is gone in
   setuptools >= 81. `setup_box.sh` installs them.
3. macOS is case-insensitive, so the brief's `models/sam3/UPSTREAM` file and
   `models/sam3/upstream/` clone collide. The local clone lives outside the repo; the box
   clones into `/workspace/sam3`.
4. Upstream uses a triton focal loss and triton EDT (CUDA only); the CPU smoke run shims
   them (scratch-only shim, not in the repo).

## Offline validation

All on the Mac, CPU, random weights (no checkpoint), scratch-only shims for triton and
upstream's hard-coded `device="cuda"`:

- **Train step**: the real `sam3_ffm.yaml` (2 train images, batch 2, peft freeze) through
  upstream's `train.py` + `FFMTrainer`: config composes, data loads from merged5 COCO,
  model builds (trainer summary: 838M total / 38.5M trainable), forward, loss, backward
  and optimizer step complete. It then failed only in upstream's CUDA memory meter (no
  CUDA on a Mac), after the step.
- **Val pass** (`mode: val`, 2 val images): upstream evaluator writes
  `Meters_train/val_roboflow100/detection/coco_eval_bbox_AP`, the key `FFMTrainer`
  selects on.
- **Selection logic**: `FFMTrainer.run_val` unit-tested with a fake val sequence: saves
  `best.pt` (trainable tensors + buffers) on improvement, early-stops after `patience`
  bad passes, skips the trailing re-validation.
- **Prediction**: `Sam3BoxPredictor` (batched 5-prompt forward) on one val image -> 300
  boxes; the dump (all 96 images present) passes `common/score.sh valid` (0.0 mAP, as
  expected with random weights). So the dump format and coverage are right.

Not testable offline: real-weight accuracy, GPU memory, it/s.

## Gate checks (history)

- 00:18, 00:27 EST: 403 (`facebook/sam3/resolve/main/config.json`).
- 5-minute poll 00:40-02:35 EST: 403 throughout. 02:35 and 02:47: 403 for both
  `facebook/sam3` and `facebook/sam3.1`. Gave up at 2.5 h as instructed.
- The license was then accepted on the Hub and the run went ahead (box rented 03:12 EST).

## Results

Scored locally with `common/score.sh` (the published-row scorer). Selection is on val only;
test was predicted exactly once per arm, after selection.

| Row | Selected epoch (1-based) | Val mAP@50:95 | Val mAP@50 | Test mAP@50:95 | Test mAP@50 |
|---|---|---|---|---|---|
| zero-shot (`sam3.pt`, 5 class-name prompts) | - | 0.4791 | 0.7309 | not run | not run |
| `peft` (38.5M trainable, 4.59%) | 7 of 12 (early stop) | 0.6681 | 0.9515 | 0.7020 | 0.9282 |
| `full` (838.2M trainable) | 15 of 20 | **0.7085** | **0.9714** | **0.7367** | **0.9631** |

- Fine-tuning lifts val mAP@50:95 by +0.19 (peft) and +0.23 (full) over zero-shot. The
  biggest zero-shot gaps were `ball` and `rim` AP50 (0.55 / 0.51), which reach 0.93 / 1.00 (full, val).
- `full` beats `peft` by +0.040 val / +0.035 test. 94 test images: treat small gaps between this
  row and other models with care.
- Upstream's evaluator (monitoring) gave best val 0.6673 (peft) / 0.7063 (full); the harness
  scorer gives 0.6681 / 0.7085, within the expected ~0.01.
- Val per epoch: `results/sam3/<arm>/ffm_selection.json`. peft peaked at epoch 7 and
  early-stopped after epoch 12; full kept improving to epoch 15 and ran the full 20.
- Checkpoints: private `ortizeg/ffm-sam3-peft` (`best.pt` 164 MB, trainable tensors only) and
  `ortizeg/ffm-sam3-full` (`best.pt` 3.36 GB, fp32). `load_finetuned` overlays `best.pt` on
  the base `sam3.pt`. Must stay private (derived from gated Meta weights).

### T4 latency

`results/sam3/latency_t4.json` (`common/latency.py` protocol: batch 1, 10 warm-up images,
3 passes over the 94 test images, PIL RGB in -> merged5 boxes out). Tesla T4, native PyTorch
2.7.1, fp32 weights under **fp16 autocast** (the T4 has no bf16; `patch_vit_mlp` uses fp16 for
the fused ViT MLP kernel), 1008x1008, five prompts batched on one image encoding, text features
cached. **Median 1137.5 ms, p90 1141.8 ms** per image (`full` arm; peft has the identical
graph). ~1.7 GB of fp16 weights fits the 16 GB T4: no quantization. SAM 3 is roughly a
1 frame/s model on a T4: the 446M-param ViT at 1008 px dominates.

## Cost

| Item | Hours | $/h | $ |
|---|---|---|---|
| A100 SXM4 80 GB (setup, zero-shot val, both arms concurrently, predict, HF push) | 2.11 | 1.26 | 2.66 |
| T4 (setup, latency) | 0.31 | 0.28 | 0.09 |
| **Total** | | | **2.75** |

Per-arm wall-clock (shared GPU): peft 1.05 h, full 1.90 h (in `meta.json`).

## Deviations from the PRD

- Both arms trained concurrently on one A100 (each step ~2x slower, same total box time).
- No separate smoke train run: the first steps, memory (~22 GB full, ~31 GB both) and
  epoch-1 val pass of the real `full` run served as the smoke test before `peft` started.
  The 2-image predict smoke + `score.sh` check was done offline (CPU) and with the zero-shot val dump.
- Zero-shot reference is val only (no zero-shot test predicted), per plan.
- T4 latency timed for the `full` arm only (the better arm by val). Both arms have the same
  architecture and the same inference graph (peft only differs in which weights were trained),
  so peft latency is the same.
- Upstream's `patch_vit_mlp` workaround (Problem 1) is part of every train, predict and latency run.

## Round 2 (E4 `mid`)

Ran on vast 61098062 (A100 SXM4 80 GB, $1.21/h), rented 16:44 UTC and destroyed ~18:18 UTC
once the artifacts were copied back. The on-box finisher `models/sam3/run_mid.sh` trained,
predicted valid and test once, and pushed to private HF `ortizeg/ffm-sam3-mid`.

- Arm `mid`: the `peft` freeze, plus the last 8 of the 32 PE ViT trunk blocks (`blocks.24`-`31`)
  trainable at upstream's vision lr 2.5e-5 with its layer-wise decay 0.9 (config unchanged).
  The text encoder stays frozen. **149,771,573 / 838,210,869 trainable (17.87%)**. Same config,
  seed 0, full train set (464 images), 20 epochs max, patience 5.
- Code change: `ffm_sam3/build.py` (`mid` freeze). Nothing else changed.
- Training ran all 20 epochs (it did not early-stop) and selected epoch 17 (upstream evaluator
  val 0.6912). That is 4,640 optimizer steps, with val still rising slowly at the cap.
- Cost: 1.57 box-hours, about $1.90 (including setup and prediction).

| Arm | Trainable | val mAP@50:95 | test mAP@50:95 |
|---|---|---|---|
| peft | 4.6% | 0.6681 | 0.7020 |
| **mid** | 17.9% | **0.6954** | **0.7068** |
| full | 100% | 0.7085 | 0.7367 |

On val, `mid` lands between peft and full. On test it gains only +0.005 over peft and stays
0.030 below full. These are single seeds on 94 test images, so the ordering is not CI-tested.
Files: `results/sam3/mid/` (dumps, metrics, `meta.json`, `ffm_selection.json`, `train.log`).

## TensorRT fp16 on T4

**Blocked: no valid TensorRT number.** The engine builds and runs, but its outputs are wrong
(val mAP@50:95 **0.000** vs PyTorch **0.7085**), so the PyTorch fp16 1137.5 ms above stays the
SAM 3 T4 number. Details: `results/sam3/latency_trt_t4.json`, logs in `results/sam3/trt/logs/`,
scripts in `models/sam3/trt/`. One verified T4 (vast 61095990, $0.165/h, 1.95 h, **$0.32**), destroyed.

What was built (`export_onnx.py` -> `fold_if.py` -> `trt_run.py`):

- ONNX opset 17, static `images` [1, 3, 1008, 1008] (pre-resized and normalised outside) ->
  `scores`/`labels`/`boxes` [300]: ViT-L trunk + neck, geometry encoder (CLS token only), fusion
  encoder, decoder + presence token, dot-product scoring, box head, sigmoid x presence, cxcywh->xyxy,
  top-300 over the 5 x 200 (class, query) pairs. The five class-text features from the fine-tuned
  text encoder are baked in as constants; the text encoder is not in the graph. Score filter and
  x (W, H, W, H) on the host.
- Export rewrites, each checked against upstream `forward_grounding` in fp32 (max |d score| 2.6e-5
  over all 1000 pairs): plain MLP instead of `patch_vit_mlp`'s fused kernel, upstream's real-valued
  RoPE (ONNX has no complex dtype), geometry encoder reduced to its no-prompt CLS path (drops
  empty `roi_align` and zero-length concats).
- TRT 10.3 rejected 22 `If` nodes (`squeeze(dim)` guards, and two in the trunk) and onnxsim crashed on
  the graph, so `fold_if.py` evaluates each condition once with ONNX Runtime and inlines the branch
  that is taken. ONNX Runtime on the folded graph reproduces PyTorch (same top-10, same 24 boxes
  >= 0.25 on the probe image). So the ONNX is correct, and TensorRT is what goes wrong.

Diagnosis: on the probe image TRT fp16 gives a top score of 0.004 vs 0.955, with no NaN. This is not overflow, because
ViT block 0 output is already off by 42% relative while max |x| is only 18.7. It depends on fusion: marking 11
tensors inside block 0 (RoPE output, softmax, proj, ...) as extra engine outputs makes block 0
correct (rel err 7e-3), so a fused TRT/Myelin kernel in the ViT block is wrong. None of these fixed it:
LayerNorm/Softmax pinned to fp32, TensorRT 10.16.1, or attention exported as explicit
matmul-softmax-matmul. An fp32 engine would not build ("no implementation for ForeignNode").
The engine's (invalid) speed was 722 ms GPU compute and 744 ms end to end. That is an
order-of-magnitude hint only, not a result.

To unblock: name the mis-fused layer with polygraphy (`--trt-outputs mark all` / `debug reduce`)
and break that fusion, or fix the export segfault of the strided-slice-free RoPE rewrite
(`--rope-matmul`, written but untested), or try the dynamo exporter, or split the trunk and the head
into two engines.

### Round 2 (2026-11-18): fixed

**TensorRT 10.3 fp16, T4: 432.1 ms GPU compute (p99 436.6), 440.8 ms end to end (p90 443.3).**
Runs: 423.5 / 432.1 ms GPU compute, 439.5 / 440.8 ms e2e. That is 2.6x faster than PyTorch fp16
(1137.5 ms). Val mAP@50:95 is **0.7002** vs PyTorch **0.7085** (**-0.84 pt**). One verified T4 (vast 61153702,
$0.284/h, 1.42 h, **$0.40**), destroyed.

Root cause: TensorRT fp16 on sm75 computes the ViT attention output projection wrongly when
upstream's 5-D shuffle `x.view(B, nH, H, W, d).permute(0, 2, 3, 1, 4).reshape(B, H, W, C)`
feeds the `proj` GEMM. To find it, `cut_compare.py` builds the sub-graph `images -> T` alone for
each cut tensor T, so that fusion is not perturbed, and compares it with ORT fp32. The first
diverging tensor is `/trunk/blocks.0/attn/proj/MatMul_output_0` (rel err 0.86, spread over every
window, position and channel). Its input `attn/Reshape_10` is correct, and so are q, k, QK^T,
softmax and attn@V, so the fused MHA is not the culprit. The same sub-graph is exact as an fp32
engine (1.5e-6). In fp16 it stays wrong at builder optimisation levels 0-3, with every
`blocks.0/attn` layer pinned to fp32, and with the proj MatMul itself pinned to fp32.

Fix: `export_onnx.py --attn-out-3d` writes the attention output as
`o.transpose(1, 2).reshape(B, L, C)` -> proj -> `view(B, H, W, C)`. This is the same function with a
4-D transpose. There are no extra engine outputs, and no layers are pinned. An alternative also
works: keep the old ONNX and mark the 35 `attn/Reshape_10` tensors as extra fp16 outputs
(`trt_run.py --mark`). That gives 437.5 ms and val 0.7006.

Accuracy: AP50 is unchanged (0.9712 vs 0.9714, per class equal to 3 decimals). The 0.84 pt is
lost at high IoU (mAP75 0.797 vs 0.813), so it is box precision. Pinning the 199 LayerNorm/Softmax
layers to fp32 does not recover it (0.7010, 424.4 ms). That is above the brief's 0.5 pt line, and
its source is not separated yet, for two reasons. First, the PyTorch reference dump is bf16. Second,
the fp32 export rewrites already move boxes by up to 1.2 px at 1008 (round-1 check). The fp32
ORT-CUDA check does not fit in the T4's 15 GB (it OOMs on a 4.3 GB encoder self-attention softmax).
The fp32 ORT-CPU valid dump (`ort_dump.py`) was killed unfinished at the time box. Running that
dump would show whether the 0.84 pt is fp16 or export.
Files: `results/sam3/latency_trt_t4.json` (`round2`), `results/sam3/trt/r2/`, `results/sam3/trt/logs/r2_*.log`.
