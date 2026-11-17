# DEIMv2: fine-tuning on merged5 (M and L)

## Model and sizes

DEIMv2 (Intellindust, upstream `f005f50`, Apache-2.0 code, DINOv3-derived weights under the
DINOv3 license) is a real-time DETR whose backbone is DINOv3 plus a small Spatial Tuning Adapter
(STA). It is the closest "foundation backbone + detector head" entry in the PRD table. DEIMv2 has
no zero-shot row in object-detection-eval: it is a closed-set COCO detector. The reference bar is
the conventional fine-tuned tier, where DEIM-M (the DEIMv2 predecessor) scores val 0.6946 / test 0.6863
on merged5 (YOLO26m test 0.7155, YOLOX-M 0.6718; object-detection-eval
`results/accuracy/reproduction_640_merged5.json`).

We ran two sizes:

- **DEIMv2-M**: distilled DINOv3 ViT-Tiny+ backbone, 18.24M params. Init
  `Intellindust/DEIMv2_DINOv3_M_COCO` @ `c5db2fc`. This is the size-matched comparison to DEIM-M /
  YOLO26m / YOLOX-M.
- **DEIMv2-L**: real DINOv3 ViT-S/16 (LVD-1689M pretraining), 32.13M params. Init
  `Intellindust/DEIMv2_DINOv3_L_COCO` @ `6ce90ce`. This is the smallest size whose backbone is an
  actual (not distilled) DINOv3. It asks whether the foundation backbone helps.

Both COCO checkpoints are HF safetensors, wrapped to upstream `.pth` with `models/deimv2/hf_to_pth.py`
and loaded with `train.py -t` (tuning load). The class heads and `denoising_class_embed` re-init to
5 classes. `decoder.up` / `decoder.reg_scale` are missing from the HF release and use their config init.
The backbone weights come from the COCO checkpoint (`weights_path: /nonexistent`). The gated Meta
DINOv3 file was never needed.

## Arms

| Arm | Trainable | Params trainable / total |
|---|---|---|
| M `peft` | ViT-Tiny+ frozen (upstream `DINOv3STAs.finetune: False`). The STA convs, projections, hybrid encoder, decoder and heads train | 8.57M / 18.24M (47%) |
| M `full` | everything; backbone group at lr 2.5e-5 (upstream M) | 18.24M / 18.24M |
| L `l_peft` | DINOv3 ViT-S/16 frozen (~21.3M). The STA, encoder, decoder and heads train | 10.85M / 32.13M (34%) |
| L `l_full` | everything; backbone group at lr 1.25e-5 (upstream L) | 32.13M / 32.13M |

"peft" here is the PRD's definition for DEIMv2 ("frozen backbone + DETR head"). No LoRA is used.
A frozen ViT-Tiny+ leaves about half the M model trainable, because the DETR head is large for this size.

## Recipe (all arms, seed 0)

- Upstream per-size recipe: AdamW, head lr 5e-4, wd 1e-4 (M) / 1.25e-4 (L), no wd on norm/bias,
  EMA, AMP, DEIM dense O2O + MAL loss, mosaic/mixup/copyblend, 640x640.
- Schedule compressed the same way as the published DEIM-M row, because 464 images give only about 29
  iters/epoch at bs16: bs16, warmup 50 iters, 120 epochs, flat-cosine flat to ep 64, aug policy
  `[4, 64, 108]` (mixup `[4, 64]`, copyblend `[4, 108]`), no-aug stage from ep 108, matcher change
  at 96. Upstream is bs32, warmup 2000, 68 ep (L) / 102 ep (M).
- `interaction_indexes` (which ViT blocks feed the STA) were picked on val, using the COCO checkpoint
  zero-shot on val (person to player, sports ball to ball). M: `[3,7,11]` beat the HF config's `[5,8,11]`.
  L: upstream `[5,8,11]` 0.1244 vs `[3,7,11]` 0.1038, so we kept `[5,8,11]`.
- Selection is by val only. Upstream evaluates val every epoch and keeps `best_stg1.pth` (best of
  epochs < 108) and `best_stg2.pth` (best of the no-aug stage, written only if it beats stage 1).
  We took the epoch with the max val mAP@50:95 in `log.txt` and used the file that holds it.
- Both arms of a size trained concurrently on one GPU: M on an RTX 4090, about 1.15 h; L on an RTX A6000, about 1.25 h.
- Test predicted once per arm with `models/deimv2/predict.py` (upstream deploy model +
  postprocessor, top-300 queries, real scores, no NMS) and scored locally with `common/score.sh`.
  Each val score matches upstream's in-training eval for the selected epoch to 4 decimals.

## Results (merged5 mAP@50:95, official scorer)

| Arm | Selected | Val | Test | Test AP50 | Test AP75 | Test ball AP50 |
|---|---|---|---|---|---|---|
| M `peft` | ep 103 (`best_stg1`) | 0.6820 | 0.6698 | 0.944 | 0.777 | 0.822 |
| M `full` | ep 104 (`best_stg1`) | 0.6884 | **0.7013** | 0.961 | 0.815 | 0.889 |
| L `l_peft` | ep 113 (`best_stg2`) | 0.6831 | 0.6679 | 0.931 | 0.768 | 0.755 |
| L `l_full` | ep 116 (`best_stg2`) | **0.7049** | 0.6945 | 0.955 | 0.790 | 0.871 |
| ref: DEIM-M (object-detection-eval) | | 0.6946 | 0.6863 | 0.942 | 0.788 | |
| ref: YOLO26m (object-detection-eval) | | 0.6866 | 0.7155 | | | |

How to read this, given 94 test images:

- **DEIMv2 lands in the existing fine-tuned top tier. It does not beat it.** M `full` test 0.701 and
  L `full` 0.695 sit with YOLO26m 0.716 / DEIM-M 0.686 / YOLOX-M 0.672.
  M `full` is +1.5 pt over DEIM-M and -1.4 pt under YOLO26m. In object-detection-eval those
  are a statistical tie at differences of about 1 pt on this test set.
- `full` beats `peft` at both sizes, on val (+0.6 pt M, +2.2 pt L) and on test (+3.2 / +2.7 pt).
  Freezing DINOv3 mostly costs ball AP (0.82 vs 0.89 for M, 0.76 vs 0.87 for L). Small, fast objects
  need the backbone to adapt.
- **L does not beat M on test.** Val would pick L `full` (0.705 vs 0.688). Test reverses it
  (0.695 vs 0.701). That is within noise in both directions. The real (larger) DINOv3 ViT-S backbone, about 1.8x the total params,
  buys no measurable accuracy here, and it costs latency (below).

## Latency (Tesla T4, vast.ai)

Better arm by val for each size: M `full`, L `l_full`. Raw numbers are in `results/deimv2/latency_t4.json`.

| Model | PyTorch fp16, end-to-end (`common/latency.py`) | TensorRT 10.3 fp16, GPU compute (`common/trt_time.py`) |
|---|---|---|
| DEIMv2-M `full` (18.2M) | 66.0 ms (p90 72.9) | **11.08 ms** (p99 11.41) |
| DEIMv2-L `l_full` (32.1M) | 70.6 ms (p90 79.4) | **13.16 ms** (p99 13.43) |
| ref: DEIM-M, same protocol and same pip TRT, vast T4 (`results/anchor_t4/deim.json`) | | 6.67 ms (published 6.61) |

- The TensorRT column is directly comparable to the published DEIM-M 6.61 ms. On the same protocol,
  DEIMv2-M is **1.66x slower than DEIM-M (+4.4 ms)** for +1.5 pt test mAP, which is inside noise.
  DEIMv2-L is 1.97x slower. On this dataset the DINOv3 backbone costs latency and buys no accuracy we can resolve.
- The PyTorch column is the cross-model `common/latency.py` protocol: batch 1, PIL in, merged5
  boxes out, including CPU preprocessing. It is dominated by host-side work (about 55 ms over the TRT compute time),
  which is why M and L differ by only 4.6 ms there.
- Caveat: the M engine was timed while the L engine was still compiling on the CPU. The GPU was idle
  during that compile. M's two same-config runs agree within 1.3%. L was timed on an otherwise idle box.
- The T4 engine builds took about 25 to 40 min each, CPU-bound in TRT's Myelin compile of the decoder subgraph.

## Cost

| Item | GPU | $/h | Hours | $ |
|---|---|---|---|---|
| M train (both arms + smoke) | RTX 4090 | 0.474 | 2.56 | 1.21 |
| L train (both arms + smoke) | RTX A6000 | 0.557 | 1.82 | 1.01 |
| T4 latency (M + L, PyTorch + TRT) | Tesla T4 | 0.223 | 1.22 | 0.27 |
| **Total** | | | | **2.49** |

Budget: $12. All three boxes are destroyed.

## Artifacts

- `results/deimv2/{peft,full,l_peft,l_full}/`: `valid.json`, `test.json`, `{valid,test}_metrics.json`,
  `meta.json`, `train.log` (last 20 kB of the stdout log), `epoch_log.jsonl` (upstream per-epoch val).
- `results/deimv2/latency_t4.json` (M and L, PyTorch + TensorRT).
- Private HF: `ortizeg/ffm-deimv2-{peft,full,l_peft,l_full}`. Each holds the selected `.pth` (EMA weights
  inside), the config yml, `log.txt`, and `UPSTREAM.txt`.
- Code: `models/deimv2/` (`configs/`, `hf_to_pth.py`, `predict.py`, `latency.py`, `setup_box*.sh`,
  `t4_run.sh`, `t4_run2.sh`, `t4_run3.sh`, `export_onnx_fixedrope.py`, `UPSTREAM.txt`).

## Deviations from the PRD

1. The `peft` arm is a frozen backbone, not LoRA. This follows the PRD's own row for DEIMv2.
2. The schedule is compressed (bs16, 120 ep, warmup 50) instead of upstream's (bs32, 68/102 ep,
   warmup 2000), the same way the published DEIM-M row was. Without it, warmup alone would span about 70 of our epochs.
3. `interaction_indexes` are a val-chosen hyperparameter (M changed to `[3,7,11]`; L kept upstream's).
4. Backbone weights come from the COCO DEIMv2 checkpoint, not the Meta DINOv3 file. This is the same
   network after COCO training, which is the intended init for fine-tuning.
5. PyTorch fp16 latency uses `torch.autocast(fp16)`, not `model.half()`. Upstream's DINOv3 RoPE
   keeps sin/cos in fp32, so a fully halved model fails in SDPA with a dtype mismatch.
6. ONNX export. M uses upstream `tools/deployment/export_onnx.py --check --simplify` with one change:
   the trace dummy batch is 1, not 32 (`export_onnx_b1.py`, generated by sed in `t4_run3.sh`). The
   batch-32 trace was OOM-killed on the T4 host. L uses `models/deimv2/export_onnx_fixedrope.py`, which
   is the same export plus one fix. The ViT-S RoPE's traced `max(H, W)` becomes an ONNX `If` with
   mismatched branch shapes, which TRT 10.3 rejects and onnxsim cannot fold. So the RoPE (sin, cos) is
   frozen to its eval value for the fixed 40x40 patch grid. This is numerically the same function at
   640x640. The engines are static 1x3x640x640, as in the DEIM-M anchor.

## Problems and fixes

- Upstream `requirements.txt` pulls transformers/calflops unpinned, which upgrades torch.
  `setup_box.sh` installs only what train/eval need and pins torch 2.5.1.
- The HF release lacks `decoder.up` / `decoder.reg_scale`. `predict.py` allows exactly those two
  missing keys and fails on anything else.
- torchvision warns about annotation id 0 in val. This only touches upstream's in-training eval. The
  official scorer is unaffected, and the two agree to 4 decimals.
- The L box's direct-IP SSH (71.241.245.11:41584) hung at finish time. The vast proxy
  (`ssh8.vast.ai:13520`) worked.
- Local backgrounded scoring died silently once. We rescored in the foreground and verified the
  metrics files exist.
- T4: the first run failed in two places, the `model.half()` RoPE dtype error and the batch-32 ONNX
  trace being killed. Fixed in `latency.py` (autocast) and the batch-1 trace.
- The un-simplified M ONNX sat in TRT's builder for more than 12 min at 100% CPU with the GPU idle,
  and we killed it. The simplified export took about 30 min, most of it in the Myelin compile of the
  decoder `ForeignNode`, which a VERBOSE build showed. The engine then built and timed normally. L
  needed the RoPE fix above to parse at all.
