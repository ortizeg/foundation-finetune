# Plan: TensorRT latency for the generative VLMs, end to end for every row

Approved 2026-11-29, run the same day and night. Closes the "not timed" gap in
FOUNDATION_FINETUNE.md section 9. Results: `results/trt_e2e/summary.json`
(`python3 common/collect_trt_e2e.py`).

## Why not TensorRT-LLM

Checked from docs and source on 2026-11-29, nothing run: T4 (SM75) is in the
support matrix through v0.14.0 and gone from v0.15.0; default builds from v0.16
start at SM80. Qwen3-VL arrives long after that. Florence-2 and PaliGemma 2
support requests were closed unmerged, and no SmolVLM support was found. A port
to an old release would also use a different TensorRT than every other row.

## Method

Same runtime as the detectors: TensorRT 10.3.0 pip wheel, fp16, batch 1, T4.

- Per VLM: a vision engine and a text engine (Florence-2: DaViT + BART encoder,
  and a decoder step). The KV cache is device memory held by the caller; the
  greedy loop runs in Python.
- Same weights, input size, prompt, generation rules, parsing and conf 0.25 as
  the PyTorch latency rows.
- Detectors: the object-detection-eval detector classes with the ONNX Runtime
  session swapped for a TensorRT engine (`common/det_e2e.py`); the foundation
  detectors use their `models/<slug>/trt/` code.

## Acceptance, per engine

1. Dump `valid` with the TensorRT path and score it with `common/score.sh`
   (test is not touched). Flag losses over 0.5 pt.
2. Closed-set baselines without a TensorRT val dump: compare boxes with ONNX
   Runtime on 20 val images (same class, IoU > 0.9).
3. A latency is only quoted if the engine passes its check.

Timing: `common/latency.py` (PIL in, merged5 boxes out, 94 test images, warmup
10, two same-config runs). 3 passes; 1 pass for rows that take seconds.

## Outcome

- All rows in the summary have two runs within 10%.
- Val loss over 0.5 pt: LLMDet native (-1.3) and @640 (-1.0), MM-Grounding-DINO
  native (-1.5), SAM 3 (-0.7), OWLv2 (-0.6), YOLOE-26x @1280 (-0.7). All others
  are within 0.5 pt of PyTorch.
- Not timed: RTMDet-M (TensorRT cannot build its TopK, K > 3840) and DEIMv2-L
  (below).

### DEIMv2: the earlier fp16 engines are not trustworthy

The earlier DEIMv2 GPU-compute numbers (M 11.08 ms, L 13.16 ms) came from
engines whose outputs were never scored. fp16 rebuilds of the same exports score
**0.217 (M)** and **0.000 (L)** on val against 0.688 and 0.705 in PyTorch.

- M with norm / ReduceMean / Pow layers in fp32: 0.687, accepted. 9.44 ms GPU
  compute, 22.8 ms end to end.
- L: norm layers in fp32, 0.000; the whole backbone plus norm layers in fp32
  (882 layers), 0.000. ONNX Runtime on the same ONNX scores 0.705, so the export
  is right and TensorRT is not. Not timed. Evidence in
  `results/trt_e2e/logs/deimv2_l_failed/`.

## Deviations from the plan as approved

- PaliGemma 2 448 uses two fixed-shape profiles (prefill, decode). At 896 that
  build returned NaN (val 0.047; pinning Softmax did not help), so 896 uses a
  flexible-shape engine. It is slower end to end (11.2 s) than PyTorch (10.5 s).
- Qwen3-VL's two-profile build ran out of GPU memory; flexible-shape engine.
- Two hosts, not one: PaliGemma 2 and SmolVLM2 ran on a second T4 (host B).
- CPU setting: the main host exposes 32 CPUs under a 10.24-core quota, and
  unpinned fast rows were throttled (p90 spikes; DEIM-M 39 ms unpinned, 34 ms
  pinned). Fast rows were re-timed under `taskset -c 0-9`. LLMDet native, MM-G-DINO
  native, SAM 3, OWLv2 and the VLMs ran unpinned; at 640 pinning moved LLMDet
  and MM-G-DINO by under 2%.
- YOLO26m @1280 was first exported with Ultralytics 8.4.163, which emitted raw
  one-to-many outputs; re-exported with the training version (8.4.21) and checked
  (val 0.763 vs 0.761).
- Same-host GPU compute for the two 640 grounding engines is lower than the
  earlier hosts recorded (MM-G-DINO 28.4 vs 50.9 ms, LLMDet 80.7 vs 106.6 ms).
  The cause was not isolated.
- The published-ONNX anchor re-time was not repeated.
- A Python greedy loop is not an optimised LLM server.

## Boxes and cost

vast.ai T4, label `ffm-trtvlm-*`, all destroyed. Host A: $0.203/h for about
12.5 h (about $2.5). Host B: $0.186/h for 5.3 h (about $1.0). Total about $3.6,
not counting failed rentals.

Box-side runner scripts: `common/trt_e2e_box/` (as run, including reruns).

## Addendum 2026-12-07: stage breakdown on Google T4s

Closed-set detectors only. `common/det_e2e.py` now splits each image's time into
pre-processing, engine (host-to-device copy, execution, copy back), post-processing and
other (RGB to BGR, Python). Raw files: `results/trt_e2e_gcp/vm*/`; summary and figure:
`results/trt_e2e_gcp/summary.json`, `stages.png` (`python3 common/collect_gcp_stages.py`,
then `common/plot_gcp_stages.py`).

- **Machines:** six dedicated on-demand GCP VMs, n1-standard-8 + 1 T4, 8 vCPU, no cgroup
  throttling, one detector shard each (`common/trt_e2e_gcp/`). us-east1 was out of T4s, so
  the zones are us-central1 (a, b, c, f), us-west1-b and us-west4-a. CPU clock differs:
  2.3 GHz on four VMs, 2.2 GHz (vm3) and 2.0 GHz (vm4).
- **Noise floor:** YOLO26m @640 ran on every VM first: 14.6 to 16.3 ms, a 12% spread
  (mean 15.5). Rows on different VMs that differ by less than that are not resolved.
- **New rows:** YOLOX-M, DAMO-YOLO-M and RTMDet-M with EfficientNMS_TRT grafted by
  `scripts/graft_efficientnms.py` (NMS on the GPU); DEIM-M and RT-DETRv2-M with
  `cv2.resize` in place of PIL's antialiased resize. RTMDet-M is timed for the first time
  (23.9 ms; the graft removes its oversized TopK).
- **Checks:** every engine was compared with ONNX Runtime on 20 val images. Stock and
  grafted engines match (612/618 to 435/435 boxes at IoU 0.9; plugin NMS keeps a few more
  boxes than numpy NMS). The cv2-resize rows change the input on purpose and match worse
  (DEIM-M 372/452, RT-DETRv2-M 480/657); their accuracy was not scored.
- **Not done:** the foundation detectors (YOLOE, YOLO-World, MM-Grounding-DINO, LLMDet,
  OWLv2, SAM 3, DEIMv2) and the VLMs have no stage split yet; their ONNX files and
  per-model environments are gone with the vast boxes and would need re-exporting.
  Absolute times on GCP are higher than the vast numbers (YOLO26m 15.5 ms against 12.2 ms),
  so the two tables must not be mixed row by row.
- **Bug found and fixed on the way:** the first grafted DAMO-YOLO run decoded boxes with the
  wrong scale (0 of 618 matched); fixed in `NmsOutputs` and re-run before use.
- **Cost:** six VMs at about $0.73/h for roughly 1.5 h of wall time each, about $6 in all
  (failed first attempts, venv and install fixes included); VMs deleted, the scratch bundle
  in the bucket removed.

### Same-environment rerun (2026-12-07)

The first six-VM run landed two shards on slower CPUs (vm3 us-west1-b 2.2 GHz, vm4
us-west4-a 2.0 GHz; us-east1 had no T4s). Their four rows (DEIM-M @1280 cv2 resize, DEIM-M
e1_lr2, DEIM-M @640, YOLOX-M @640 GPU NMS) were re-timed on two more n1-standard-8 + T4 VMs
in us-central1-a/b (2.3 GHz). The old files are kept in
`results/trt_e2e_gcp/excluded_other_cpu/` and are not in the summary. Every row in
`summary.json` now comes from a 2.3 GHz us-central1 VM (vm0, 1, 2, 5, 6, 7); the anchor
(YOLO26m @640) ran on all six. Extra cost about $1.

## Addendum 2026-12-08: foundation and VLM rows re-timed on Google T4s

Same environment as the closed-set detectors (n1-standard-8 + 1 T4, us-central1, 2.3 GHz, TensorRT 10.3 fp16, the
`common/latency.py` protocol). Raw files: `results/trt_e2e_gcp_found/<row>/` (each with a `NOTES.txt`); runners in
`common/trt_found_gcp/`. Stage splits use the CUDA-event hook in `common/trt_stages.py` (engine_gpu against host, two
way; the detectors use the three-way pre/engine/post split, so the two are not the same definition).

| Row | Google T4 ms | vast TRT ms | Val vs PyTorch |
|---|---|---|---|
| LLMDet native | 423.4 | 334 | -1.3 pt |
| LLMDet @640 | 101.6 | 85.5 | -0.7 pt |
| YOLOE-26x @640 | 20.0 | 17.1 | 0 |
| YOLOE-26x @1280 | 65.1 | 54.8 | -0.6 pt |
| YOLO-World full / peft | 80.6 / 80.8 | 68.5 / 67.2 | -0.3 / -0.2 pt |
| YOLO26m @1280 | 33.3 | 27.9 | +0.3 pt |
| MM-Grounding-DINO native / @640 | 174.1 / 44.8 | 145.5 / 39.6 | native -2.2 pt (vast -1.5), flagged; @640 -0.3 pt |
| OWLv2 | 454.8 | 385.1 | -0.7 pt (vast -0.6); cv2 pre-processing, the HF processor variant is 850.6 ms |
| SAM 3 | 605.6 | 485.5 | -0.9 pt (vast -0.7) |
| DEIMv2-M | 27.8 | 22.8 | -0.2 pt (0.686 vs 0.688); norm layers pinned to fp32 |
| Florence-2 | 773.6 | 654.8 | -0.19 pt |
| PaliGemma 2 448 | 4299.8 | 4078.5 | +0.49 pt |
| PaliGemma 2 896 | 9049.7 | 11218 | +0.22 pt |
| SmolVLM2 | 17122.7 | 15925 | ~0 under both |
| Qwen3-VL | 47942 | 44709 | +0.23 pt |

- **Speed:** GPU-bound rows run 5 to 27% slower than on vast. The Google T4 sat at 600 to 1215 MHz under its 70 W cap;
  the cause was not confirmed. PaliGemma 2 896 is the exception (faster), but its engine limits differ from the vast build.
- **Failed engine kept as evidence:** `paligemma2_896_fixedshape_FAILED/` (val 0.036 against 0.4465). A latency is only
  quoted when the engine passes its val check; the driver's own check did not test accuracy, so every row was scored by hand.
- **Host RAM:** the 30 GB VMs killed the PaliGemma 2 448 text-engine build and Qwen3-VL's two-profile build. A 64 GB
  swapfile fixed the first; Qwen3-VL stayed on the flexible-shape engine.
- **Cost:** about $5 (LLMDet/YOLOE group) + $1.5 (MM-G-DINO/OWLv2/SAM 3/DEIMv2 group) + $3.6 (Qwen3-VL) + about $9 for
  the VLM VMs, including about $8 for `ffm-fgcp-3` sitting idle for 11 hours after its agent stalled. All VMs, disks and the
  snapshot and bucket bundle are deleted.
