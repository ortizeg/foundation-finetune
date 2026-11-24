# OWLv2 (full) TensorRT fp16 on T4: handoff

The thread was cut off mid-run. Box `ffm-owlv2-trt`, vast instance 61096023 (T4, $0.155/h), is STILL RUNNING:
`ssh -i ~/.ssh/id_rsa -p 37006 root@ssh1.vast.ai`. Log: /workspace/t4run.log. Outputs: /workspace/t4/.

Done:
- ONNX export (models/owlv2/trt/export_onnx.py): 1245 MB, opset 17, to-boxes graph. The in-graph decode matches owl.decode exactly (score diff 0).
- fp16 engine (TRT 10.3.0) built in 150 s. GPU compute (common/trt_time.py build+time_engine, 200 warmup + 1000 iters):
  run 1 median 423.15 / p99 478.26 ms; run 2 median 424.95 / p99 430.17 ms. Copied to results/owlv2/trt_time_fp16.json.
- cv2 pre-processing (models/owlv2/trt/fast_pre.py) vs the HF processor, checked locally on 3 val images:
  max |diff| 1e-4 (normalised units); 23-27 ms vs 157 ms on an M-series Mac.

Remaining (run_trt.py is still going; wait for RUNDONE / T4DONE in the log):
1. scp /workspace/t4/{valid_fp16_cv2pre.json,valid_fp16_hfpre.json,e2e_fp16.json} into results/owlv2/trt/.
2. common/score.sh results/owlv2/trt/valid_fp16_hfpre.json valid (and the cv2pre dump). Compare with the PyTorch val 0.6235 (full/meta.json).
   If the drop is > 0.5 pt: rerun on the box with
   `python3 models/owlv2/trt/run_trt.py --onnx /workspace/t4/owlv2.onnx --work /workspace/t4 --tag fp16n --fp32-norm --skip-hf-e2e`.
3. vastai destroy instance 61096023, then confirm with vastai show instances.
4. Write results/owlv2/latency_trt_t4.json and append "TensorRT fp16 on T4" to docs/plans/owlv2.md.
