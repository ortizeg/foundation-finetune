# MM-GDINO TensorRT handoff (in progress)

Box: vast instance 61095749 (label ffm-mmgdino-trt), `vast/instances/ffm-mmgdino-trt.env`.
DESTROY it when done: `vastai destroy instance 61095749`, then confirm with `vastai show instances`.

Done (pass 1, `models/mmgdino/trt/t4_run.sh`, GridSample deformable attention):
- ONNX export OK (patches in `trt/deploy.py`); PyTorch fp32 at engine input: val mAP 0.7103.
- TRT 10.3 fp16 GPU compute 602.9 / 593.5 ms median (p99 611.9 / 602.0). e2e median 648.4 ms.
- TRT fp16 val mAP 0.6999 (-1.04 pt vs same-input PyTorch). Files in `results/mmgdino/trt/`.
- Profile: 6 encoder GridSample blocks take about 54 ms each (Myelin lowers them to element gathers).

Pass 2 result: gather variant FAILED (val mAP 0.3705, e2e 706 ms; fp16 flat indices >2048 lose precision). Dropped.
Now running: mixed engine on the GridSample ONNX (`trt_eval.py ... --fp32-layers norm,softmax,reduce`, log /workspace/trt/run3.log).

Old note (pass 2, `trt/t4_run2.sh`, log /workspace/trt/run2.log): gather-based deformable attention
variant. fp16 and fp32-norm/softmax/reduce engines get valid dumps + e2e, then trt_time.

Remaining: scp /workspace/trt/{trt_gather_*_valid.json,e2e_gather_*.json,trt_time_gather_fp16.json,profile_*.json}
to results/mmgdino/trt/, score with `common/score.sh <dump> valid <metrics>`, write
results/mmgdino/latency_trt_t4.json and the doc section, then destroy the box.
