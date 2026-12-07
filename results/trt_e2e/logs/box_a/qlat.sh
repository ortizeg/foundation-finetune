cd /workspace/ffm; T=/workspace/trt/qwen3vl
/workspace/vq/bin/python models/qwen3vl/trt/run_trt.py --ckpt /workspace/ckpt/qwen3vl --engines $T --out $T/out --mode latency > $T/latency.log 2>&1
tail -3 $T/latency.log
echo ALLDONE
