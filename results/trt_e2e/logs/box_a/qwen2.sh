cd /workspace/ffm; T=/workspace/trt/qwen3vl; V=/workspace/vq/bin/python
mv $T/text.plan /workspace/trt/qwen_dynamic_text.plan; mv $T/out $T/out_dynamic
$V common/trt_gen.py $T/text/text.onnx $T/text.plan $(bash models/decoder_only_profiles.sh qwen 2090 3584) 2>&1 | grep "\[E\]\|built"
$V models/qwen3vl/trt/run_trt.py --ckpt /workspace/ckpt/qwen3vl --engines $T --out $T/out --mode val > $T/val.log 2>&1; tail -3 $T/val.log
echo ALLDONE
