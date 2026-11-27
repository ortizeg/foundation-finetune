#!/usr/bin/env bash
cd "/Users/ortizeg/1Projects/⛹️‍♂️ Next Play/code/foundation-finetune"
SET=nondeterministic,no_empty_cache,simota_batch,cls_cost_algebra,ema_foreach,fused_optim,sppf,focus_conv,channels_last,uint8_transport,skip_noop_resize,hsv_lut,int_mixup,class_map
Q='gpu_name=RTX_4090 num_gpus=1 cpu_cores_effective>=16 cuda_max_good>=12.4 cpu_arch=amd64 machine_id!=140968 machine_id!=137888 inet_down>=500'
for C in "998 0.998" "999 0.999"; do set -- $C; TAG=$1; DEC=$2
for S in 0 1 2; do
  YOLOX_SRC=/private/tmp/claude-501/-Users-ortizeg-1Projects-------Next-Play-code-object-detection-eval/777b4ba8-776f-4088-9c18-1a79ecaef6ed/scratchpad/yolox_perf_src3.tgz PREDICT_TEST=1 EXPORT=0 PUSH=0 models/yolox/launch_arm.sh ema${TAG}_e1_s$S $S 640 "$Q" input_size 800,800 test_size 640,640 multiscale_range 5 basic_lr_per_img 2.5e-05 mixup_prob 0.5 ema_decay $DEC ema_tau 200 perf $SET > /private/tmp/claude-501/-Users-ortizeg-1Projects-------Next-Play-code-object-detection-eval/777b4ba8-776f-4088-9c18-1a79ecaef6ed/scratchpad/launch_ema${TAG}_s$S.log 2>&1 &
  sleep 20
done; done
wait
grep -h STARTED /private/tmp/claude-501/-Users-ortizeg-1Projects-------Next-Play-code-object-detection-eval/777b4ba8-776f-4088-9c18-1a79ecaef6ed/scratchpad/launch_ema*_s*.log
