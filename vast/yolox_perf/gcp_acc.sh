#!/usr/bin/env bash
# Local: one GCP A100 spot box = one seed of the 4 accuracy arms (ref, full, full+reuse, full@B32), chained.
#   gcp_acc.sh <seed> <zone>
set -euo pipefail
SEED=$1; ZONE=$2; L=ffm-yoloxacc-s$SEED
FF="/Users/ortizeg/1Projects/⛹️‍♂️ Next Play/code/foundation-finetune"
S=/private/tmp/claude-501/-Users-ortizeg-1Projects-------Next-Play-code-object-detection-eval/777b4ba8-776f-4088-9c18-1a79ecaef6ed/scratchpad
"$FF/vast/gcp_launch.sh" $L $ZONE
source "$FF/vast/instances/$L.env"
SSH=(ssh -i "$SSH_KEY" -o StrictHostKeyChecking=no -o UserKnownHostsFile=/dev/null -o ServerAliveInterval=30 root@$SSH_HOST)
"${SSH[@]}" "cat > /workspace/yolox_src.tgz" < $S/yolox_src.tgz
E1="input_size 800,800 test_size 640,640 multiscale_range 5 basic_lr_per_img 2.5e-05 mixup_prob 0.5"
V=nondeterministic,no_empty_cache,simota_batch,cls_cost_algebra,ema_foreach,fused_optim,sppf,focus_conv,channels_last,uint8_transport,skip_noop_resize,hsv_lut,int_mixup,class_map
F=$V,async_ckpt,eval_persistent,eval_amp,cv_flip,preproc_nopad,hwc_transport,int_indices,fast_anno,simota_nosync,resize_nosync
R=/workspace/ffm/models/yolox/run_arm.sh
"${SSH[@]}" "cat > /workspace/chain.sh" <<C
cd /workspace
export PUSH=0 EXPORT=0
B=16 bash $R gref_e1_s$SEED $SEED 640 $E1 perf $V > /workspace/run_ref.log 2>&1
B=16 bash $R gfull_e1_s$SEED $SEED 640 $E1 perf $F > /workspace/run_full.log 2>&1
B=16 bash $R greuse_e1_s$SEED $SEED 640 $E1 perf $F,decode_reuse > /workspace/run_reuse.log 2>&1
B=32 bash $R gb32_e1_s$SEED $SEED 640 $E1 perf $F > /workspace/run_b32.log 2>&1
echo "CHAIN DONE" >> /workspace/finish.log
C
"${SSH[@]}" "cd /workspace && (setsid nohup bash /workspace/chain.sh > /workspace/chain.log 2>&1 < /dev/null &) && echo STARTED $L"
