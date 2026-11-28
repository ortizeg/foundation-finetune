#!/usr/bin/env bash
# On an N-GPU box (after setup_box.sh): run a queue of single-GPU jobs, one per GPU at a time.
#   setsid nohup bash wave_run.sh <jobs file> > /workspace/wave.log 2>&1 < /dev/null &
# Job lines (blank lines and # comments ignored):
#   train <arm> <seed> <init ckpt> [exp opts...]   YOLOX-M basketball, val-selected best_ckpt, val dump at 640
#   cocoeval <name> <ckpt> <tsize> [tsize...]       COCO val2017 AP of a COCO checkpoint at each test size
# Per job: /workspace/out/<arm>/ (best_ckpt.pth, train_log.txt, valid.json, opts.txt) or /workspace/out/<name>/.
# Writes "WAVE DONE" to /workspace/finish.log when the queue is empty and every worker has finished.
set -u
JOBS=${1:?jobs file}
HERE="$(cd "$(dirname "$0")" && pwd)"
EXP=${EXP:-exps/default/yolox_m_basketball_merged5_adamw.py}
SIZE=${SIZE:-640}
PERF=${PERF:-nondeterministic,no_empty_cache,simota_batch,cls_cost_algebra,ema_foreach,fused_optim,sppf,focus_conv,channels_last,uint8_transport,skip_noop_resize,hsv_lut,int_mixup,class_map,ddp_bucket_view,async_ckpt,eval_persistent,eval_amp,cv_flip,preproc_nopad,hwc_transport,int_indices,fast_anno,simota_nosync,resize_nosync,anno_cache,head_nosync,worker_cv2_threads,host_label_counts,lean_ckpt,fused_optim_amp,iou_nosync,dense_loss,log_onesync,cuda_graphs}
NG=$(nvidia-smi -L | wc -l)
Q=/workspace/queue; mkdir -p $Q /workspace/out
grep -vE '^\s*(#|$)' "$JOBS" | nl -nrz -w3 -s' ' | while read -r n line; do echo "$line" > $Q/$n.job; done
cd /workspace/YOLOX; export PYTHONPATH=/workspace/YOLOX OMP_NUM_THREADS=1 MKL_NUM_THREADS=1

take() {  # atomically claim the next job file; prints its path or nothing
  local f
  for f in $(ls $Q/*.job 2>/dev/null | sort); do
    if mv "$f" "${f%.job}.run.$1" 2>/dev/null; then echo "${f%.job}.run.$1"; return; fi
  done
}

run_train() {  # gpu arm seed init opts...
  local G=$1 ARM=$2 SEED=$3 INIT=$4; shift 4
  local O=/workspace/out/$ARM; mkdir -p $O
  echo "$*" > $O/opts.txt
  local T0=$(date +%s)
  CUDA_VISIBLE_DEVICES=$G python3 -m yolox.tools.train -f $EXP -expn "$ARM" -d 1 -b 16 --fp16 -c "$INIT" --cache ram \
    --logger tensorboard seed "$SEED" "$@" perf "$PERF" > $O/train.log 2>&1
  local RC=$?
  echo "train_seconds $(( $(date +%s) - T0 )) rc $RC" > $O/train_time.txt
  local RUN=YOLOX_outputs/$ARM
  cp $RUN/train_log.txt $O/ 2>/dev/null
  # a crash after the first evaluation still leaves a best_ckpt.pth: only a clean exit counts as finished
  if [ $RC -ne 0 ] || [ ! -s $RUN/best_ckpt.pth ] || ! grep -q "Training of experiment is done" $O/train.log; then
    echo "TRAIN FAILED $ARM gpu $G rc $RC" >> /workspace/finish.log; rm -rf $RUN; return 1; fi
  cp $RUN/best_ckpt.pth $O/
  # the arm's exp options rebuild the same head (dual head: score the o2o branch NMS-free, and the o2m branch with
  # NMS as valid_o2m.json, from the same checkpoint)
  local NMS=0.45; [[ " $* " == *" dual_head 1 "* ]] && NMS=1.0
  CUDA_VISIBLE_DEVICES=$G python3 "$HERE/predict.py" --ckpt $O/best_ckpt.pth --split valid --size $SIZE --exp $EXP \
    --out $O/valid.json --nms $NMS --raw $O/valid_raw.npz --opts "$@" > $O/predict.log 2>&1 || echo "PREDICT FAILED $ARM" >> /workspace/finish.log
  if [[ " $* " == *" dual_head 1 "* ]]; then
    CUDA_VISIBLE_DEVICES=$G python3 "$HERE/predict.py" --ckpt $O/best_ckpt.pth --split valid --size $SIZE --exp $EXP \
      --out $O/valid_o2m.json --nms 0.45 --opts "$@" infer_o2o 0 > $O/predict_o2m.log 2>&1 \
      || echo "PREDICT FAILED $ARM o2m" >> /workspace/finish.log
  fi
  rm -rf $RUN
  echo "FINISHED $ARM gpu $G $(date -u +%FT%TZ)" >> /workspace/finish.log
}

run_cocoeval() {  # gpu name ckpt sizes...
  local G=$1 NAME=$2 CK=$3; shift 3
  local O=/workspace/out/$NAME; mkdir -p $O
  for T in "$@"; do
    CUDA_VISIBLE_DEVICES=$G python3 -m yolox.tools.eval -f exps/default/yolox_m.py -c "$CK" -b 32 -d 1 --conf 0.001 \
      --fp16 --tsize $T > $O/eval_$T.log 2>&1
    echo "$T $(grep -m1 'Average Precision  (AP) @\[ IoU=0.50:0.95 | area=   all' $O/eval_$T.log)" >> $O/ap.txt
  done
  echo "FINISHED $NAME gpu $G $(date -u +%FT%TZ)" >> /workspace/finish.log
}

worker() {
  local G=$1 f
  while f=$(take $G); [ -n "$f" ]; do
    read -r -a J < "$f"
    case "${J[0]}" in
      train) if ! run_train $G "${J[@]:1}" && [ ! -e "${f%.run.*}.retried" ]; then
               touch "${f%.run.*}.retried"; cp "$f" "${f%.run.*}.job"  # one retry, possibly on another GPU
               echo "RETRY ${J[1]}" >> /workspace/finish.log
             fi ;;
      cocoeval) run_cocoeval $G "${J[@]:1}" ;;
      *) echo "BAD JOB ${J[*]}" >> /workspace/finish.log ;;
    esac
    mv "$f" "${f%.run.*}.done"
  done
}

echo "wave start $(date -u +%FT%TZ) gpus $NG jobs $(ls $Q/*.job | wc -l)" >> /workspace/finish.log
for G in $(seq 0 $(( NG - 1 ))); do worker $G & sleep 20; done
wait
echo "WAVE DONE $(date -u +%FT%TZ)" >> /workspace/finish.log
