#!/usr/bin/env bash
# models/deimm/t4_launch.sh <label> <onnx>... : provision T4, copy onnx files, run t4_run.sh in background on box
cd "/Users/ortizeg/1Projects/⛹️‍♂️ Next Play/code/foundation-finetune"
L=$1; shift
bash vast/launch.sh $L 'gpu_name=Tesla_T4 num_gpus=1' || { echo "T4 LAUNCH FAILED"; exit 1; }
source vast/instances/$L.env
ssh -n -i ~/.ssh/id_rsa -o StrictHostKeyChecking=no -p $SSH_PORT root@$SSH_HOST "mkdir -p /workspace/t4"
for f in "$@"; do scp -q -i ~/.ssh/id_rsa -o StrictHostKeyChecking=no -P $SSH_PORT "$f" root@$SSH_HOST:/workspace/t4/; done
ssh -n -i ~/.ssh/id_rsa -o StrictHostKeyChecking=no -p $SSH_PORT root@$SSH_HOST "(setsid nohup bash /workspace/ffm/models/deimm/t4_run.sh > /workspace/t4/t4.log 2>&1 < /dev/null &); echo T4STARTED"
