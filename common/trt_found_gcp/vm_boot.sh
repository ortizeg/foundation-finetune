#!/usr/bin/env bash
# On a fresh GCP T4 VM (root): Docker + the vast image, the repo and data bundle from GCS.
# Result: /workspace/ffm (repo), /workspace/data/merged5, /workspace/fdock.sh "<cmd>" runs a
# command in pytorch/pytorch:2.5.1-cuda12.4-cudnn9-devel (the image every vast box used) with
# the GPU, /workspace and the HF token mounted.
set -uo pipefail
IMG=pytorch/pytorch:2.5.1-cuda12.4-cudnn9-devel
mkdir -p /workspace; cd /workspace
if ! command -v docker > /dev/null; then
  DEBIAN_FRONTEND=noninteractive apt-get install -y -q docker.io > /dev/null 2>&1 || { apt-get update -q > /dev/null 2>&1; DEBIAN_FRONTEND=noninteractive apt-get install -y -q docker.io > /dev/null 2>&1; }
  nvidia-ctk runtime configure --runtime=docker > /dev/null 2>&1; systemctl restart docker; sleep 3
fi
docker pull -q $IMG > /dev/null
[ -d /workspace/ffm ] || { gcloud storage cp gs://deep-ego-model-training/ffm-tmp/found_gcp/found_bundle.tgz . && tar -xzf found_bundle.tgz; }
find /workspace -name '._*' -delete 2>/dev/null
cat > /workspace/fdock.sh <<DK
#!/usr/bin/env bash
# fdock.sh "<bash command>"  (run in the vast image; cwd /workspace/ffm)
docker run --rm --gpus all --ipc=host --shm-size=8g -v /workspace:/workspace \\
  -v /root/.hf_token:/root/.hf_token:ro -e HF_TOKEN_FILE=/root/.hf_token -w /workspace/ffm $IMG bash -c "\$1"
DK
chmod +x /workspace/fdock.sh
/workspace/fdock.sh "nvidia-smi --query-gpu=name,driver_version --format=csv,noheader; python -c 'import torch;print(torch.__version__,torch.cuda.is_available())'; nvcc --version | tail -1"
echo BOOTDONE
