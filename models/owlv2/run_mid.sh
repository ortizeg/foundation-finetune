#!/usr/bin/env bash
# Round 2 E4 on-box auto-finisher for OWLv2 `mid` (nohup on the box):
# deps -> cache (pixels + frozen-prefix hidden states) -> split-forward check -> train
# -> predict valid + test ONCE -> private HF push.
#   nohup bash /workspace/ffm/models/owlv2/run_mid.sh > /workspace/run_mid.log 2>&1 &
set -uo pipefail
ARM=mid; NF=18
log() { echo "$(date -u +%FT%TZ) $*" | tee -a /workspace/finish.log; }
cd /workspace/ffm/models/owlv2
pip install -q transformers==4.51.3 scipy pycocotools huggingface_hub >> /workspace/pip.log 2>&1 || { log "FAILED pip"; exit 1; }
python - <<'PY' || { log "FAILED split-forward check"; exit 1; }
import torch, owl
from huggingface_hub import login
login(token=open("/root/.hf_token").read().strip(), add_to_git_credential=False)
_, m = owl.load(); m.eval()
x = torch.randn(1, 3, 1008, 1008, device="cuda")
with torch.no_grad():
    a = owl.backbone_tokens(m, x); b = owl.vision_suffix(m, owl.vision_prefix(m, x, 18), 18)
d = (a - b).abs().max().item(); print("split-forward max abs diff", d, flush=True); assert d < 1e-3, d
PY
log "split-forward check ok"
python cache.py --prefix-layers $NF > /workspace/cache.log 2>&1 || { log "FAILED cache"; exit 1; }
log "cache done"
PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True python train.py --arm $ARM --mid-layers 6 --mid-chunk 4 --out /workspace/runs/$ARM --epochs 60 --bs 8 --lr-head 1e-3 \
  --lr-backbone 5e-6 --wd-head 1e-4 --wd-backbone 0.05 --eval-every 2 --seed 0 > /workspace/$ARM.log 2>&1 \
  || { log "FAILED train (see /workspace/$ARM.log)"; exit 1; }
log "train done: $(tail -1 /workspace/$ARM.log | cut -c1-300)"
mkdir -p /workspace/out/$ARM
for s in valid test; do
  [ -f /workspace/out/$ARM/$s.json ] && continue  # test is predicted once, never re-run
  python predict.py --model /workspace/runs/$ARM/hf --split $s --out /workspace/out/$ARM/$s.json >> /workspace/predict_$ARM.log 2>&1 \
    || { log "FAILED predict $s"; exit 1; }
done
log "predict done"
python push_hf.py /workspace/runs/$ARM/hf ortizeg/ffm-owlv2-$ARM >> /workspace/push_$ARM.log 2>&1 || { log "FAILED push"; exit 1; }
log "FINISHED"
