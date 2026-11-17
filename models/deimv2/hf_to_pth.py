"""Wrap the HF DEIMv2 safetensors into the {'model': state_dict} .pth that train.py -t expects."""
import sys

import torch
from huggingface_hub import hf_hub_download
from safetensors.torch import load_file

repo, rev, out = sys.argv[1], sys.argv[2], sys.argv[3]
sd = load_file(hf_hub_download(repo, "model.safetensors", revision=rev))
sd = {k: v for k, v in sd.items() if not k.startswith("postprocessor.")}
torch.save({"model": sd}, out)
print(f"wrote {out}: {len(sd)} tensors, {sum(v.numel() for v in sd.values())/1e6:.2f}M params")
print("prefixes:", sorted({k.split('.')[0] for k in sd}))
