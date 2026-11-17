"""Merge LoRA + trained merger of each epoch into a full bf16 model dir, for vLLM val prediction."""
import sys, torch
from pathlib import Path
from peft import PeftModel
from transformers import AutoProcessor, Qwen3VLForConditionalGeneration
run = Path(sys.argv[1]); base = sys.argv[2]
for ep in sys.argv[3:]:
    d = run / f'epoch_{ep}'; out = Path(f'/workspace/qck/p4m_ep{ep}')
    m = Qwen3VLForConditionalGeneration.from_pretrained(base, dtype=torch.bfloat16)
    m = PeftModel.from_pretrained(m, str(d))
    named = dict(m.named_parameters()); sd = torch.load(d / 'merger.pt')
    for k, v in sd.items(): named[k].data.copy_(v)
    print(ep, 'merger tensors loaded', len(sd), flush=True)
    m = m.merge_and_unload(); m.save_pretrained(out); AutoProcessor.from_pretrained(base).save_pretrained(out)
