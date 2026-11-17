src = open('/workspace/ffm/models/qwen3vl/train.py').read()
a = "        model = get_peft_model(model, cfg)\n"
assert src.count(a) == 1
src = src.replace(a, a + "        for n_, prm_ in model.named_parameters():\n"
                  "            if 'visual.merger' in n_ or 'deepstack_merger' in n_:\n"
                  "                prm_.requires_grad = True  # AUDIT: connector unfrozen (Q1 recipe)\n")
b = "                model.save_pretrained(d)\n"
assert src.count(b) == 1
src = src.replace(b, b + "                torch.save({n_: p_.detach().cpu() for n_, p_ in model.named_parameters() if p_.requires_grad and 'lora_' not in n_}, d / 'merger.pt')\n")
open('/workspace/ffm/models/qwen3vl/audit_train_merger.py', 'w').write(src)
print('ok')
