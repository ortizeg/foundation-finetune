# OWLv2 fine-tuning (slug `owlv2`)

Status: IN PROGRESS (filled in as runs finish).

## Model and size

`google/owlv2-large-patch14-ensemble` (ViT-L/14, 437.6 M params), the same checkpoint and
the same five prompts as the zero-shot row (`vlm_zeroshot.yaml`): `basketball player`,
`basketball`, `referee`, `basketball hoop`, `jersey number` (index = merged5 eval id).
Using large keeps the zero-shot to fine-tuned comparison on the same model. The base
size was not run.

Input: the model's native resolution. For large/14 that is **1008x1008** (72x72 = 5184
tokens), not 960 (960 is the base/16 size). The processor pads bottom/right to a square
then resizes, so pixel boxes are `normalised * max(W, H)`, exactly what transformers'
`_scale_boxes` does for the zero-shot adapter (transformers 4.51.3 on both sides).
