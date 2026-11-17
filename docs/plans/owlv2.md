# OWLv2 fine-tuning (slug `owlv2`)

## Model and size

`google/owlv2-large-patch14-ensemble` (ViT-L/14 + CLIP text tower, 437.6 M params). This is the
checkpoint the zero-shot row uses (`vlm_zeroshot.yaml`), with the same five prompts:
`basketball player`, `basketball`, `referee`, `basketball hoop`, `jersey number`. The
prompt index is the merged5 eval id, so the fine-tuned rows sit on the same model and the
same vocabulary as the zero-shot row. The base size was not run, because large fit easily
in budget.

Input: the model's native resolution. For large/14 that is **1008x1008** (72x72 = 5184
tokens), not the 960 the brief named; 960 is the base/16 size. The processor pads
bottom/right to a square and then resizes, so pixel boxes are `normalised * max(W, H)`.
That is what transformers' `_scale_boxes` does in the zero-shot adapter (transformers
4.51.3 on both sides). The 1920x1080 frames become 1920x1920 padded, so the model sees
0.525x scale.

## Arms

| Arm | Trainable | Params | Fraction |
|---|---|---|---|
| `peft` | detector `layer_norm`, `class_head` (dense0, logit_shift, logit_scale), `box_head`, `objectness_head` | 4,994,823 | 1.14% |
| `full` | `peft` + the whole vision tower (patch/pos embeddings, pre-LN, 24 encoder layers, post-LN) | 313,220,871 | 71.6% |

The text tower stays frozen in both arms (the remaining 28%), and the five prompt
embeddings are computed once from the pretrained text tower and held fixed.

## Recipe

HF ships no OWLv2 training loss, so `models/owlv2/owl.py` implements the OWL-ViT/DETR set
loss: Hungarian matching per image (scipy `linear_sum_assignment`; cost = 2 x focal-class
+ 5 x L1 + 2 x GIoU over all 5184 tokens), then sigmoid focal classification (alpha 0.25,
gamma 2) over the 5 text queries for every token, plus L1 + GIoU on matched tokens, plus a
focal objectness loss (matched = 1). All terms are normalised by the number of GT boxes,
with weights cls 2, L1 5, GIoU 2, obj 1. The heads run in fp32.

- Data: merged5 `train` (464 images). Augmentation is a horizontal flip with p = 0.5,
  applied to the image before the processor pads it, so padding stays bottom/right as at
  inference. Processor outputs for the original and flipped train images are cached once
  (`cache.py`).
- Optimiser: AdamW, 5% linear warmup then cosine to 0, gradient clip 1.0, seed 0.
- `peft`: the frozen backbone makes the tokens constant. They are cached once (fp32
  forward, stored fp16, both flips), so the heads train in seconds per epoch. Batch 8.
  Head-lr sweep on val (60 epochs unless noted, eval every 2 epochs):

  | lr (heads) | best val mAP (monitor) | epoch |
  |---|---|---|
  | 1e-4 | 0.5236 | 54 |
  | 3e-4 | 0.5345 | 58 |
  | **1e-3** | **0.5570** | **58** |
  | 1e-3 (120 ep) | 0.5531 | 92 |
  | 3e-3 | 0.5523 | 60 |

  Selected: lr 1e-3, 60 epochs, the epoch-58 checkpoint, wd 1e-4. The 3e-5 run was
  cancelled because the trend was clear. Histories are in `results/owlv2/peft/sweep/`.
- `full`: 12 epochs, batch 4, head lr 1e-4, vision-tower lr 5e-6, wd 1e-4 (heads) and
  0.05 (tower), bf16 autocast on the tower, gradient checkpointing, eval every epoch.
  Only one configuration was run (see the deviations section).
- Selection: best val mAP@50:95 (pycocotools monitor, maxDets 300) over evals, and on the
  same val choice whether to apply class-wise NMS 0.5. No NMS won in every case, which is
  expected from one-to-one matching. The monitor agrees with `common/score.sh` to within
  0.0004 (peft val: monitor 0.5570, official 0.5573).
- Predictions (`predict.py`): PIL RGB -> `Owlv2Processor` -> fp32 forward -> sigmoid score
  per (token, class) >= 0.01, top 300 per image -> boxes x max(W, H), clipped. Test was
  predicted once per arm, after selection.

RESULTS_PLACEHOLDER
