# Florence-2-large fine-tune (slug `florence2`)

Status: IN PROGRESS (draft, numbers filled at the end).

## Model and size

`microsoft/Florence-2-large` (0.77B: DaViT vision tower ~360M + BART-style language
encoder-decoder ~410M), revision `21a599d414c4d928c9032694c424fb94458e3594`, the
original `trust_remote_code` implementation under `transformers==4.49.0`. This is the
exact checkpoint the zero-shot row in object-detection-eval uses
(`benchmarks/basketball/conf/vlm_zeroshot.yaml`, `florence2`), so the report can show
zero-shot -> fine-tuned for the same weights. Only one size (large) was run.

Zero-shot reference (test, merged5, mAP@50:95): **0.238** -- note that row uses
`<CAPTION_TO_PHRASE_GROUNDING>` + 2x2 tiling + NMS and a constant confidence of 1.0;
the fine-tuned model uses the `<OD>` task on the whole frame with real confidences.
