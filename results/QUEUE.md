# Follow-up queue (launch each when its model's current box is finished; budget ~$8 total)

1. [x] florence2 `lora_all64`: LoRA r=64/alpha=128 on ALL linear layers (attn + MLP) of the language encoder-decoder, DaViT frozen. Same data/schedule/selection as peft. results/florence2/lora_all64/. ~$1.
2. [skip] qwen3vl `lora_all64_4b`: same middle level on Qwen3-VL-4B (all linear in the LLM, vision + merger frozen). results/qwen3vl/lora_all64_4b/. ~$2.
3. [x] mmgdino peft seeds 1, 2 (identical config, only seed changes). results/mmgdino/peft_s{1,2}/. ~$2. Done: val 0.7188 / 0.7173, test 0.7610 / 0.7465; 3-seed test 0.7523 +- 0.0077; $1.66.
4. [x] llmdet peft seeds 1, 2 (identical config incl. the patience-5/ep-20 rule). results/llmdet/peft_seed{1,2}/. ~$3.
5. [x] sam3 both arms — when facebook/sam3 returns 200. Launch block in docs/plans/sam3.md. ~$5.

Rationale: the PEFT-vs-full axis already has two points per model. Detectors: light ≥ full, so one light level suffices. VLMs: LoRA ≪ full, so one middle level is needed to tell "LoRA fails" from "attention-only r=16 is under-capacity". Headline rows (beat YOLO26m by ~3 pt on 94 imgs / 3 clips) need seed spread more than an hp grid. No per-model hp grids (unequal-effort tuning on val).
Each item: predict valid + test once, score with common/score.sh, private HF push, destroy box, record in meta.json (incl. seed, trainable params).

Skipped item 2 (04:55): Qwen3-VL-4B full test 0.541 vs LoRA-4B 0.533, so there is no LoRA-vs-full gap for a middle level to explain. Florence-2 middle level already showed language-side LoRA capacity is not the bottleneck.
