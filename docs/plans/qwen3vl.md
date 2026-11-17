# qwen3vl: Qwen3-VL fine-tuning on merged5

Status: IN PROGRESS (draft written while training runs; final numbers below are filled at the end).

## Model and size

- Zero-shot row in object-detection-eval: `Qwen/Qwen3-VL-8B-Instruct`, mechanical cookbook
  prompt with the val-searched vocabulary (`basketball player`, `orange basketball`, `referee`,
  `basketball hoop and backboard`, `jersey number on a uniform`), greedy, 2048 new tokens.
  Published zero-shot test mAP@50:95 0.3175 (constant confidence 1.0, 2x upscaled input).
- Fine-tuning keeps the identical prompt and vocabulary; the target text is exactly the format
  Qwen3-VL emits zero-shot for it (verified on the box): a ```json fenced list of
  `{"bbox_2d": [x1, y1, x2, y2], "label": "<vocab name>"}`, 0-1000 relative ints, one per line,
  sorted by class (vocab order) then x1, y1. Vocab index == merged5 class id.
