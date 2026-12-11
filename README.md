# foundation-finetune

Light fine-tuning (LoRA / frozen backbone, plus a full-fine-tune reference) of
open-weights foundation models on the 464-image basketball detection set, to
see whether they beat conventionally trained detectors.

- Plan of record: [docs/PRD.md](docs/PRD.md). Per-model notes: `docs/plans/<slug>.md`.
- Unattended runs (rent, train, upload, self-destroy): [jobs/README.md](jobs/README.md).
- Training code: `models/<slug>/` (adapters around a pinned upstream checkout).
- Prediction dumps and metadata: `results/<slug>/<arm>/`.
- Scoring and the published report live in
  [object-detection-eval](https://github.com/ortizeg/object-detection-eval), which
  scores these dumps with the same scorer as every other row.

Dataset: `ego-playground/basketball-player-detection-3` (Roboflow, CC BY 4.0),
merged to 5 classes by `common/prepare_data.py`.

## Licence

The code in this repository is Apache-2.0 ([LICENSE](LICENSE)), the same as
object-detection-eval. It contains no third-party source code and no model weights.
Upstream projects are cloned or installed at pinned versions, listed in
`models/<slug>/UPSTREAM*`, and keep their own licences:

- Ultralytics (YOLO26, YOLOE, YOLO-World) is AGPL-3.0. The `models/yolo26m/` and
  `models/yoloe/` scripts call it at run time; this repo does not copy or ship it, and its
  weights are not redistributed. If you run those scripts, its terms apply to that setup.
- Weights keep their own terms: Gemma (PaliGemma 2), DINOv3 (DEIMv2), the SAM licence
  (SAM 3), Apache-2.0 for the others. Check each upstream before reusing a checkpoint.
- The dataset is CC BY 4.0 (see above).
