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
