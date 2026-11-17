"""Push a run folder's selected checkpoint to a PRIVATE HF repo.

    python models/yoloe/push_hf.py /workspace/runs/yoloe_peft ortizeg/ffm-yoloe-yoloe_peft
"""

from __future__ import annotations

import shutil
import sys
import tempfile
from pathlib import Path

from huggingface_hub import HfApi

run, repo = Path(sys.argv[1]), sys.argv[2]
api = HfApi(token=Path("/root/.hf_token").read_text().strip())
api.create_repo(repo, private=True, exist_ok=True, repo_type="model")
with tempfile.TemporaryDirectory() as tmp:
    for f in ["weights/best.pt", "args.yaml", "results.csv", "ffm_train_meta.json"]:
        if (run / f).exists():
            shutil.copy(run / f, Path(tmp) / Path(f).name)
    (Path(tmp) / "README.md").write_text(
        "Private. Fine-tuned on basketball merged5 (foundation-finetune, slug yoloe). "
        "AGPL-3.0 (Ultralytics) weights: do not redistribute.\n"
    )
    api.upload_folder(folder_path=tmp, repo_id=repo, repo_type="model")
assert api.repo_info(repo).private, "repo is not private!"
print("pushed", repo)  # noqa: T201
