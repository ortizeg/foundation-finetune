"""Upload a selected checkpoint dir to a PRIVATE HF repo.

    python push_hf.py /workspace/runs/peft/best ortizeg/ffm-florence2-peft
"""

from __future__ import annotations

import sys
from pathlib import Path

from huggingface_hub import HfApi

ckpt, repo = Path(sys.argv[1]), sys.argv[2]
api = HfApi(token=Path("/root/.hf_token").read_text().strip())
api.create_repo(repo, private=True, exist_ok=True)
assert api.repo_info(repo).private, "repo is not private"
api.upload_folder(folder_path=str(ckpt), repo_id=repo)
print("pushed", repo, sorted(p.name for p in ckpt.iterdir()))  # noqa: T201
