"""Upload a selected checkpoint folder to a PRIVATE HF repo.

  python push_hf.py /workspace/ckpt/peft8b/epoch_3 ortizeg/ffm-qwen3vl-peft
"""

import sys
from pathlib import Path

from huggingface_hub import HfApi

folder, repo = sys.argv[1], sys.argv[2]
api = HfApi(token=Path("/root/.hf_token").read_text().strip())
api.create_repo(repo, private=True, exist_ok=True, repo_type="model")
assert api.model_info(repo).private, "repo is not private"
api.upload_folder(folder_path=folder, repo_id=repo, commit_message=f"selected checkpoint {folder}")
print("uploaded", folder, "->", repo, "private:", api.model_info(repo).private)
