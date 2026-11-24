"""Upload a selected checkpoint dir to a PRIVATE HF repo: python push_hf.py <dir> <repo_id>."""

import sys
from pathlib import Path

from huggingface_hub import HfApi

token = Path("/root/.hf_token").read_text().strip()
api = HfApi(token=token)
api.create_repo(sys.argv[2], private=True, exist_ok=True, repo_type="model")
assert api.repo_info(sys.argv[2]).private, "repo is not private"
api.upload_folder(folder_path=sys.argv[1], repo_id=sys.argv[2], commit_message="selected checkpoint (val mAP)")
print("pushed", sys.argv[1], "->", sys.argv[2])  # noqa: T201
