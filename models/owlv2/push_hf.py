"""Push a run's selected checkpoint dir to a PRIVATE HF repo.

  python push_hf.py /workspace/runs/peft/hf ortizeg/ffm-owlv2-peft
"""

import sys
from pathlib import Path

from huggingface_hub import HfApi

folder, repo = sys.argv[1], sys.argv[2]
api = HfApi(token=Path("/root/.hf_token").read_text().strip())
api.create_repo(repo, private=True, exist_ok=True, repo_type="model")
info = api.repo_info(repo)
assert info.private, f"{repo} is not private"
api.upload_folder(folder_path=folder, repo_id=repo, repo_type="model")
print(f"pushed {folder} -> {repo} (private={info.private})")
