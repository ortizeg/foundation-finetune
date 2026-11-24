"""Push a selected checkpoint dir to a PRIVATE HF repo ortizeg/ffm-smolvlm2-<arm>."""
import sys
from pathlib import Path

from huggingface_hub import HfApi

arm, folder = sys.argv[1], sys.argv[2]
api = HfApi(token=Path("/root/.hf_token").read_text().strip())
repo = f"ortizeg/ffm-smolvlm2-{arm}"
api.create_repo(repo, private=True, exist_ok=True)
api.upload_folder(repo_id=repo, folder_path=folder)
assert api.repo_info(repo).private, "repo is not private!"
print("pushed", repo)  # noqa: T201
