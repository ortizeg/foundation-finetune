"""Push a YOLOX arm folder (best_ckpt.pth, ONNX, logs, dumps) to a PRIVATE HF repo.

    python push_hf.py /workspace/out/yolox_1280_s0 ortizeg/ffm-yolox-yolox_1280_s0
"""

from __future__ import annotations

import sys
from pathlib import Path

from huggingface_hub import HfApi

folder, repo = Path(sys.argv[1]), sys.argv[2]
api = HfApi(token=Path("/root/.hf_token").read_text().strip())
api.create_repo(repo, private=True, exist_ok=True, repo_type="model")
assert api.repo_info(repo).private, "repo is not private!"
(folder / "README.md").write_text(
    "Private. YOLOX-M fine-tuned on basketball merged5 (foundation-finetune, slug yolox). "
    "Apache-2.0 code (Megvii YOLOX fork ortizeg/YOLOX); dataset CC BY 4.0.\n"
)
api.upload_folder(folder_path=str(folder), repo_id=repo, repo_type="model")
assert api.repo_info(repo).private, "repo is not private!"
print("pushed", repo)  # noqa: T201
