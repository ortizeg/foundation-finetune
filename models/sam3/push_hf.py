"""Push a selected checkpoint to the PRIVATE repo ortizeg/ffm-sam3-<arm>.

    python models/sam3/push_hf.py --arm peft --ckpt /workspace/runs/peft/checkpoints/best.pt \
        --extra /workspace/runs/peft/logs/ffm_selection.json /workspace/runs/peft/config_resolved.yaml
"""

from __future__ import annotations

import argparse
import shutil
import tempfile
from pathlib import Path

from huggingface_hub import HfApi

README = """# ffm-sam3-{arm} (private)

SAM 3 (facebook/sam3, gated, SAM License) fine-tuned on the merged5 basketball set
(player, ball, referee, rim, number) by foundation-finetune, arm `{arm}`.

`best.pt` holds `{{"model": state_dict, "epoch", "val_AP"}}`. For `peft` the state dict has only
the trainable tensors (Perception Encoder frozen) plus buffers: build the base model with
`sam3.model_builder.build_sam3_image_model(enable_segmentation=False)` and
`load_state_dict(sd, strict=False)`. See models/sam3/ffm_sam3/build.py::load_finetuned.
Derived from gated Meta weights: keep this repo private.
"""


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--arm", required=True)
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--extra", nargs="*", default=[])
    args = ap.parse_args()
    token = Path("/root/.hf_token").read_text().strip()
    api = HfApi(token=token)
    repo = f"ortizeg/ffm-sam3-{args.arm}"
    api.create_repo(repo, private=True, exist_ok=True)
    assert api.repo_info(repo).private, f"{repo} is not private"
    with tempfile.TemporaryDirectory() as d:
        shutil.copy(args.ckpt, Path(d) / "best.pt")
        for f in args.extra:
            shutil.copy(f, Path(d) / Path(f).name)
        (Path(d) / "README.md").write_text(README.format(arm=args.arm))
        api.upload_folder(repo_id=repo, folder_path=d)
    print(f"pushed to {repo}")  # noqa: T201


if __name__ == "__main__":
    main()
