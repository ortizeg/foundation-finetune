"""Build the data bundle a box is allowed to see, and optionally upload it. Run once.

    python jobs/stage_data.py --src <basketball-player-detection-3> --out /tmp/ffm-data
    python jobs/stage_data.py --src ... --out ... --upload gs://BUCKET

The bundle is the raw Roboflow export with the TEST LABELS REMOVED: test keeps its
image list and categories, with no annotations. Only listed images and the three
annotation files go in. Scoring keeps its own copy of the labels, elsewhere.
"""

from __future__ import annotations

import argparse
import json
import shutil
import subprocess
import sys
import tarfile
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import box  # noqa: E402

SPLITS = ("train", "valid", "test")
DEFAULT_NAME = "basketball-player-detection-3"


def build(src: Path, out: Path) -> dict[str, object]:
    """Write <out>/data.tar.gz and <out>/manifest.json; return the manifest."""
    out.mkdir(parents=True, exist_ok=True)
    counts: dict[str, dict[str, int]] = {}
    withheld = 0
    with tempfile.TemporaryDirectory() as tmp:
        staged = Path(tmp)
        for split in SPLITS:
            coco = json.loads((src / split / "_annotations.coco.json").read_text())
            if split == "test":
                withheld = len(coco["annotations"])
                coco = {"images": coco["images"], "categories": coco["categories"], "annotations": []}
            (staged / split).mkdir()
            for im in coco["images"]:
                shutil.copyfile(src / split / im["file_name"], staged / split / im["file_name"])
            (staged / split / "_annotations.coco.json").write_text(json.dumps(coco))
            counts[split] = {"images": len(coco["images"]), "annotations": len(coco["annotations"])}
        box.check_data(staged)
        bundle = out / "data.tar.gz"
        with tarfile.open(bundle, "w:gz") as tar:
            for split in SPLITS:
                tar.add(staged / split, arcname=split)
    manifest: dict[str, object] = {
        "sha256": box.sha256(bundle),
        "bytes": bundle.stat().st_size,
        "splits": counts,
        "test_annotations_withheld": withheld,
    }
    (out / "manifest.json").write_text(json.dumps(manifest, indent=1))
    return manifest


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--src", type=Path, required=True, help="raw 10-class COCO export")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--name", default=DEFAULT_NAME)
    ap.add_argument("--upload", metavar="gs://BUCKET", help="copy the bundle there (writes to GCS)")
    a = ap.parse_args(argv)
    print(json.dumps(build(a.src, a.out), indent=1))
    dest = f"{(a.upload or 'gs://BUCKET').rstrip('/')}/data/{a.name}/"
    cmd = ["gcloud", "storage", "cp", str(a.out / "data.tar.gz"), str(a.out / "manifest.json"), dest]
    if a.upload:
        subprocess.run(cmd, check=True)
    else:
        print("not uploaded. To upload:\n  " + " ".join(cmd))


if __name__ == "__main__":
    main()
