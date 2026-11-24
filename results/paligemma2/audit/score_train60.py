"""Score a train60 dump with score_vlm_metrics against raw train GT filtered to the subset.
usage: python score_train60.py <dump.json> <train_subset.json> <out_metrics.json>"""
import json, sys
from pathlib import Path
ODE = Path("/Users/ortizeg/1Projects/⛹️‍♂️ Next Play/code/object-detection-eval_worktrees/foundation-finetune")
sys.path.insert(0, str(ODE / "scripts"))
from write_vlm_metrics import score_vlm_metrics
DATA = Path("/Users/ortizeg/1Projects/⛹️‍♂️ Next Play/data/basketball-player-detection-3")
dump, sub, out = Path(sys.argv[1]), json.loads(Path(sys.argv[2]).read_text()), Path(sys.argv[3])
gt = json.loads((DATA / "train" / "_annotations.coco.json").read_text())
keep = {im["id"] for im in gt["images"] if im["file_name"] in set(sub)}
assert len(keep) == len(sub) == 60, (len(keep), len(sub))
gt["images"] = [im for im in gt["images"] if im["id"] in keep]
gt["annotations"] = [a for a in gt["annotations"] if a["image_id"] in keep]
g = out.parent / ("gt_" + out.stem + ".json"); g.write_text(json.dumps(gt))
d = json.loads(dump.read_text()); assert set(d) == set(sub)
m = score_vlm_metrics(dump, g); out.write_text(json.dumps(m, indent=2) + "\n")
print(json.dumps({k: m[k] for k in m if not isinstance(m[k], (dict, list))}))
