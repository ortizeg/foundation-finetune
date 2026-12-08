"""Stage-only re-measure with the corrected common/trt_stages.py: 1 run, 1 pass, N test images.

    python stages_only.py <florence2|pg|smol> --n 10 --out stages_fixed.json -- <run_trt.py args>
Reuses the model's own Pipeline and its run_trt argument parser, swaps the test dir for a
temporary directory with the first N test images, and writes the stage split only.
"""
import importlib.util, json, os, shutil, sys, tempfile
from pathlib import Path

kind, n, out = sys.argv[1], int(sys.argv[sys.argv.index("--n") + 1]), Path(sys.argv[sys.argv.index("--out") + 1])
rest = sys.argv[sys.argv.index("--") + 1:]
repo = Path("/workspace/ffm")
sys.path.insert(0, str(repo))
import common.latency as lat

tmp = Path(tempfile.mkdtemp())
for p in sorted(Path("/workspace/data/merged5/test").glob("*.jpg"))[:n]:
    shutil.copy(p, tmp / p.name)
orig = lat.time_predictor
captured = {}

def patched(predict, test_dir, **kw):
    kw.update(passes=1, runs=1, warmup=min(3, n))
    res = orig(predict, tmp, **kw)
    captured.update(res)
    raise SystemExit(0)

lat.time_predictor = patched
script = {"florence2": "models/florence2/trt/run_trt.py", "pg": "models/paligemma2/trt/run_trt.py",
          "smol": "models/smolvlm2/trt/run_trt.py"}[kind]
sys.argv = [script] + rest
sys.path.insert(0, str(repo / Path(script).parent))
spec = importlib.util.spec_from_file_location("rt", repo / script)
mod = importlib.util.module_from_spec(spec)
mod.time_predictor = patched
try:
    spec.loader.exec_module(mod)
    mod.time_predictor = patched
    mod.main()
except SystemExit:
    pass
res = {"images": n, "passes": 1, "reported_median_ms": captured["reported_median_ms"],
       "reported_stages": captured["reported_stages"], "runs": captured["runs"],
       "note": "stage-only re-measure with the corrected common/trt_stages.py"}
out.write_text(json.dumps(res, indent=2))
print(json.dumps({k: res[k] for k in ("reported_median_ms", "reported_stages")}))
