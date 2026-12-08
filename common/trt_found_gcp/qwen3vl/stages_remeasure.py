"""Stage-only re-measure for Qwen3-VL TRT (5 test images, 1 pass), using the fixed
common/trt_stages.py. Writes <out>/stages_fixed.json. Run inside the container:

    /workspace/vq/bin/python common/trt_found_gcp/qwen3vl/stages_remeasure.py \
        --ckpt /workspace/ckpt/qwen3vl --engines /workspace/trt/qwen3vl --out /workspace/trt/qwen3vl/out
"""
import argparse, json, sys, tempfile, os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "models/qwen3vl/trt"))
sys.path.insert(0, str(ROOT / "models/qwen3vl"))
from common.latency import time_predictor  # noqa: E402
import run_trt  # noqa: E402

p = argparse.ArgumentParser()
p.add_argument("--ckpt", required=True); p.add_argument("--engines", type=Path, required=True)
p.add_argument("--out", type=Path, required=True); p.add_argument("--n", type=int, default=5)
p.add_argument("--data", type=Path, default=Path("/workspace/data/merged5"))
a = p.parse_args()
pipe = run_trt.Pipeline(a.ckpt, a.engines)
tmp = Path(tempfile.mkdtemp())
for f in sorted((a.data / "test").glob("*.jpg"))[: a.n]:
    os.symlink(f, tmp / f.name)
res = time_predictor(pipe, tmp, model_name="Qwen3-VL-4B full, TensorRT (stage re-measure)", dtype="fp16",
                     passes=1, warmup=1, runs=1, notes=f"{a.n} images, 1 pass, stage split only")
(a.out / "stages_fixed.json").write_text(json.dumps({k: res[k] for k in ("reported_median_ms", "reported_stages", "runs", "protocol", "notes")}, indent=2))
print(json.dumps(res["reported_stages"], indent=1))
