"""Run models/deimv2/e2e_trt.py with the corrected stage hook (default-stream fix).
    python deimv2_e2e_fixed.py --onnx m.onnx --name deimv2_m --out DIR   (plan must already exist)"""
import importlib.util, runpy, sys
from pathlib import Path
FF = Path("/workspace/ffm")
sys.path.insert(0, str(FF))
import common
spec = importlib.util.spec_from_file_location("common.trt_stages", FF / "common/trt_found_gcp/group_b/trt_stages_fixed.py")
mod = importlib.util.module_from_spec(spec); sys.modules["common.trt_stages"] = mod; spec.loader.exec_module(mod)
common.trt_stages = mod
sys.argv = ["e2e_trt.py", *sys.argv[1:]]
runpy.run_path(str(FF / "models/deimv2/e2e_trt.py"), run_name="__main__")
