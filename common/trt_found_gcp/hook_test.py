"""Check the stage hook on a real engine: build a 1-op ONNX, run it through trt_gen, time it."""
import sys, tempfile
from pathlib import Path
import numpy as np, onnx, torch
from onnx import TensorProto, helper
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from common.latency import time_predictor
from common.trt_gen import Engine, build

d = Path(tempfile.mkdtemp())
x = helper.make_tensor_value_info("x", TensorProto.FLOAT, [1, 3, 512, 512])
y = helper.make_tensor_value_info("y", TensorProto.FLOAT, [1, 3, 512, 512])
w = helper.make_tensor("w", TensorProto.FLOAT, [64, 3, 3, 3], np.random.randn(64, 3, 3, 3).astype(np.float32).ravel())
nodes = [helper.make_node("Conv", ["x", "w"], ["h"], pads=[1, 1, 1, 1]), helper.make_node("ReduceMean", ["h"], ["m"], axes=[1], keepdims=1),
         helper.make_node("Add", ["m", "x"], ["y"])]
onnx.save(helper.make_model(helper.make_graph(nodes, "g", [x], [y], [w]), opset_imports=[helper.make_opsetid("", 17)]), d / "m.onnx")
build(d / "m.onnx", d / "m.plan")
eng = Engine(d / "m.plan")
data = torch.randn(1, 3, 512, 512, device="cuda")
def predict(image, conf):
    import time
    time.sleep(0.004)  # pretend host work
    eng(x=data); torch.cuda.synchronize(); return []
res = time_predictor(predict, Path(sys.argv[1]), model_name="hook", dtype="fp16", warmup=3, passes=1, runs=2)
print("STAGES", res["reported_stages"], "median", res["reported_median_ms"])
