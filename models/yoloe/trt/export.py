"""Export one fine-tuned YOLOE-26x / YOLO-World-v2-x arm to a static batch-1 ONNX.

    python export.py --arm yoloe_full_640 --imgsz 640 --out-dir /workspace/trt

Pulls ``best.pt`` from the arm's private HF repo (token in /root/.hf_token) and
exports with Ultralytics 8.4.163 (opset 17, onnxslim, fp32 graph, static 1x3xHxW).
The fine-tuned checkpoints already carry the five class-prompt embeddings
(YOLOE: text PE fused into the class head; YOLO-World: ``txt_feats`` buffer), so the
fixed vocabulary is baked into the graph as constants; no text encoder is exported.

Outputs per arm:
- YOLOE-26x (end2end, NMS-free): ``<arm>.onnx`` -> ``[1,300,6]`` (x1,y1,x2,y2,score,cls)
  in letterboxed-input pixels, top-300 in graph. Same scope as the published YOLO26m.
- YOLO-World (dense head): ``<arm>.onnx`` -> raw ``[1,4+5,N]`` (model_only), plus
  ``<arm>_nms.onnx`` with an ``EfficientNMS_TRT`` node grafted on (to_boxes), the way
  object-detection-eval's scripts/graft_efficientnms.py did for YOLOX/DAMO/RTMDet:
  transpose -> boxes cxcywh (box_coding=1) + sigmoid class scores
  (score_activation=0), per-class NMS IoU 0.7 (Ultralytics default), max 300.
Pre-processing (letterbox, /255) stays outside the graph.
"""

from __future__ import annotations

import argparse
import json
import shutil
from collections import Counter
from pathlib import Path

import numpy as np

REPOS = {
    "yoloe_full_640": "ortizeg/ffm-yoloe-yoloe-full-640",
    "yoloe_full": "ortizeg/ffm-yoloe-yoloe-full",
    "yoloworld_full": "ortizeg/ffm-yoloe-yoloworld-full",
    "yoloworld_peft": "ortizeg/ffm-yoloe-yoloworld-peft",
}


def graph_summary(path: Path) -> dict:
    import onnx

    m = onnx.load(str(path))
    ops = Counter(n.op_type for n in m.graph.node)

    def dims(v):
        return [d.dim_value or d.dim_param for d in v.type.tensor_type.shape.dim]

    return {"file": path.name, "opset": m.opset_import[0].version,
            "inputs": {i.name: dims(i) for i in m.graph.input},
            "outputs": {o.name: dims(o) for o in m.graph.output},
            "n_nodes": len(m.graph.node), "op_counts": dict(ops.most_common()),
            "size_mb": round(path.stat().st_size / 2**20, 1)}


def graft_nms(src: Path, dst: Path, iou: float, score_thr: float, max_out: int) -> None:
    import onnx
    import onnx_graphsurgeon as gs

    graph = gs.import_onnx(onnx.load(str(src)))
    raw = graph.outputs[0]  # [1, 4+C, N]
    _, ch, n = raw.shape
    nc = int(ch) - 4
    t = gs.Variable("raw_t", dtype=np.float32, shape=[1, n, ch])
    graph.nodes.append(gs.Node("Transpose", "raw_transpose", attrs={"perm": [0, 2, 1]},
                               inputs=[raw], outputs=[t]))

    def sl(name, a, b, c):
        out = gs.Variable(name, dtype=np.float32, shape=[1, n, c])
        graph.nodes.append(gs.Node("Slice", f"{name}_slice", inputs=[
            t, gs.Constant(f"{name}_s", np.array([a], np.int64)),
            gs.Constant(f"{name}_e", np.array([b], np.int64)),
            gs.Constant(f"{name}_a", np.array([2], np.int64)),
            gs.Constant(f"{name}_st", np.array([1], np.int64))], outputs=[out]))
        return out

    boxes, scores = sl("boxes_cxcywh", 0, 4, 4), sl("cls_scores", 4, int(ch), nc)
    outs = [gs.Variable("num_detections", dtype=np.int32, shape=[1, 1]),
            gs.Variable("detection_boxes", dtype=np.float32, shape=[1, max_out, 4]),
            gs.Variable("detection_scores", dtype=np.float32, shape=[1, max_out]),
            gs.Variable("detection_classes", dtype=np.int32, shape=[1, max_out])]
    graph.nodes.append(gs.Node("EfficientNMS_TRT", "EfficientNMS_TRT", attrs={
        "plugin_version": "1", "background_class": -1, "max_output_boxes": max_out,
        "score_threshold": score_thr, "iou_threshold": iou, "score_activation": 0,
        "box_coding": 1, "class_agnostic": 0}, inputs=[boxes, scores], outputs=outs))
    graph.outputs = outs
    graph.cleanup().toposort()
    onnx.save(gs.export_onnx(graph), str(dst))


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--arm", required=True, choices=list(REPOS))
    p.add_argument("--imgsz", type=int, required=True)
    p.add_argument("--out-dir", type=Path, required=True)
    p.add_argument("--nms-score-thr", type=float, default=0.01)
    a = p.parse_args()
    from huggingface_hub import hf_hub_download
    from ultralytics import YOLO

    a.out_dir.mkdir(parents=True, exist_ok=True)
    token = Path("/root/.hf_token").read_text().strip()
    pt = a.out_dir / f"{a.arm}.pt"
    shutil.copy(hf_hub_download(REPOS[a.arm], "best.pt", token=token), pt)
    model = YOLO(str(pt))
    head = model.model.model[-1]
    info = {"arm": a.arm, "imgsz": a.imgsz, "names": model.names,
            "model_class": type(model.model).__name__, "head_class": type(head).__name__,
            "end2end": bool(getattr(head, "end2end", False))}
    out = Path(model.export(format="onnx", imgsz=a.imgsz, opset=17, simplify=True,
                            dynamic=False, batch=1, half=False, nms=False))
    onnx_path = a.out_dir / f"{a.arm}.onnx"
    shutil.move(out, onnx_path)
    info["onnx"] = graph_summary(onnx_path)
    if a.arm.startswith("yoloworld"):
        nms_path = a.out_dir / f"{a.arm}_nms.onnx"
        graft_nms(onnx_path, nms_path, iou=0.7, score_thr=a.nms_score_thr, max_out=300)
        info["onnx_nms"] = graph_summary(nms_path)
        info["nms_graft"] = {"plugin": "EfficientNMS_TRT v1", "iou": 0.7,
                             "score_threshold": a.nms_score_thr, "max_output_boxes": 300,
                             "box_coding": 1, "score_activation": 0, "class_agnostic": 0}
    (a.out_dir / f"{a.arm}_export.json").write_text(json.dumps(info, indent=2, default=str))
    print(json.dumps(info, default=str))  # noqa: T201


if __name__ == "__main__":
    main()
