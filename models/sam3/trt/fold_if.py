"""Inline every ONNX ``If`` whose condition is fixed for the static 1x3x1008x1008 input.

    python models/sam3/trt/fold_if.py in.onnx out.onnx

The TorchScript exporter emits ``If`` nodes for ``squeeze(dim)`` (cond: ``shape[dim] == 1``)
inside nn.MultiheadAttention and the decoder, plus two in the ViT trunk. TensorRT 10.3
rejects them because the two branches have different ranks, and onnxsim crashes on this
graph (``eraseOutput`` assertion). With a static input every condition is a constant, so this
evaluates the conditions once with ONNX Runtime (CPU, zero input) and splices the taken branch
into the main graph. Iterates until no ``If`` is left.
"""

from __future__ import annotations

import sys

import numpy as np
import onnx
from onnx import helper, numpy_helper


def cond_values(model: onnx.ModelProto, names: list[str]) -> dict[str, bool]:
    import onnxruntime as ort

    inits = {i.name: numpy_helper.to_array(i) for i in model.graph.initializer}
    consts = {}
    for n in model.graph.node:
        if n.op_type == "Constant":
            consts[n.output[0]] = numpy_helper.to_array(n.attribute[0].t)
    out, todo = {}, []
    for nm in names:
        if nm in inits:
            out[nm] = bool(inits[nm].reshape(-1)[0])
        elif nm in consts:
            out[nm] = bool(consts[nm].reshape(-1)[0])
        else:
            todo.append(nm)
    if todo:
        m = onnx.ModelProto()
        m.CopyFrom(model)
        existing = {o.name for o in m.graph.output}
        for nm in todo:
            if nm not in existing:
                m.graph.output.append(helper.make_tensor_value_info(nm, onnx.TensorProto.BOOL, None))
        so = ort.SessionOptions()
        so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_DISABLE_ALL
        sess = ort.InferenceSession(m.SerializeToString(), so, providers=["CPUExecutionProvider"])
        feeds = {i.name: np.zeros([d.dim_value for d in i.type.tensor_type.shape.dim], np.float32)
                 for i in m.graph.input if i.name not in {x.name for x in m.graph.initializer}}
        for nm, v in zip(todo, sess.run(todo, feeds)):
            out[nm] = bool(np.asarray(v).reshape(-1)[0])
    return out


def inline(model: onnx.ModelProto) -> int:
    g = model.graph
    ifs = [n for n in g.node if n.op_type == "If"]
    if not ifs:
        return 0
    vals = cond_values(model, [n.input[0] for n in ifs])
    new_nodes = []
    for n in g.node:
        if n.op_type != "If":
            new_nodes.append(n)
            continue
        branch = next(a.g for a in n.attribute
                      if a.name == ("then_branch" if vals[n.input[0]] else "else_branch"))
        pre = n.name.replace("/", "_") + "__"
        local = {o for bn in branch.node for o in bn.output}
        ren = lambda s: pre + s if s in local else s  # noqa: E731
        for bn in branch.node:
            c = onnx.NodeProto()
            c.CopyFrom(bn)
            c.name = pre + bn.name
            del c.input[:]
            c.input.extend(ren(s) for s in bn.input)
            del c.output[:]
            c.output.extend(ren(s) for s in bn.output)
            new_nodes.append(c)
        for bo, no in zip(branch.output, n.output):
            new_nodes.append(helper.make_node("Identity", [ren(bo.name)], [no], name=pre + "out_" + no))
    del g.node[:]
    g.node.extend(new_nodes)
    return len(ifs)


def main() -> None:
    src, dst = sys.argv[1], sys.argv[2]
    model = onnx.load(src)
    total = 0
    while (k := inline(model)):
        total += k
        print(f"inlined {k} If nodes")  # noqa: T201
    print(f"total {total}; nodes {len(model.graph.node)}")  # noqa: T201
    onnx.save(model, dst)


if __name__ == "__main__":
    main()
