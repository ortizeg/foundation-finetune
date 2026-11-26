"""Convert the official Megvii COCO yolox_m.pth to MMDetection 3.3.0's YOLOX-M layout, and check the conversion.

    python convert_yolox.py --src yolox_m.pth --dst yolox_m_coco.pth [--check-yolox-src /workspace/YOLOX_official]

MMDetection never released a YOLOX-M checkpoint (its model zoo has tiny / S / L / X only), so the recipe-swap control
(make_cfg.py --model yolox) starts from the same COCO weights our YOLOX runs fine-tune from (release 0.1.1rc0,
sha256 60076992...; both Apache-2.0). The two implementations are the same network with different module names:

  backbone.backbone.stem / dark{2..5}   -> backbone.stem / stage{1..4}
  backbone.{lateral_conv0, reduce_conv1} -> neck.reduce_layers.{0,1}
  backbone.{C3_p4, C3_p3}                -> neck.top_down_blocks.{0,1}
  backbone.{bu_conv2, bu_conv1}          -> neck.downsamples.{0,1}
  backbone.{C3_n3, C3_n4}                -> neck.bottom_up_blocks.{0,1}
  head.stems                             -> neck.out_convs
  head.{cls,reg}_convs                   -> bbox_head.multi_level_{cls,reg}_convs
  head.{cls,reg,obj}_preds               -> bbox_head.multi_level_conv_{cls,reg,obj}
  CSPLayer conv1 / conv2 / conv3 / m     -> main_conv / short_conv / final_conv / blocks

Checks: every key maps to an existing MMDetection key with the same shape and none is left over; with
--check-yolox-src, the official model and the converted MMDetection model give the same objectness and class scores on
the same input (max abs diff printed; must be < 1e-3).
"""

from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path

import torch

NECK = {"lateral_conv0": "reduce_layers.0", "reduce_conv1": "reduce_layers.1", "C3_p4": "top_down_blocks.0",
        "C3_p3": "top_down_blocks.1", "bu_conv2": "downsamples.0", "bu_conv1": "downsamples.1",
        "C3_n3": "bottom_up_blocks.0", "C3_n4": "bottom_up_blocks.1"}
CSP = {"conv1": "main_conv", "conv2": "short_conv", "conv3": "final_conv", "m": "blocks"}
HEAD = {"cls_convs": "multi_level_cls_convs", "reg_convs": "multi_level_reg_convs", "cls_preds": "multi_level_conv_cls",
        "reg_preds": "multi_level_conv_reg", "obj_preds": "multi_level_conv_obj"}


def csp(rest: str) -> str:
    """Rename the first segment of a key inside a CSPLayer (Bottleneck / SPP convs below it keep their names)."""
    first, _, tail = rest.partition(".")
    return CSP[first] + "." + tail


def map_key(k: str) -> str:
    if k.startswith("backbone.backbone.stem."):
        return "backbone.stem." + k[len("backbone.backbone.stem."):]
    m = re.match(r"backbone\.backbone\.dark(\d)\.(\d)\.(.*)", k)
    if m:
        d, i, rest = int(m[1]), int(m[2]), m[3]
        is_csp = (d < 5 and i == 1) or (d == 5 and i == 2)  # dark2-4: [conv, CSP]; dark5: [conv, SPP, CSP]
        return f"backbone.stage{d - 1}.{i}." + (csp(rest) if is_csp else rest)
    m = re.match(r"backbone\.(\w+?)\.(.*)", k)
    if m and m[1] in NECK:
        return f"neck.{NECK[m[1]]}." + (csp(m[2]) if m[1].startswith("C3") else m[2])
    m = re.match(r"head\.stems\.(.*)", k)
    if m:
        return "neck.out_convs." + m[1]
    m = re.match(r"head\.(\w+?)\.(.*)", k)
    if m and m[1] in HEAD:
        return f"bbox_head.{HEAD[m[1]]}.{m[2]}"
    raise KeyError(k)


def mmdet_model():
    import mmdet
    from mmdet.registry import MODELS
    from mmdet.utils import register_all_modules
    from mmengine.config import Config

    register_all_modules()
    cfg = Config.fromfile(str(Path(mmdet.__file__).parent / ".mim/configs/yolox/yolox_m_8xb8-300e_coco.py"))
    return MODELS.build(cfg.model)


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--src", required=True)
    p.add_argument("--dst", required=True)
    p.add_argument("--check-yolox-src", help="official YOLOX source tree, for the output-equivalence check")
    a = p.parse_args()
    src = torch.load(a.src, map_location="cpu")["model"]
    out = {map_key(k): v for k, v in src.items()}
    model = mmdet_model().eval()
    ref = model.state_dict()
    missing = sorted(set(ref) - set(out))
    extra = sorted(set(out) - set(ref))
    bad = [k for k in out if k in ref and out[k].shape != ref[k].shape]
    assert not extra and not bad, (extra[:5], bad[:5])
    # mmdet buffers absent from the official checkpoint are BN num_batches_tracked only
    assert all(k.endswith("num_batches_tracked") for k in missing), missing[:5]
    model.load_state_dict(out, strict=False)
    torch.save({"state_dict": out, "meta": {"source": "Megvii yolox_m.pth 0.1.1rc0, converted by convert_yolox.py"}},
               a.dst)
    print("converted", len(out), "tensors; mmdet buffers not in source:", len(missing))  # noqa: T201
    if not a.check_yolox_src:
        return
    sys.path.insert(0, a.check_yolox_src)
    from yolox.models import YOLOPAFPN, YOLOX, YOLOXHead

    off = YOLOX(YOLOPAFPN(0.67, 0.75, act="silu"), YOLOXHead(80, 0.75, act="silu")).eval()
    for mod in off.modules():  # official Exp.get_model() -> init_yolo: every BN gets eps 1e-3, momentum 0.03
        if isinstance(mod, torch.nn.BatchNorm2d):
            mod.eps, mod.momentum = 1e-3, 0.03
    off.load_state_dict(src)
    torch.manual_seed(0)
    x = torch.rand(1, 3, 640, 640) * 255
    with torch.no_grad():
        o = off(x)  # eval: (1, N, 85) = decoded box, obj sigmoid, cls sigmoid, levels in stride order
        cls, reg, obj = model.bbox_head(model.neck(model.backbone(x)))
    flat = lambda ts: torch.cat([t[0].permute(1, 2, 0).reshape(-1, t.shape[1]) for t in ts])  # noqa: E731
    d_obj = (flat(obj).sigmoid()[:, 0] - o[0, :, 4]).abs().max().item()
    d_cls = (flat(cls).sigmoid() - o[0, :, 5:]).abs().max().item()
    print(f"equivalence: max |obj diff| {d_obj:.2e}  max |cls diff| {d_cls:.2e}")  # noqa: T201
    assert d_obj < 1e-3 and d_cls < 1e-3, "converted model does not match the official one"
    print("EQUIVALENCE OK")  # noqa: T201


if __name__ == "__main__":
    main()
