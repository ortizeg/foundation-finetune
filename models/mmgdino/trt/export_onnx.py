"""Export the deployable MM-GDINO graph (deploy.py) to ONNX, after checking it against the
stock HF forward + mmgd.decode on a real image. Optionally dump PyTorch fp32 predictions of
the same graph over `valid` (the reference for the TRT accuracy check at identical input).

    python export_onnx.py --ckpt ortizeg/ffm-mmgdino-peft --out /workspace/trt/mmgdino.onnx \
        [--ref-valid /workspace/trt/pt_fp32_valid.json]
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from pathlib import Path

import torch
from PIL import Image

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent))
from deploy import MAX_SIZE, SHORT, H, W, Deploy  # noqa: E402
from mmgd import class_token_map, decode, text_inputs, to_tensor  # noqa: E402

DATA = Path("/workspace/data/merged5")


def to_dets(xyxy, scores, labels, size, thr):
    w, h = size
    keep = scores[0] >= thr
    b = xyxy[0][keep].float() * torch.tensor([w, h, w, h], device=xyxy.device)
    return [{"bbox_xyxy": [round(v, 2) for v in bb], "class_id": int(c), "confidence": round(float(s), 5)}
            for bb, c, s in zip(b.tolist(), labels[0][keep].tolist(), scores[0][keep].tolist())]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--ref-valid", type=Path)
    ap.add_argument("--opset", type=int, default=17)
    ap.add_argument("--no-sim", action="store_true")
    ap.add_argument("--msda", default="grid_sample", choices=["grid_sample", "gather", "plugin"])
    ap.add_argument("--no-fold", action="store_true", help="disable torch.onnx constant folding")
    ap.add_argument("--export-device", default="cuda", help="device for the trace/export")
    a = ap.parse_args()

    from transformers import AutoTokenizer, MMGroundingDinoForObjectDetection

    dev = torch.device("cuda")
    tok = AutoTokenizer.from_pretrained(a.ckpt)
    model = MMGroundingDinoForObjectDetection.from_pretrained(a.ckpt).to(dev).eval()

    img_path = sorted((DATA / "valid").glob("*.jpg"))[0]
    img = Image.open(img_path).convert("RGB")
    px = to_tensor(img, SHORT, MAX_SIZE).unsqueeze(0).to(dev)
    assert px.shape[-2:] == (H, W), px.shape

    # 1) stock HF forward + mmgd.decode (fp32, same unpadded input)
    with torch.no_grad():
        txt = text_inputs(tok, 1, dev)
        o = model(pixel_values=px, pixel_mask=torch.ones(1, H, W, dtype=torch.long, device=dev), **txt)
        cmap = class_token_map(txt["input_ids"], o.logits.shape[-1])
        ref = decode(o.logits, o.pred_boxes, cmap, [img.size], 0.0)[0]

    # 2) deploy graph in PyTorch
    net = Deploy(model, tok, msda=a.msda).eval()
    with torch.no_grad():
        xyxy, sc, lb = net(px)
    got = to_dets(xyxy, sc, lb, img.size, 0.0)
    ds = max(abs(r["confidence"] - g["confidence"]) for r, g in zip(ref, got))
    db = max(abs(x - y) for r, g in zip(ref, got) for x, y in zip(r["bbox_xyxy"], g["bbox_xyxy"]))
    same_cls = sum(r["class_id"] == g["class_id"] for r, g in zip(ref, got))
    print(json.dumps({"check_image": img_path.name, "max_score_diff": ds, "max_box_diff_px": db,  # noqa: T201
                      "class_match_of_300": same_cls, "top5": got[:5]}))

    # 3) export
    a.out.parent.mkdir(parents=True, exist_ok=True)
    raw = a.out.with_suffix(".raw.onnx")
    t0 = time.time()
    xnet, xpx = (net, px) if a.export_device == "cuda" else (net.to(a.export_device), px.to(a.export_device))
    with torch.no_grad():
        torch.onnx.export(xnet, (xpx,), str(raw), opset_version=a.opset, input_names=["pixel_values"],
                          output_names=["boxes", "scores", "labels"], do_constant_folding=not a.no_fold,
                          custom_opsets={"trt": 1} if a.msda == "plugin" else None)
    net = xnet.to(dev)
    print(f"exported {raw} in {time.time() - t0:.0f}s, {raw.stat().st_size / 1e6:.0f} MB")  # noqa: T201
    if a.no_sim:
        raw.rename(a.out)
    else:
        t0 = time.time()
        r = subprocess.run([sys.executable, "-m", "onnxsim", str(raw), str(a.out)], capture_output=True,
                           text=True, timeout=1800)
        print(r.stdout[-1500:], r.stderr[-1500:])  # noqa: T201
        if r.returncode != 0 or not a.out.exists():
            print("onnxsim failed; using raw export")  # noqa: T201
            raw.rename(a.out)
        print(f"simplify {time.time() - t0:.0f}s")  # noqa: T201

    # 4) optional PyTorch fp32 reference dump over valid at the engine's exact input
    if a.ref_valid:
        coco = json.loads((DATA / "valid" / "_annotations.coco.json").read_text())
        dump = {}
        with torch.no_grad():
            for im in coco["images"]:
                img = Image.open(DATA / "valid" / im["file_name"]).convert("RGB")
                x = to_tensor(img, SHORT, MAX_SIZE).unsqueeze(0).to(dev)
                dump[im["file_name"]] = to_dets(*net(x), img.size, 0.01)
        a.ref_valid.write_text(json.dumps(dump))
        print(f"wrote {a.ref_valid}")  # noqa: T201


if __name__ == "__main__":
    main()
