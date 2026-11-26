"""Predict one split with an RTMDet-M arm: a native merged5 dump plus raw per-anchor candidates.

    python predict.py --cfg arm.py --ckpt best.pth --split valid --out valid.json --raw valid_raw.npz

Preprocessing is MMDetection's own test pipeline from the arm config (keep-ratio Resize, Pad bottom-right with 114,
BGR mean/std in the data preprocessor), so it is exactly what val selection saw.

- valid.json: RTMDet's native post-processing (the config's test_cfg: score > 0.001, per-class NMS IoU 0.65,
  max 300 per image, multi-label), in the harness dump format {file_name: [{bbox_xyxy, class_id, confidence}]}.
- valid_raw.npz: every anchor whose best class score > 1e-3, as rows x1 y1 x2 y2 obj p0..p4 in original pixels with
  obj = 1 (RTMDet has no objectness), the layout models/yolox/gap/raw_dump.py writes, so post.py's NMS / Soft-NMS
  variants run on RTMDet unchanged.
- For the --model yolox control (MMDetection's YOLOXHead), the native dump is YOLOX's own predict_by_feat and the raw
  rows carry the real objectness (score = obj * cls, as models/yolox/gap/raw_dump.py).
Class index == merged5 eval id (0 player, 1 ball, 2 referee, 3 rim, 4 number).
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from mmdet.apis import init_detector
from mmengine.dataset import Compose, pseudo_collate

DATA = Path("/workspace/data/merged5")


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--cfg", required=True)
    p.add_argument("--ckpt", required=True)
    p.add_argument("--split", required=True, choices=["valid", "test"])
    p.add_argument("--out", required=True)
    p.add_argument("--raw", required=True)
    p.add_argument("--floor", type=float, default=1e-3)
    a = p.parse_args()
    model = init_detector(a.cfg, a.ckpt, device="cuda:0")
    model.eval()
    pipe = [t for t in model.cfg.test_dataloader.dataset.pipeline if t["type"] != "LoadAnnotations"]
    pipe = Compose(pipe)
    head = model.bbox_head
    coco = json.loads((DATA / a.split / "_annotations.coco.json").read_text())
    dump, raws, names = {}, {}, []
    with torch.no_grad():
        for i, im in enumerate(coco["images"]):
            path = str(DATA / a.split / im["file_name"])
            data = model.data_preprocessor(pseudo_collate([pipe(dict(img_path=path, img_id=i))]), False)
            meta = [s.metainfo for s in data["data_samples"]]
            outs = head(model.extract_feat(data["inputs"]))
            cls_scores, bbox_preds = outs[0], outs[1]
            yolox = len(outs) == 3  # YOLOXHead: (cls, reg, objectness)
            # native: the head's own predict_by_feat with the config's test_cfg (NMS 0.65, max 300)
            res = head.predict_by_feat(*outs, batch_img_metas=meta, rescale=True)[0]
            dump[im["file_name"]] = [
                {"bbox_xyxy": [float(x) for x in b], "class_id": int(c), "confidence": float(s)}
                for b, c, s in zip(res.bboxes.cpu().numpy(), res.labels.cpu().numpy(), res.scores.cpu().numpy(),
                                   strict=True)]
            # raw: decode every anchor exactly as predict_by_feat does, before score filtering and NMS
            sizes = [c.shape[-2:] for c in cls_scores]
            priors = torch.cat(head.prior_generator.grid_priors(sizes, dtype=bbox_preds[0].dtype,
                                                                device=bbox_preds[0].device, with_stride=yolox))
            reg = torch.cat([b[0].permute(1, 2, 0).reshape(-1, 4) for b in bbox_preds])
            sc = torch.cat([c[0].permute(1, 2, 0).reshape(-1, head.cls_out_channels) for c in cls_scores]).sigmoid()
            if yolox:
                boxes = head._bbox_decode(priors, reg)
                obj = torch.cat([o[0].permute(1, 2, 0).reshape(-1) for o in outs[2]]).sigmoid()
            else:
                boxes = head.bbox_coder.decode(priors[:, :2], reg)
                obj = torch.ones_like(sc[:, 0])  # RTMDet has no objectness
            sf = boxes.new_tensor(meta[0]["scale_factor"]).repeat(2)
            boxes = (boxes / sf).cpu().numpy()
            sc, obj = sc.cpu().numpy(), obj.cpu().numpy()
            keep = (sc * obj[:, None]).max(1) > a.floor
            raws[f"r{i}"] = np.concatenate([boxes[keep], obj[keep, None], sc[keep]], 1).astype(np.float32)
            names.append([im["file_name"], im["width"], im["height"]])
    Path(a.out).write_text(json.dumps(dump))
    np.savez_compressed(a.raw, names=json.dumps(names), **raws)
    print("wrote", a.out, len(dump), "images", sum(map(len, dump.values())), "boxes;", a.raw, flush=True)  # noqa: T201


if __name__ == "__main__":
    main()
