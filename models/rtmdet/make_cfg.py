"""Write one RTMDet-M basketball (merged5) config for an arm, from MMDetection's own RTMDet-M COCO config.

    python make_cfg.py --out arm.py --seed 0 --epochs 100 --lr 5e-4 --scale 640 --test-size 640

The published recipe (docs/provenance/configs/rtmdet_m/rtmdet_basketball.py in object-detection-eval, test 0.628) is
--epochs 100 --lr 5e-4 --scale 640: batch 16, stage-2 pipeline for the last 20 epochs, 1000-iter linear warmup, cosine to
0.05x over the second half, EMA, val-selected best checkpoint. This script changes only what the arm sets:

  --scale S       training scale: CachedMosaic / CachedMixUp / RandomCrop / Pad at S, stage-1 RandomResize at 2S, stage-2
                  RandomResize at S (the COCO config's 640 / 1280 / 640 relation, scaled)
  --test-size T   Resize + Pad of the val / test pipeline (val selection and prediction size)
  --lr, --epochs  base lr at batch 16 and schedule length (stage 2 stays the last 20 epochs)
  --model yolox   recipe-swap control: MMDetection's YOLOX-M (model dict, data preprocessor without its batch resize,
                  COCO checkpoint /workspace/yolox_m_coco.pth) trained with this RTMDet recipe. YOLOXL1Hook
                  (yolox_l1_hook.py) turns on YOLOX's L1 loss at the last-20-epoch pipeline switch, as YOLOX does.

Everything is built by walking MMDetection's config objects by transform type, so nothing is copied by hand.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import mmdet
from mmengine.config import Config

DATA = "/workspace/data/merged5/"
CLASSES = ("player", "ball", "referee", "rim", "number")
COCO_CKPT = "/workspace/rtmdet_m_coco.pth"
YOLOX_CKPT = "/workspace/yolox_m_coco.pth"


def rescale(pipeline: list, s: int, resize: int) -> list:
    out = []
    for t in pipeline:
        t = dict(t)
        ty = t["type"]
        if ty in ("CachedMosaic", "CachedMixUp"):
            t["img_scale"] = (s, s)
        elif ty == "RandomResize":
            t["scale"] = (resize, resize)
        elif ty == "RandomCrop":
            t["crop_size"] = (s, s)
        elif ty == "Pad":
            t["size"] = (s, s)
        elif ty == "Resize":
            t["scale"] = (s, s)
        out.append(t)
    return out


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--out", required=True)
    p.add_argument("--seed", type=int, required=True)
    p.add_argument("--epochs", type=int, default=100)
    p.add_argument("--lr", type=float, default=5e-4)
    p.add_argument("--scale", type=int, default=640)
    p.add_argument("--test-size", type=int, default=640)
    p.add_argument("--stage2", type=int, default=20)
    p.add_argument("--val-interval", type=int, default=5)
    p.add_argument("--model", choices=["rtmdet", "yolox"], default="rtmdet")
    a = p.parse_args()

    base = Path(mmdet.__file__).parent / ".mim/configs/rtmdet/rtmdet_m_8xb32-300e_coco.py"
    cfg = Config.fromfile(str(base))
    s, e = a.scale, a.epochs

    cfg.train_pipeline = rescale(cfg.train_pipeline, s, 2 * s)
    cfg.train_pipeline_stage2 = rescale(cfg.train_pipeline_stage2, s, s)
    cfg.test_pipeline = rescale(cfg.test_pipeline, a.test_size, a.test_size)

    meta = dict(classes=CLASSES)
    cfg.train_dataloader.batch_size = 16
    cfg.train_dataloader.num_workers = 8
    cfg.train_dataloader.dataset.update(data_root=DATA, metainfo=meta, ann_file="train/_annotations.coco.json",
                                        data_prefix=dict(img="train/"), pipeline=cfg.train_pipeline)
    for split, dl in (("valid", cfg.val_dataloader), ("test", cfg.test_dataloader)):
        dl.batch_size = 5
        dl.num_workers = 8
        dl.dataset.update(data_root=DATA, metainfo=meta, ann_file=f"{split}/_annotations.coco.json",
                          data_prefix=dict(img=f"{split}/"), pipeline=cfg.test_pipeline)
    cfg.val_evaluator.ann_file = DATA + "valid/_annotations.coco.json"
    cfg.test_evaluator.ann_file = DATA + "test/_annotations.coco.json"

    if a.model == "yolox":
        ycfg = Config.fromfile(str(Path(mmdet.__file__).parent / ".mim/configs/yolox/yolox_m_8xb8-300e_coco.py"))
        cfg.model = ycfg.model
        cfg.model.data_preprocessor.pop("batch_augments", None)  # RTMDet recipe: no batch-level random resize
        cfg.model.test_cfg.update(score_thr=0.001, max_per_img=300)  # RTMDet's test_cfg values
    cfg.model.bbox_head.num_classes = len(CLASSES)
    cfg.load_from = YOLOX_CKPT if a.model == "yolox" else COCO_CKPT
    cfg.optim_wrapper.optimizer.lr = a.lr
    cfg.train_cfg = dict(type="EpochBasedTrainLoop", max_epochs=e, val_interval=a.val_interval,
                         dynamic_intervals=[(e - a.stage2, 1)])
    cfg.param_scheduler = [
        dict(type="LinearLR", start_factor=1.0e-5, by_epoch=False, begin=0, end=1000),
        dict(type="CosineAnnealingLR", eta_min=a.lr * 0.05, begin=e // 2, end=e, T_max=e // 2, by_epoch=True,
             convert_to_iter_based=True),
    ]
    cfg.default_hooks.checkpoint = dict(type="CheckpointHook", interval=a.val_interval, max_keep_ckpts=1,
                                        save_best="coco/bbox_mAP", rule="greater")
    cfg.custom_hooks = [
        dict(type="EMAHook", ema_type="ExpMomentumEMA", momentum=0.0002, update_buffers=True, priority=49),
        dict(type="PipelineSwitchHook", switch_epoch=e - a.stage2, switch_pipeline=cfg.train_pipeline_stage2),
    ]
    if a.model == "yolox":  # YOLOX turns its L1 loss on with the no-mosaic tail (models/rtmdet/yolox_l1_hook.py)
        cfg.custom_hooks.append(dict(type="YOLOXL1Hook", switch_epoch=e - a.stage2))
        cfg.custom_imports = dict(imports=["yolox_l1_hook"], allow_failed_imports=False)
    cfg.randomness = dict(seed=a.seed, deterministic=False)
    cfg.auto_scale_lr = dict(enable=False, base_batch_size=16)
    cfg.dump(a.out)
    print("wrote", a.out, "seed", a.seed, "epochs", e, "lr", a.lr, "scale", s, "test", a.test_size, "model", a.model)  # noqa: T201


if __name__ == "__main__":
    main()
