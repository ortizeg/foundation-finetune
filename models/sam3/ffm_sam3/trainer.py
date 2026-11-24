"""Upstream SAM 3 Trainer plus val-based checkpoint selection and early stopping.

Upstream's trainer has no "best checkpoint" logic that works for detection
(``PredictionDumper`` exposes no ``is_better``, so ``save_best_meters`` never
fires) and its full checkpoints carry optimizer state (~10 GB for the full arm).
This subclass, after every val pass, reads the val COCO mAP@50:95 the upstream
meter just wrote to ``val_stats.json`` and, when it improves, saves the model's
*trainable* tensors (plus buffers) to ``<save_dir>/best.pt``. Training stops
once ``patience`` consecutive val passes fail to improve.

That val mAP is upstream's pycocotools number on merged5 ``valid`` (top-300
boxes); it drives selection only. Reported numbers come from our own dumps
scored by object-detection-eval.
"""

from __future__ import annotations

import json
import logging
import os

import torch
from sam3.train.trainer import Trainer, unwrap_ddp_if_wrapped


class FFMTrainer(Trainer):
    def __init__(self, *, ffm: dict | None = None, **kwargs):
        ffm = dict(ffm or {})
        self.ffm_patience = int(ffm.get("patience", 5))
        self.ffm_metric_suffix = ffm.get("metric_suffix", "coco_eval_bbox_AP")
        self.ffm_best = -1.0
        self.ffm_best_epoch = -1
        self.ffm_bad = 0
        self.ffm_history: list[dict] = []
        self.ffm_stopped = False
        super().__init__(**kwargs)

    def _ffm_save_best(self, ap: float) -> None:
        model = unwrap_ddp_if_wrapped(self.model)
        trainable = {n for n, p in model.named_parameters() if p.requires_grad}
        all_params = {n for n, _ in model.named_parameters()}
        sd = {k: v.detach().cpu() for k, v in model.state_dict().items()
              if k in trainable or k not in all_params}  # trainable params + buffers
        os.makedirs(self.checkpoint_conf.save_dir, exist_ok=True)
        path = os.path.join(self.checkpoint_conf.save_dir, "best.pt")
        torch.save({"model": sd, "epoch": self.epoch + 1, "val_AP": ap}, path + ".tmp")
        os.replace(path + ".tmp", path)
        logging.info(f"[ffm] saved {len(sd)} tensors to {path}")

    def run_val(self):
        if self.ffm_stopped:  # run() re-validates the unchanged model after the loop
            return
        super().run_val()
        if self.distributed_rank != 0 or self.mode != "train":
            return
        with open(os.path.join(self.logging_conf.log_dir, "val_stats.json")) as f:
            last = json.loads(f.readlines()[-1])
        aps = [v for k, v in last.items() if k.endswith(self.ffm_metric_suffix)]
        if not aps:
            logging.warning(f"[ffm] no *{self.ffm_metric_suffix} in val stats: {list(last)}")
            return
        ap = float(aps[0])
        epoch = self.epoch + 1  # epochs completed
        improved = ap > self.ffm_best
        self.ffm_history.append({"epoch": epoch, "val_AP": ap, "improved": improved})
        if improved:
            self.ffm_best, self.ffm_best_epoch, self.ffm_bad = ap, epoch, 0
            self._ffm_save_best(ap)
        else:
            self.ffm_bad += 1
        logging.info(f"[ffm] epoch {epoch} val mAP@50:95 {ap:.4f} "
                     f"(best {self.ffm_best:.4f} @ {self.ffm_best_epoch}, bad {self.ffm_bad})")
        with open(os.path.join(self.logging_conf.log_dir, "ffm_selection.json"), "w") as f:
            json.dump({"best_val_AP": self.ffm_best, "best_epoch": self.ffm_best_epoch,
                       "history": self.ffm_history}, f, indent=2)
        if self.ffm_bad >= self.ffm_patience and self.epoch + 1 < self.max_epochs:
            logging.info(f"[ffm] early stop: {self.ffm_patience} val passes without improvement")
            # run_train increments epoch after this and exits the loop.
            self.ffm_stopped = True
            self.epoch = self.max_epochs - 1
