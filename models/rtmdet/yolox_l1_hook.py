"""YOLOXL1Hook: turn on YOLOX's extra L1 box loss from a given epoch (the recipe-swap control, make_cfg.py --model yolox).

MMDetection's YOLOXModeSwitchHook does this too, but it also switches the pipeline through MultiImageMixDataset's skip
keys, which RTMDet's cached-mosaic pipeline doesn't use. So the RTMDet recipe keeps its PipelineSwitchHook, and this hook
sets bbox_head.use_l1 at the same epoch (before_train_epoch, runner.epoch >= switch_epoch, as PipelineSwitchHook).
"""

from mmengine.hooks import Hook
from mmengine.model import is_model_wrapper
from mmdet.registry import HOOKS


@HOOKS.register_module()
class YOLOXL1Hook(Hook):
    def __init__(self, switch_epoch: int) -> None:
        self.switch_epoch = switch_epoch

    def before_train_epoch(self, runner) -> None:
        model = runner.model.module if is_model_wrapper(runner.model) else runner.model
        if runner.epoch >= self.switch_epoch and not model.bbox_head.use_l1:
            model.bbox_head.use_l1 = True
            runner.logger.info("YOLOXL1Hook: L1 loss on")
