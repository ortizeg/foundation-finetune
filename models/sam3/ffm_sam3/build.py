"""Model construction for the two SAM 3 arms.

``build_model`` is the trainer's ``model._target_``. It builds the upstream SAM 3
image model (box-only: segmentation head off, as in upstream's RF100-VL recipe),
loads the gated ``facebook/sam3`` checkpoint, and applies the arm's freeze:

- ``peft``: the Perception Encoder is frozen, i.e. the ViT trunk
  (``backbone.vision_backbone.trunk``, 446M) and the text transformer
  (``backbone.language_backbone.encoder``, 353M). Everything after them trains:
  the vision neck convs, the text resizer projection, the fusion encoder, the
  DETR decoder, the presence head, the dot-product scoring head and the geometry
  encoder (about 38.5M, 4.6% of 838M).
- ``full``: nothing frozen (upstream's full fine-tune).
- ``mid`` (round 2, E4): ``peft`` + the last 8 of the 32 ViT trunk blocks (layer decay as
  upstream); the text encoder stays frozen.

``load_finetuned`` rebuilds a model for prediction and overlays a ``best.pt``
written by :class:`ffm_sam3.trainer.FFMTrainer` (which holds only the trainable
tensors for ``peft`` and every tensor for ``full``).
"""

from __future__ import annotations

import logging

import torch

def patch_vit_mlp(fused_dtype: torch.dtype | None = None) -> None:
    """Make the ViT MLP trainable (and T4-friendly).

    Since the SAM 3.1 release upstream's ``vitdet.Mlp.forward`` always calls
    ``perflib.fused.addmm_act``, which raises ``Expected grad to be disabled`` when
    autograd is on and hard-codes a bf16 GEMM. So upstream's own trainer cannot run
    a forward pass through the image trunk in train mode. Patch: with grad enabled
    use the plain ``act(fc1(x))``; with grad disabled keep the fused kernel, in
    ``fused_dtype`` (default: bf16 where supported, else fp16, e.g. on a T4).
    """
    import sam3.model.vitdet as vitdet

    if getattr(vitdet, "_ffm_patched", False):
        return
    if fused_dtype is None:
        bf16_ok = torch.cuda.is_available() and torch.cuda.is_bf16_supported()
        fused_dtype = torch.bfloat16 if bf16_ok else torch.float16
    op = torch.ops.aten._addmm_activation

    def addmm_act(activation, linear, mat1):
        if torch.is_grad_enabled():
            return activation()(linear(mat1))
        bias = linear.bias.detach().to(fused_dtype)
        weight = linear.weight.detach().to(fused_dtype)
        flat = mat1.to(fused_dtype).reshape(-1, mat1.shape[-1])
        use_gelu = activation in (torch.nn.functional.gelu, torch.nn.GELU)
        assert use_gelu or activation in (torch.nn.functional.relu, torch.nn.ReLU), activation
        y = op(bias, flat, weight.t(), beta=1, alpha=1, use_gelu=use_gelu)
        return y.view(mat1.shape[:-1] + (y.shape[-1],))

    vitdet.addmm_act = addmm_act
    vitdet._ffm_patched = True
    logging.info(f"[ffm] patched vitdet.addmm_act (grad path unfused, fused dtype {fused_dtype})")


FROZEN_PREFIXES = {
    "peft": ("backbone.vision_backbone.trunk.", "backbone.language_backbone.encoder."),
    "mid": ("backbone.vision_backbone.trunk.", "backbone.language_backbone.encoder."),
    "full": (),
}
# Round 2 E4 ``mid``: the ``peft`` freeze, but the LAST ``MID_TRAIN_BLOCKS`` ViT trunk blocks
# (and any trunk params applied after the blocks, e.g. a final norm) train again, at upstream's
# vision-backbone lr with its layer-wise decay (the config's layer_decay_param_modifier).
MID_TRAIN_BLOCKS = 8
TRUNK = "backbone.vision_backbone.trunk."


def _mid_trainable(name: str, n_blocks: int) -> bool:
    if not name.startswith(TRUNK):
        return False
    rest = name[len(TRUNK):]
    if rest.startswith("blocks."):
        return int(rest.split(".")[1]) >= n_blocks - MID_TRAIN_BLOCKS
    return rest.startswith(("ln_post", "norm."))  # post-block trunk params only


def apply_freeze(model: torch.nn.Module, arm: str) -> dict[str, int]:
    prefixes = FROZEN_PREFIXES[arm]
    n_blocks = 1 + max((int(n[len(TRUNK):].split(".")[1]) for n, _ in model.named_parameters()
                        if n.startswith(TRUNK + "blocks.")), default=-1)
    for name, p in model.named_parameters():
        train = not name.startswith(prefixes)
        if arm == "mid" and _mid_trainable(name, n_blocks):
            train = True
        p.requires_grad_(train)
    if arm == "mid":
        tr_trunk = sorted({n[len(TRUNK):].split(".")[0] + ("." + n[len(TRUNK):].split(".")[1]
                           if n[len(TRUNK):].startswith("blocks.") else "")
                           for n, p in model.named_parameters() if n.startswith(TRUNK) and p.requires_grad})
        logging.info(f"[ffm] mid: {n_blocks} trunk blocks, trainable trunk parts: {tr_trunk}")
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    logging.info(f"[ffm] arm={arm} trainable={trainable:,} total={total:,} "
                 f"({100 * trainable / total:.2f}%)")
    return {"trainable": trainable, "total": total}


def build_model(arm: str = "full", checkpoint_path: str | None = None, load_from_hf: bool = True,
                **kwargs) -> torch.nn.Module:
    from sam3.model_builder import build_sam3_image_model

    patch_vit_mlp()
    kwargs.setdefault("enable_segmentation", False)
    model = build_sam3_image_model(checkpoint_path=checkpoint_path,
                                   load_from_HF=load_from_hf and checkpoint_path is None, **kwargs)
    apply_freeze(model, arm)
    return model


def load_finetuned(ckpt: str | None, device: str = "cuda") -> torch.nn.Module:
    """Base SAM 3 (zero-shot) when ``ckpt`` is None, else base + fine-tuned tensors."""
    from sam3.model_builder import build_sam3_image_model

    patch_vit_mlp()
    model = build_sam3_image_model(device=device, eval_mode=True, enable_segmentation=False)
    if ckpt:
        sd = torch.load(ckpt, map_location="cpu", weights_only=False)
        sd = sd.get("model", sd)
        missing, unexpected = model.load_state_dict(sd, strict=False)
        assert not unexpected, f"unexpected keys in {ckpt}: {unexpected[:10]}"
        logging.info(f"[ffm] loaded {len(sd)} tensors from {ckpt} ({len(missing)} left at base)")
    return model.to(device).eval()
