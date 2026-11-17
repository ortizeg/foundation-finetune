"""Cache processor outputs (and frozen-backbone tokens) so training never waits on the
slow numpy Owlv2ImageProcessor.

  python cache.py --data /workspace/data/merged5 --out /workspace/cache [--tokens]

Writes <out>/<split>_pix.npy (fp16, [n,3,S,S] (S=1008 for large/14)); train holds every image twice:
rows [0,n) original, [n,2n) horizontally flipped (flipped BEFORE the processor pads,
so padding stays bottom/right as at inference). With --tokens also writes
<out>/<split>_tok.npy (fp16, [rows, 5184, 1024]) from the pretrained fp32 backbone,
which is all the `peft` arm needs (backbone frozen => tokens are constant).
"""

from __future__ import annotations

import argparse
import sys
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageOps

sys.path.insert(0, str(Path(__file__).parent))
import owl  # noqa: E402

_PROC = None


def _init():
    global _PROC
    from transformers import Owlv2Processor

    torch.set_num_threads(1)
    _PROC = Owlv2Processor.from_pretrained(owl.MODEL_ID)


def _pix(args):
    path, flip = args
    im = Image.open(path).convert("RGB")
    if flip:
        im = ImageOps.mirror(im)
    return _PROC(images=im, return_tensors="np")["pixel_values"][0].astype(np.float16)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", type=Path, default=Path("/workspace/data/merged5"))
    ap.add_argument("--out", type=Path, default=Path("/workspace/cache"))
    ap.add_argument("--splits", nargs="+", default=["train", "valid"])
    ap.add_argument("--tokens", action="store_true")
    ap.add_argument("--prefix-layers", type=int, default=0,
                    help="round 2 mid: also cache hidden states after the first N (frozen) ViT layers")
    ap.add_argument("--workers", type=int, default=6)
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    for split in a.splits:
        items = owl.load_split(a.data / split / "_annotations.coco.json")
        jobs = [(a.data / split / f, False) for f, *_ in items]
        if split == "train":
            jobs += [(a.data / split / f, True) for f, *_ in items]
        pix_path = a.out / f"{split}_pix.npy"
        if not pix_path.exists():
            mm = None
            with Pool(a.workers, initializer=_init) as pool:
                for i, arr in enumerate(pool.imap(_pix, jobs, chunksize=4)):
                    if mm is None:  # 960 for base/16, 1008 for large/14
                        mm = np.lib.format.open_memmap(pix_path, mode="w+", dtype=np.float16,
                                                       shape=(len(jobs), *arr.shape))
                    mm[i] = arr
                    if i % 100 == 0:
                        print(f"{split} pix {i}/{len(jobs)}", flush=True)
            mm.flush()
            del mm
        if a.prefix_layers:
            cache_prefix(pix_path, a.out / f"{split}_h{a.prefix_layers}.npy", a.prefix_layers)
        if a.tokens:
            tok_path = a.out / f"{split}_tok.npy"
            if tok_path.exists():
                continue
            torch.backends.cuda.matmul.allow_tf32 = True
            _, model = owl.load()
            model.eval()
            pix = np.load(pix_path, mmap_mode="r")
            tm = None
            with torch.no_grad():
                for i in range(0, len(pix), 4):
                    x = torch.from_numpy(np.ascontiguousarray(pix[i:i + 4])).cuda().float()
                    t = owl.backbone_tokens(model, x).half().cpu().numpy()
                    if tm is None:
                        tm = np.lib.format.open_memmap(tok_path, mode="w+", dtype=np.float16,
                                                       shape=(len(pix), *t.shape[1:]))
                    tm[i:i + len(t)] = t
                    if i % 100 == 0:
                        print(f"{split} tok {i}/{len(pix)}", flush=True)
            tm.flush()
            del model
            torch.cuda.empty_cache()


def cache_prefix(pix_path: Path, out_path: Path, n: int) -> None:
    """fp32 forward of the frozen prefix, stored fp16 (as the peft tokens)."""
    if out_path.exists():
        return
    torch.backends.cuda.matmul.allow_tf32 = True
    _, model = owl.load()
    model.eval()
    pix = np.load(pix_path, mmap_mode="r")
    hm = None
    with torch.no_grad():
        for i in range(0, len(pix), 4):
            x = torch.from_numpy(np.ascontiguousarray(pix[i:i + 4])).cuda().float()
            h = owl.vision_prefix(model, x, n).half().cpu().numpy()
            if hm is None:
                hm = np.lib.format.open_memmap(str(out_path) + ".tmp.npy", mode="w+", dtype=np.float16,
                                               shape=(len(pix), *h.shape[1:]))
            hm[i:i + len(h)] = h
            if i % 100 == 0:
                print(f"{out_path.name} {i}/{len(pix)}", flush=True)
    hm.flush()
    del hm, model
    Path(str(out_path) + ".tmp.npy").rename(out_path)
    torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
