"""cv2 re-implementation of transformers' Owlv2ImageProcessor (4.51.3) for one image.

HF path (numpy/scipy, ~600 ms/frame on the T4 box's CPU for 1920x1080):
  /255 -> pad bottom/right to square with 0.5 -> skimage-style resize to 1008
  (Gaussian anti-alias, sigma=(factor-1)/2, scipy 'mirror' border, truncate 4 sigma;
  then ndi.zoom order=1, grid_mode=True) -> clip to input range -> CLIP mean/std.

Here: the same steps with cv2. scipy 'mirror' == cv2 BORDER_REFLECT_101; zoom with
grid_mode=True == cv2 INTER_LINEAR (half-pixel centres); kernel radius = int(4*sigma+0.5)
like scipy. Only the outermost output pixels can differ (border interpolation).
"""

from __future__ import annotations

import cv2
import numpy as np

SIZE = 1008
MEAN = np.array([0.48145466, 0.4578275, 0.40821073], dtype=np.float32)
STD = np.array([0.26862954, 0.26130258, 0.27577711], dtype=np.float32)


def preprocess(rgb: np.ndarray, size: int = SIZE) -> np.ndarray:
    """HWC uint8 RGB -> (1, 3, size, size) float32, normalised."""
    h, w = rgb.shape[:2]
    s = max(h, w)
    x = np.full((s, s, 3), 0.5, dtype=np.float32)
    x[:h, :w] = rgb.astype(np.float32) * (1.0 / 255.0)
    f = s / size
    sigma = max(0.0, (f - 1) / 2)
    if sigma > 0:
        r = int(4.0 * sigma + 0.5)
        x = cv2.GaussianBlur(x, (2 * r + 1, 2 * r + 1), sigmaX=sigma, sigmaY=sigma,
                             borderType=cv2.BORDER_REFLECT_101)
    x = cv2.resize(x, (size, size), interpolation=cv2.INTER_LINEAR)
    np.clip(x, 0.0, 1.0, out=x)  # HF clips to the input range ([0, 1] here)
    x = (x - MEAN) / STD
    return np.ascontiguousarray(x.transpose(2, 0, 1)[None])
