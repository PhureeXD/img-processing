"""Image loading, colour-space fixes, CLAHE, denoising, and normalisation.

All functions operate on ``uint8 BGR`` arrays (OpenCV's native layout) unless a
docstring says otherwise. Keep this convention so Student 2/3 modules can chain
onto our output without having to guess channel order.
"""

from __future__ import annotations

from pathlib import Path
from typing import Tuple

import cv2
import numpy as np

IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)


def load_and_resize(
    img_path: str | Path,
    size: Tuple[int, int] = (640, 640),
) -> np.ndarray:
    """Load an image from disk and resize to a square.

    Returns a ``uint8`` BGR array. Raises ``FileNotFoundError`` with a useful
    path when the file is missing — OpenCV otherwise returns ``None`` silently,
    which cascades into confusing errors several calls downstream.
    """
    path = Path(img_path)
    if not path.is_file():
        raise FileNotFoundError(f"Image not found: {path}")

    img = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if img is None:
        raise ValueError(
            f"cv2.imread returned None for {path!s} — file may be corrupt "
            f"or an unsupported format."
        )
    return cv2.resize(img, size, interpolation=cv2.INTER_LINEAR)


def bgr_to_rgb(img: np.ndarray) -> np.ndarray:
    """Swap channel order for display with matplotlib / PIL."""
    return cv2.cvtColor(img, cv2.COLOR_BGR2RGB)


def to_float01(img: np.ndarray) -> np.ndarray:
    """Scale a ``uint8`` image to ``float32`` in ``[0, 1]``."""
    if img.dtype == np.float32 and img.max() <= 1.0:
        return img
    return img.astype(np.float32) / 255.0


def normalize_imagenet(img: np.ndarray) -> np.ndarray:
    """Apply ImageNet mean/std normalisation.

    Input must be ``float32`` RGB in ``[0, 1]``. Returns a ``float32`` array
    with per-channel zero-mean, unit-std values suitable for pretrained torch
    backbones (EfficientNet, ResNet, …).
    """
    if img.dtype != np.float32:
        raise TypeError(
            f"normalize_imagenet expects float32 in [0,1], got {img.dtype}."
        )
    return (img - IMAGENET_MEAN) / IMAGENET_STD


def apply_clahe(
    img: np.ndarray,
    clip: float = 2.0,
    tile: Tuple[int, int] = (8, 8),
) -> np.ndarray:
    """Contrast-Limited Adaptive Histogram Equalisation on the L-channel.

    Works in LAB space so we only amplify luminance contrast — applying CLAHE
    per-channel in RGB introduces colour shifts, which is bad for food photos
    where hue is a strong classification cue.
    """
    lab = cv2.cvtColor(img, cv2.COLOR_BGR2LAB)
    l, a, b = cv2.split(lab)
    clahe = cv2.createCLAHE(clipLimit=clip, tileGridSize=tile)
    l_eq = clahe.apply(l)
    return cv2.cvtColor(cv2.merge([l_eq, a, b]), cv2.COLOR_LAB2BGR)


def denoise_gaussian(img: np.ndarray, sigma: float = 1.5) -> np.ndarray:
    """Gaussian blur with a kernel size derived from ``sigma``.

    OpenCV requires an odd kernel size; we pick ``6*sigma + 1`` rounded up to
    the nearest odd number, which captures ≥99% of the Gaussian mass.
    """
    ksize = int(6 * sigma + 1) | 1
    return cv2.GaussianBlur(img, (ksize, ksize), sigma)


def full_pipeline(
    img_path: str | Path,
    size: Tuple[int, int] = (640, 640),
    clahe_clip: float = 2.0,
    denoise_sigma: float = 1.0,
    to_tensor_ready: bool = True,
) -> np.ndarray:
    """Load → resize → CLAHE → denoise → (optional) ImageNet-normalise.

    When ``to_tensor_ready`` is True the output is a ``float32`` RGB array
    normalised for a pretrained backbone. When False, a ``uint8`` BGR array
    is returned (useful for saving before/after figures).
    """
    img = load_and_resize(img_path, size)
    img = apply_clahe(img, clip=clahe_clip)
    img = denoise_gaussian(img, sigma=denoise_sigma)

    if not to_tensor_ready:
        return img

    rgb = bgr_to_rgb(img)
    return normalize_imagenet(to_float01(rgb))


def preprocess_batch(
    img_paths: list[str | Path],
    size: Tuple[int, int] = (640, 640),
) -> np.ndarray:
    """Run ``full_pipeline`` over a list of images.

    Returns a single ``float32`` array of shape ``(N, H, W, 3)``. Files that
    fail to load are skipped with a warning rather than aborting the whole
    batch — this matters when Food-101 has the occasional truncated JPEG.
    """
    out: list[np.ndarray] = []
    for p in img_paths:
        try:
            out.append(full_pipeline(p, size=size, to_tensor_ready=True))
        except (FileNotFoundError, ValueError) as err:
            print(f"[preprocess_batch] skipping {p}: {err}")
    if not out:
        raise RuntimeError("No images were successfully preprocessed.")
    return np.stack(out, axis=0)
