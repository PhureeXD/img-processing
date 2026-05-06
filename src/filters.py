"""Edge detection and morphology helpers used by the classical pipeline."""

from __future__ import annotations

from typing import Literal

import cv2
import numpy as np

MorphOp = Literal["dilate", "erode", "open", "close"]


def gaussian_blur(img: np.ndarray, ksize: int = 5) -> np.ndarray:
    """Wrapper around ``cv2.GaussianBlur`` that enforces an odd kernel size."""
    if ksize % 2 == 0:
        raise ValueError(f"ksize must be odd, got {ksize}.")
    return cv2.GaussianBlur(img, (ksize, ksize), 0)


def canny_edges(
    img: np.ndarray,
    low: int = 50,
    high: int = 150,
    pre_blur_ksize: int = 5,
) -> np.ndarray:
    """Canny edge map on a grayscale copy of ``img``.

    A light Gaussian blur before Canny reduces the number of spurious edges
    caused by JPEG compression artefacts — important for Food-101 where every
    image has been re-encoded multiple times.
    """
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY) if img.ndim == 3 else img
    blur = cv2.GaussianBlur(gray, (pre_blur_ksize, pre_blur_ksize), 0)
    return cv2.Canny(blur, low, high)


def morphological_ops(
    mask: np.ndarray,
    op: MorphOp = "dilate",
    ksize: int = 3,
    iterations: int = 1,
) -> np.ndarray:
    """Apply dilate / erode / open / close with a square kernel.

    Open = erode then dilate (removes small bright noise).
    Close = dilate then erode (fills small dark holes).
    """
    kernel = np.ones((ksize, ksize), np.uint8)
    if op == "dilate":
        return cv2.dilate(mask, kernel, iterations=iterations)
    if op == "erode":
        return cv2.erode(mask, kernel, iterations=iterations)
    if op == "open":
        return cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel, iterations=iterations)
    if op == "close":
        return cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel, iterations=iterations)
    raise ValueError(f"Unknown morphological op: {op!r}")


def sobel_edges(img: np.ndarray, ksize: int = 3) -> np.ndarray:
    """Sobel gradient magnitude — handy as a Canny alternative in reports."""
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY) if img.ndim == 3 else img
    gx = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=ksize)
    gy = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=ksize)
    mag = cv2.magnitude(gx, gy)
    mag = cv2.normalize(mag, None, 0, 255, cv2.NORM_MINMAX)
    return mag.astype(np.uint8)
