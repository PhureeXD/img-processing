"""Training / validation transforms + a helper for the 8-variant sample grid.

We deliberately keep the transforms thin wrappers around torchvision rather
than pulling in Albumentations — fewer moving parts for a course project, and
Colab already has torchvision pre-installed so there is nothing extra to pip.
"""

from __future__ import annotations

from pathlib import Path
from typing import List

import numpy as np
from PIL import Image
from torchvision import transforms

IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]


def get_train_transforms(size: int = 640) -> transforms.Compose:
    """Augmentations for the training set.

    ``RandomErasing`` applies *after* ``ToTensor`` because it requires a
    tensor as input — putting it before will raise at runtime.
    """
    return transforms.Compose(
        [
            transforms.Resize((size, size)),
            transforms.RandomHorizontalFlip(),
            transforms.RandomRotation(15),
            transforms.ColorJitter(
                brightness=0.3, contrast=0.3, saturation=0.3
            ),
            transforms.ToTensor(),
            transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
            transforms.RandomErasing(p=0.2),
        ]
    )


def get_val_transforms(size: int = 640) -> transforms.Compose:
    """Deterministic transforms for validation and test."""
    return transforms.Compose(
        [
            transforms.Resize((size, size)),
            transforms.ToTensor(),
            transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
        ]
    )


def _display_transforms(size: int = 224) -> transforms.Compose:
    """Same geometry/colour ops as training but without normalise/erasing.

    Used for the deliverable grid so viewers can see augmentation effects
    without the ImageNet mean-shift collapsing everything to grey-green.
    """
    return transforms.Compose(
        [
            transforms.Resize((size, size)),
            transforms.RandomHorizontalFlip(p=0.5),
            transforms.RandomRotation(15),
            transforms.ColorJitter(
                brightness=0.3, contrast=0.3, saturation=0.3
            ),
        ]
    )


def make_augmentation_variants(
    img_path: str | Path,
    n_variants: int = 8,
    size: int = 224,
    seed: int | None = 0,
) -> List[np.ndarray]:
    """Generate ``n_variants`` augmented versions of a single image.

    Each variant is returned as a ``uint8`` RGB array so it can be dropped
    straight into ``matplotlib.pyplot.imshow`` without further conversion.
    The ``seed`` makes the grid reproducible for the report figure.
    """
    path = Path(img_path)
    if not path.is_file():
        raise FileNotFoundError(f"Image not found: {path}")

    img = Image.open(path).convert("RGB")
    tfm = _display_transforms(size=size)

    variants: List[np.ndarray] = []
    if seed is not None:
        import torch

        gen = torch.Generator().manual_seed(seed)
        torch.manual_seed(seed)
        # generator kept for reproducibility of future random calls
        _ = gen
    for _ in range(n_variants):
        variants.append(np.array(tfm(img)))
    return variants
