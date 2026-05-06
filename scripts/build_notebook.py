"""Build notebooks/student1_preprocessing.ipynb from structured cell data.

Run from the project root: ``python scripts/build_notebook.py``.
"""

from __future__ import annotations

import json
from pathlib import Path

OUT = Path(__file__).resolve().parents[1] / "notebooks" / "student1_preprocessing.ipynb"


def md(text: str) -> dict:
    return {
        "cell_type": "markdown",
        "metadata": {},
        "source": text.splitlines(keepends=True),
    }


def code(text: str) -> dict:
    return {
        "cell_type": "code",
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": text.splitlines(keepends=True),
    }


CELLS = [
    md(
        """# Student 1 — Preprocessing & Filtering

**Owner:** Student 1  
**Course:** Image Processing — Food Recognition & Item Counting  
**Runtime:** Google Colab (Tesla T4)

This notebook produces every Student 1 deliverable listed in `CLAUDE.md`:

1. CLAHE before / after comparison figure.
2. Canny edge output on 3 sample images.
3. Augmented sample grid (8 variants of one image).
4. Proof that the preprocessing pipeline runs end-to-end on a full Food-101 batch.

All figures are written to `results/` on Google Drive so they survive Colab disconnects."""
    ),
    md(
        """## 1. Colab setup — run once per session

Mounts Drive, checks the GPU, installs the few packages Colab does not pre-install, and adds the project root to `sys.path` so we can `from src import ...`."""
    ),
    code(
        """# 1.1 Mount Google Drive
from google.colab import drive
drive.mount('/content/drive')

PROJECT = '/content/drive/MyDrive/food_project'

# 1.2 GPU sanity check
import torch
print(torch.cuda.get_device_name(0))
print(f\"{torch.cuda.get_device_properties(0).total_memory / 1e9:.1f} GB VRAM\")

# 1.3 Install packages not pre-installed on Colab
# torch, torchvision, opencv-python, numpy, matplotlib are already available.
!pip install -q timm ultralytics grad-cam scikit-image

# 1.4 Make our src/ package importable
import os, sys
if PROJECT not in sys.path:
    sys.path.insert(0, PROJECT)

os.makedirs(f'{PROJECT}/results', exist_ok=True)
print('setup OK')"""
    ),
    md(
        """## 2. Imports and sample images

We reuse three Food-101 images that cover different lighting / texture regimes (dark ramen broth, bright sushi plate, mid-tone pizza)."""
    ),
    code(
        """import random, time
from pathlib import Path

import cv2
import numpy as np
import matplotlib.pyplot as plt

from src import preprocess, filters, augment

FOOD101 = Path(PROJECT) / 'data' / 'food101' / 'images'
RESULTS = Path(PROJECT) / 'results'

# Edit the class names here if Food-101 is not yet downloaded — any three
# readable jpegs work for the figures.
SAMPLE_CLASSES = ['ramen', 'sushi', 'pizza']
SAMPLES = []
for cls in SAMPLE_CLASSES:
    cls_dir = FOOD101 / cls
    first = sorted(cls_dir.glob('*.jpg'))[0]
    SAMPLES.append(first)

for s in SAMPLES:
    print(s)"""
    ),
    md(
        """## 3. Deliverable 1 — CLAHE before / after figure

CLAHE is applied on the L-channel in LAB space. We compare each image against its CLAHE-enhanced counterpart and save the panel to `results/clahe_comparison.png`."""
    ),
    code(
        """fig, axes = plt.subplots(len(SAMPLES), 2, figsize=(10, 4 * len(SAMPLES)))
for i, path in enumerate(SAMPLES):
    raw = preprocess.load_and_resize(path, size=(512, 512))
    clahe = preprocess.apply_clahe(raw)

    axes[i, 0].imshow(preprocess.bgr_to_rgb(raw))
    axes[i, 0].set_title(f'{path.parent.name} — original')
    axes[i, 0].axis('off')

    axes[i, 1].imshow(preprocess.bgr_to_rgb(clahe))
    axes[i, 1].set_title(f'{path.parent.name} — CLAHE')
    axes[i, 1].axis('off')

plt.tight_layout()
out_path = RESULTS / 'clahe_comparison.png'
plt.savefig(out_path, dpi=150, bbox_inches='tight')
plt.show()
print(f'saved -> {out_path}')"""
    ),
    md(
        """## 4. Deliverable 2 — Canny edges on 3 samples

Canny runs on a grayscale Gaussian-blurred copy to suppress the JPEG noise that otherwise produces thousands of spurious 1-pixel edges."""
    ),
    code(
        """fig, axes = plt.subplots(len(SAMPLES), 2, figsize=(10, 4 * len(SAMPLES)))
for i, path in enumerate(SAMPLES):
    raw = preprocess.load_and_resize(path, size=(512, 512))
    edges = filters.canny_edges(raw, low=50, high=150)

    axes[i, 0].imshow(preprocess.bgr_to_rgb(raw))
    axes[i, 0].set_title(f'{path.parent.name} — input')
    axes[i, 0].axis('off')

    axes[i, 1].imshow(edges, cmap='gray')
    axes[i, 1].set_title('Canny edges')
    axes[i, 1].axis('off')

plt.tight_layout()
out_path = RESULTS / 'canny_edges.png'
plt.savefig(out_path, dpi=150, bbox_inches='tight')
plt.show()
print(f'saved -> {out_path}')"""
    ),
    md(
        """## 5. Bonus — Morphology (dilate / erode / open / close)

Handy for Student 2's watershed section and makes a good slide. We run it on the Canny mask of the first sample."""
    ),
    code(
        """raw = preprocess.load_and_resize(SAMPLES[0], size=(512, 512))
mask = filters.canny_edges(raw)

ops = ['dilate', 'erode', 'open', 'close']
fig, axes = plt.subplots(1, len(ops) + 1, figsize=(4 * (len(ops) + 1), 4))
axes[0].imshow(mask, cmap='gray')
axes[0].set_title('Canny mask')
axes[0].axis('off')
for i, op in enumerate(ops, start=1):
    axes[i].imshow(filters.morphological_ops(mask, op=op, ksize=3), cmap='gray')
    axes[i].set_title(op)
    axes[i].axis('off')

plt.tight_layout()
out_path = RESULTS / 'morphology.png'
plt.savefig(out_path, dpi=150, bbox_inches='tight')
plt.show()
print(f'saved -> {out_path}')"""
    ),
    md(
        """## 6. Bonus — Gaussian denoising sigma sweep

We default to `sigma=1.0` in `full_pipeline` because `sigma=1.5` starts to visibly smear texture on small items (sushi grains, sesame seeds)."""
    ),
    code(
        """raw = preprocess.load_and_resize(SAMPLES[1], size=(512, 512))
sigmas = [0.5, 1.0, 1.5, 2.5]

fig, axes = plt.subplots(1, len(sigmas) + 1, figsize=(4 * (len(sigmas) + 1), 4))
axes[0].imshow(preprocess.bgr_to_rgb(raw))
axes[0].set_title('original')
axes[0].axis('off')
for i, sigma in enumerate(sigmas, start=1):
    blurred = preprocess.denoise_gaussian(raw, sigma=sigma)
    axes[i].imshow(preprocess.bgr_to_rgb(blurred))
    axes[i].set_title(f'sigma={sigma}')
    axes[i].axis('off')

plt.tight_layout()
out_path = RESULTS / 'denoise_sweep.png'
plt.savefig(out_path, dpi=150, bbox_inches='tight')
plt.show()
print(f'saved -> {out_path}')"""
    ),
    md(
        """## 7. Deliverable 3 — Augmentation grid (8 variants)

Uses the same geometry / colour-jitter ops as the training pipeline but skips the ImageNet normalisation and random erasing so the variants are readable to human reviewers."""
    ),
    code(
        """variants = augment.make_augmentation_variants(
    SAMPLES[2], n_variants=8, size=224, seed=0
)

fig, axes = plt.subplots(2, 4, figsize=(16, 8))
for ax, img in zip(axes.ravel(), variants):
    ax.imshow(img)
    ax.axis('off')
fig.suptitle(f'8 augmented variants of {SAMPLES[2].parent.name}', fontsize=14)

plt.tight_layout()
out_path = RESULTS / 'augmentation_grid.png'
plt.savefig(out_path, dpi=150, bbox_inches='tight')
plt.show()
print(f'saved -> {out_path}')"""
    ),
    md(
        """## 8. Deliverable 4 — Pipeline runs on a full Food-101 batch

Picks 64 random Food-101 images, runs `preprocess.full_pipeline` on each, and asserts the returned batch has the expected shape and dtype. Student 3 will copy this into the EfficientNet DataLoader smoke-test."""
    ),
    code(
        """all_images = list(FOOD101.glob('*/*.jpg'))
print(f'Food-101 total jpegs: {len(all_images)}')

BATCH = 64
random.seed(0)
sample_paths = random.sample(all_images, BATCH)

t0 = time.perf_counter()
batch = preprocess.preprocess_batch(sample_paths, size=(224, 224))
elapsed = time.perf_counter() - t0

print(f'batch shape : {batch.shape}')
print(f'batch dtype : {batch.dtype}')
print(f'batch range : [{batch.min():.2f}, {batch.max():.2f}]')
print(f'elapsed     : {elapsed:.2f}s  ({elapsed / BATCH * 1000:.1f} ms / image)')

assert batch.shape == (BATCH, 224, 224, 3), 'unexpected batch shape'
assert batch.dtype == np.float32, 'batch must be float32'
print('\\npipeline smoke-test PASSED')"""
    ),
    md(
        """## 9. Summary

All four Student 1 deliverables are written to `results/` on Drive:

- `results/clahe_comparison.png`
- `results/canny_edges.png`
- `results/augmentation_grid.png`
- end-to-end batch smoke-test above (no file, but the cell's stdout is the evidence)

Plus two extras that are useful for the presentation deck:

- `results/morphology.png` (dilate / erode / open / close comparison)
- `results/denoise_sweep.png` (sigma sweep)

Student 2 and Student 3 can import the same modules:

```python
from src.preprocess import full_pipeline, apply_clahe
from src.augment    import get_train_transforms, get_val_transforms
```"""
    ),
]


notebook = {
    "cells": CELLS,
    "metadata": {
        "accelerator": "GPU",
        "colab": {"gpuType": "T4", "provenance": []},
        "kernelspec": {"display_name": "Python 3", "name": "python3"},
        "language_info": {"name": "python"},
    },
    "nbformat": 4,
    "nbformat_minor": 5,
}


if __name__ == "__main__":
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(notebook, indent=1, ensure_ascii=False), encoding="utf-8")
    print(f"wrote {OUT}")
