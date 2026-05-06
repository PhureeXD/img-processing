#!/usr/bin/env python3
"""Build ``datasets/food101_clf`` from Hugging Face ``ethz/food101``.

Why use this instead of ``build_food101_clf.py``?
    On Colab, copying 100k+ files between Drive folders is slow. The HF dataset
    downloads to the Hugging Face cache (usually **local SSD** under
    ``/root/.cache``), then this script writes JPEGs once into your output tree.
    Point ``--out`` at ``/content/food101_clf`` for maximum speed, then pack
    with ``tar -cf …/food101_clf.tar food101_clf`` (no compression: faster than
    ``zip`` on JPEG trees) and extract on Drive next session.

HF split names (same images as the official Food-101 benchmark):
    * ``train``  → 75,750 images (750 / class) — official **training** pool.
    * ``validation`` → 25,250 images (250 / class) — official **test** set; HF
      calls it ``validation`` in the dataset card.

Output layout (matches Student 2 / Student 3):
    * ``train/``, ``val/`` — stratified 90% / 10% from HF ``train`` (seed 42),
      same idea as ``build_food101_clf.py``.
    * ``test/`` — entire HF ``validation`` split (official benchmark test).

Requires: ``pip install datasets`` (and ``pillow``; Colab has both).

Example::

    pip install -q datasets
    python src/build_food101_clf_hf.py --out /content/food101_clf
    cd /content && tar -cf /path/to/drive/datasets/food101_clf.tar food101_clf
"""

from __future__ import annotations

import argparse
import random
import shutil
import sys
from collections import defaultdict
from pathlib import Path


def _save_rgb_jpeg(img, path: Path, quality: int = 95) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if hasattr(img, "mode") and img.mode != "RGB":
        img = img.convert("RGB")
    img.save(path, format="JPEG", quality=quality)


def build_from_hf(
    *,
    out_root: Path,
    val_fraction: float = 0.1,
    seed: int = 42,
    clean: bool = False,
    cache_dir: Path | None = None,
) -> None:
    try:
        from datasets import load_dataset
    except ImportError as e:
        raise SystemExit("Install datasets: pip install datasets") from e

    if not (0.0 < val_fraction < 0.5):
        raise ValueError("val_fraction should be in (0, 0.5).")
    if clean and out_root.exists():
        shutil.rmtree(out_root)
    out_root.mkdir(parents=True, exist_ok=True)

    kwargs = {}
    if cache_dir is not None:
        kwargs["cache_dir"] = str(cache_dir)

    d_train = load_dataset("ethz/food101", split="train", **kwargs)
    d_test_hf = load_dataset("ethz/food101", split="validation", **kwargs)

    names = d_train.features["label"].names
    if len(names) != 101:
        print(f"Warning: expected 101 classes, got {len(names)}", file=sys.stderr)

    by_label: dict[int, list[int]] = defaultdict(list)
    for i in range(len(d_train)):
        by_label[int(d_train[i]["label"])].append(i)

    rng = random.Random(seed)
    train_indices: list[int] = []
    val_indices: list[int] = []
    for lid in sorted(by_label.keys()):
        idxs = list(by_label[lid])
        rng.shuffle(idxs)
        n_val = max(1, int(round(len(idxs) * val_fraction)))
        if len(idxs) <= n_val + 1:
            n_val = min(1, len(idxs) - 1)
        val_indices.extend(idxs[:n_val])
        train_indices.extend(idxs[n_val:])

    def dump_indices(indices: list[int], split: str, prefix: str) -> None:
        for j, row_i in enumerate(indices):
            ex = d_train[row_i]
            lid = int(ex["label"])
            cls = names[lid]
            _save_rgb_jpeg(ex["image"], out_root / split / cls / f"{prefix}_{row_i:06d}.jpg")
            if (j + 1) % 2000 == 0:
                print(f"  [{split}] {j + 1}/{len(indices)} …", flush=True)

    print("Writing train / val from HF split 'train' …")
    dump_indices(train_indices, "train", "hf")
    dump_indices(val_indices, "val", "hf")

    print("Writing test from HF split 'validation' (official Food-101 test) …")
    for i in range(len(d_test_hf)):
        ex = d_test_hf[i]
        lid = int(ex["label"])
        cls = names[lid]
        _save_rgb_jpeg(ex["image"], out_root / "test" / cls / f"hf_{i:06d}.jpg")
        if (i + 1) % 2000 == 0:
            print(f"  [test] {i + 1}/{len(d_test_hf)} …", flush=True)

    n_tr, n_va, n_te = len(train_indices), len(val_indices), len(d_test_hf)
    print(f"Done. Wrote under {out_root}")
    print(f"  train: {n_tr}  val: {n_va}  test: {n_te}")


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--project", type=Path, default=None, help="Sets default --out to …/datasets/food101_clf")
    p.add_argument("--out", type=Path, default=None, help="Output root (use /content/... on Colab for speed)")
    p.add_argument("--val-fraction", type=float, default=0.1)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--clean", action="store_true")
    p.add_argument("--cache-dir", type=Path, default=None, help="Hugging Face datasets cache directory")
    args = p.parse_args(argv)

    out = args.out
    if out is None:
        if args.project is None:
            out = Path.cwd() / "datasets" / "food101_clf"
        else:
            out = args.project / "datasets" / "food101_clf"

    build_from_hf(
        out_root=out,
        val_fraction=args.val_fraction,
        seed=args.seed,
        clean=args.clean,
        cache_dir=args.cache_dir,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
