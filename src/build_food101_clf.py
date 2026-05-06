#!/usr/bin/env python3
"""Build ``datasets/food101_clf/{train,val,test}/<class>/*.jpg`` from raw Food-101.

Raw layout (after Kaggle unzip)::

    data/food101/images/<class>/<id>.jpg
    data/food101/meta/train.txt   # lines: class_name/image_id  (no .jpg)
    data/food101/meta/test.txt

``test.txt`` maps 1:1 to ``food101_clf/test/``. Official ``train.txt`` is split
stratified by class into ``train/`` and ``val/`` (default 90% / 10%) so you get
a validation set for EfficientNet / HOG+SVM without touching the held-out test
images.

Usage (from project root or Colab after ``cd`` to repo)::

    python src/build_food101_clf.py --project /content/drive/MyDrive/food_project

    # Default copies files (works everywhere; slow and duplicates disk use).

    # Colab Linux — symlinks save space on Drive (falls back to copy if symlinks fail):
    python src/build_food101_clf.py --project $PROJECT --symlink
"""

from __future__ import annotations

import argparse
import random
import shutil
import sys
from collections import defaultdict
from pathlib import Path


def _parse_meta_line(line: str) -> tuple[str, str] | None:
    line = line.strip()
    if not line or line.startswith("#"):
        return None
    if "/" not in line:
        return None
    cls, img_id = line.split("/", 1)
    cls, img_id = cls.strip(), img_id.strip()
    if not cls or not img_id:
        return None
    return cls, img_id


def _read_meta(path: Path) -> list[tuple[str, str]]:
    rows: list[tuple[str, str]] = []
    text = path.read_text(encoding="utf-8", errors="replace").splitlines()
    for i, line in enumerate(text, start=1):
        p = _parse_meta_line(line)
        if p is None:
            continue
        rows.append(p)
    if not rows:
        raise RuntimeError(f"No valid lines read from {path}")
    return rows


def _find_src_jpg(images_root: Path, cls: str, img_id: str) -> Path:
    """Food-101 uses ``.jpg``; some mirrors use ``.JPEG``."""
    for ext in (".jpg", ".jpeg", ".JPEG", ".JPG"):
        p = images_root / cls / f"{img_id}{ext}"
        if p.is_file():
            return p
    raise FileNotFoundError(
        f"Missing image for meta entry {cls}/{img_id} under {images_root / cls}"
    )


def _already_done(src: Path, dst: Path, *, use_symlink: bool) -> bool:
    """Best-effort skip for ``--resume`` (symlink target match or same file size)."""
    try:
        if not dst.exists() and not dst.is_symlink():
            return False
        if use_symlink or dst.is_symlink():
            return dst.is_symlink() and dst.resolve() == src.resolve()
        return dst.is_file() and dst.stat().st_size == src.stat().st_size
    except OSError:
        return False


def _link_or_copy(src: Path, dst: Path, *, use_symlink: bool, resume: bool = False) -> bool:
    """Link or copy ``src`` to ``dst``. Returns True if skipped (``--resume``)."""
    dst.parent.mkdir(parents=True, exist_ok=True)
    if resume and _already_done(src, dst, use_symlink=use_symlink):
        return True
    if dst.exists() or dst.is_symlink():
        dst.unlink()
    if use_symlink:
        try:
            dst.symlink_to(src.resolve())
        except OSError:
            shutil.copy2(src, dst)
    else:
        shutil.copy2(src, dst)
    return False


def build_food101_clf(
    *,
    images_root: Path,
    train_txt: Path,
    test_txt: Path,
    out_root: Path,
    val_fraction: float = 0.1,
    seed: int = 42,
    use_symlink: bool = False,
    clean: bool = False,
    resume: bool = False,
) -> None:
    if not (0.0 < val_fraction < 0.5):
        raise ValueError("val_fraction should be in (0, 0.5) for a sensible train split.")
    if clean and resume:
        raise ValueError("Use only one of --clean and --resume.")
    if clean and out_root.exists():
        shutil.rmtree(out_root)
    out_root.mkdir(parents=True, exist_ok=True)

    train_rows = _read_meta(train_txt)
    test_rows = _read_meta(test_txt)

    by_class: dict[str, list[str]] = defaultdict(list)
    for cls, img_id in train_rows:
        by_class[cls].append(img_id)

    rng = random.Random(seed)
    train_plan: list[tuple[str, str]] = []
    val_plan: list[tuple[str, str]] = []
    for cls, ids in sorted(by_class.items()):
        ids = list(ids)
        rng.shuffle(ids)
        n_val = max(1, int(round(len(ids) * val_fraction)))
        if len(ids) <= n_val + 1:
            n_val = min(1, len(ids) - 1)
        val_ids = set(ids[:n_val])
        for i in ids:
            if i in val_ids:
                val_plan.append((cls, i))
            else:
                train_plan.append((cls, i))

    splits = {
        "train": train_plan,
        "val": val_plan,
        "test": test_rows,
    }

    total = sum(len(v) for v in splits.values())
    done = 0
    skipped = 0
    for split_name, rows in splits.items():
        for cls, img_id in rows:
            src = _find_src_jpg(images_root, cls, img_id)
            dst = out_root / split_name / cls / src.name
            if _link_or_copy(src, dst, use_symlink=use_symlink, resume=resume):
                skipped += 1
            done += 1
            if done % 2000 == 0:
                print(f"  [{split_name}] {done}/{total} …", flush=True)

    print(f"Done. Processed {total} paths under {out_root}")
    if resume and skipped:
        print(f"  (--resume) skipped {skipped} already-present files")
    for name in ("train", "val", "test"):
        n = len(splits[name])
        print(f"  {name}: {n} images")


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument(
        "--project",
        type=Path,
        default=None,
        help="Project root (food_project). Sets default paths for images/meta/out.",
    )
    p.add_argument(
        "--images",
        type=Path,
        default=None,
        help="Raw ImageFolder root, e.g. …/data/food101/images",
    )
    p.add_argument(
        "--meta",
        type=Path,
        default=None,
        help="Directory containing train.txt and test.txt",
    )
    p.add_argument(
        "--out",
        type=Path,
        default=None,
        help="Output root …/datasets/food101_clf",
    )
    p.add_argument("--train-txt", type=Path, default=None, help="Override path to train.txt")
    p.add_argument("--test-txt", type=Path, default=None, help="Override path to test.txt")
    p.add_argument("--val-fraction", type=float, default=0.1, help="Fraction of official train per class → val")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument(
        "--symlink",
        action="store_true",
        help="Symlink instead of copy (saves space on Colab/Linux; falls back to copy if symlinks fail).",
    )
    p.add_argument(
        "--clean",
        action="store_true",
        help="Delete output root before building.",
    )
    p.add_argument(
        "--resume",
        action="store_true",
        help="Skip destinations that already look correct (same symlink target or same file size).",
    )
    args = p.parse_args(argv)

    project = args.project
    if project is None:
        project = Path.cwd()

    images = args.images or (project / "data" / "food101" / "images")
    meta_dir = args.meta or (project / "data" / "food101" / "meta")
    out = args.out or (project / "datasets" / "food101_clf")

    train_txt = args.train_txt or (meta_dir / "train.txt")
    test_txt = args.test_txt or (meta_dir / "test.txt")

    if not images.is_dir():
        print(f"ERROR: images directory not found: {images}", file=sys.stderr)
        return 1
    if not train_txt.is_file():
        print(f"ERROR: train.txt not found: {train_txt}", file=sys.stderr)
        return 1
    if not test_txt.is_file():
        print(f"ERROR: test.txt not found: {test_txt}", file=sys.stderr)
        return 1

    print(f"images : {images}")
    print(f"train  : {train_txt}")
    print(f"test   : {test_txt}")
    print(f"out    : {out}")
    print(f"mode   : {'symlink' if args.symlink else 'copy'}")

    build_food101_clf(
        images_root=images,
        train_txt=train_txt,
        test_txt=test_txt,
        out_root=out,
        val_fraction=args.val_fraction,
        seed=args.seed,
        use_symlink=args.symlink,
        clean=args.clean,
        resume=args.resume,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
