#!/usr/bin/env python3
"""Convert UECFOOD256 ``bb_info.txt`` annotations to YOLO format.

Expected input root:

```
UECFOOD256/
  1/
    1.jpg
    bb_info.txt
  2/
    ...
```

The converter supports both common ``bb_info.txt`` layouts:

* ``img_id x1 y1 x2 y2`` (category comes from the folder name)
* ``img_id x1 y1 x2 y2 category_id``

UEC category IDs are 1-based; YOLO class indices are 0-based, so the converter
subtracts 1 before writing labels.
"""

from __future__ import annotations

import argparse
import random
import shutil
from collections import defaultdict
from pathlib import Path

from PIL import Image


IMG_EXTS = (".jpg", ".jpeg", ".png", ".JPG", ".JPEG", ".PNG")


def _numeric_key(path: Path) -> tuple[int, str]:
    try:
        return (int(path.name), path.name)
    except ValueError:
        return (10**9, path.name)


def _resolve_image(cat_dir: Path, img_id: str) -> Path | None:
    raw = Path(str(img_id))
    if raw.suffix:
        p = cat_dir / raw.name
        return p if p.is_file() else None
    for ext in IMG_EXTS:
        p = cat_dir / f"{img_id}{ext}"
        if p.is_file():
            return p
    return None


def _parse_bb_info(path: Path, fallback_category_id: int) -> list[tuple[str, float, float, float, float, int]]:
    rows: list[tuple[str, float, float, float, float, int]] = []
    for line_no, line in enumerate(path.read_text(encoding="utf-8", errors="ignore").splitlines(), start=1):
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        parts = line.replace(",", " ").split()
        if parts[0].lower() in {"img", "image", "img_id", "image_id"}:
            continue
        if len(parts) not in (5, 6):
            print(f"skip malformed {path}:{line_no}: {line}")
            continue
        try:
            img_id = parts[0]
            x1, y1, x2, y2 = map(float, parts[1:5])
            category_id = int(parts[5]) if len(parts) == 6 else fallback_category_id
        except ValueError:
            print(f"skip malformed {path}:{line_no}: {line}")
            continue
        rows.append((img_id, x1, y1, x2, y2, category_id))
    return rows


def _yolo_box(
    x1: float,
    y1: float,
    x2: float,
    y2: float,
    img_w: int,
    img_h: int,
) -> tuple[float, float, float, float] | None:
    left = max(0.0, min(float(img_w), min(x1, x2)))
    right = max(0.0, min(float(img_w), max(x1, x2)))
    top = max(0.0, min(float(img_h), min(y1, y2)))
    bottom = max(0.0, min(float(img_h), max(y1, y2)))
    bw = right - left
    bh = bottom - top
    if bw <= 1 or bh <= 1:
        return None
    cx = (left + right) / 2.0 / img_w
    cy = (top + bottom) / 2.0 / img_h
    return cx, cy, bw / img_w, bh / img_h


def convert(
    input_root: Path,
    output_root: Path,
    *,
    split: float = 0.85,
    seed: int = 42,
    symlink: bool = False,
    clean: bool = False,
) -> None:
    """Convert UECFOOD256 to ``images/`` + ``labels/`` YOLO tree."""
    if not input_root.is_dir():
        raise FileNotFoundError(f"Input root not found: {input_root}")
    if not (0.0 < split < 1.0):
        raise ValueError("--split must be between 0 and 1")
    if clean and output_root.exists():
        shutil.rmtree(output_root)
    output_root.mkdir(parents=True, exist_ok=True)

    cat_dirs = sorted([p for p in input_root.iterdir() if p.is_dir()], key=_numeric_key)
    if not cat_dirs:
        raise RuntimeError(f"No category folders found under {input_root}")

    labels_by_image: dict[Path, list[str]] = defaultdict(list)
    category_ids: set[int] = set()

    for cat_dir in cat_dirs:
        try:
            fallback_category_id = int(cat_dir.name)
        except ValueError:
            print(f"skip non-numeric category folder: {cat_dir}")
            continue
        bb_path = cat_dir / "bb_info.txt"
        if not bb_path.is_file():
            continue
        for img_id, x1, y1, x2, y2, category_id in _parse_bb_info(bb_path, fallback_category_id):
            img_path = _resolve_image(cat_dir, img_id)
            if img_path is None:
                print(f"skip missing image {cat_dir.name}/{img_id}")
                continue
            try:
                with Image.open(img_path) as im:
                    img_w, img_h = im.size
            except OSError as e:
                print(f"skip unreadable image {img_path}: {e}")
                continue
            yolo = _yolo_box(x1, y1, x2, y2, img_w, img_h)
            if yolo is None:
                continue
            class_idx = int(category_id) - 1
            if class_idx < 0:
                print(f"skip invalid category id {category_id} for {img_path}")
                continue
            category_ids.add(int(category_id))
            labels_by_image[img_path].append(
                f"{class_idx} {yolo[0]:.6f} {yolo[1]:.6f} {yolo[2]:.6f} {yolo[3]:.6f}"
            )

    items = sorted(labels_by_image.items(), key=lambda kv: str(kv[0]))
    if not items:
        raise RuntimeError("No annotated images were converted.")
    rng = random.Random(seed)
    rng.shuffle(items)
    n_train = max(1, int(round(len(items) * split)))
    split_map = {
        "train": items[:n_train],
        "val": items[n_train:],
    }
    if not split_map["val"]:
        split_map["val"] = split_map["train"][-1:]

    for split_name, split_items in split_map.items():
        for img_path, labels in split_items:
            out_stem = f"{img_path.parent.name}_{img_path.stem}"
            out_img = output_root / "images" / split_name / f"{out_stem}{img_path.suffix.lower()}"
            out_lbl = output_root / "labels" / split_name / f"{out_stem}.txt"
            out_img.parent.mkdir(parents=True, exist_ok=True)
            out_lbl.parent.mkdir(parents=True, exist_ok=True)
            if out_img.exists() or out_img.is_symlink():
                out_img.unlink()
            if symlink:
                try:
                    out_img.symlink_to(img_path.resolve())
                except OSError:
                    shutil.copy2(img_path, out_img)
            else:
                shutil.copy2(img_path, out_img)
            out_lbl.write_text("\n".join(labels) + "\n", encoding="utf-8")

    nc = max(category_ids) if category_ids else 256
    names = [f"category_{i}" for i in range(1, nc + 1)]
    yaml_text = [
        f"path: {output_root.resolve().as_posix()}",
        "train: images/train",
        "val: images/val",
        f"nc: {nc}",
        "names:",
    ]
    yaml_text.extend([f"  {i}: {name}" for i, name in enumerate(names)])
    (output_root / "data.yaml").write_text("\n".join(yaml_text) + "\n", encoding="utf-8")

    print(f"Done: {output_root}")
    print(f"  train images: {len(split_map['train'])}")
    print(f"  val images:   {len(split_map['val'])}")
    print(f"  nc:           {nc}")
    print(f"  data.yaml:    {output_root / 'data.yaml'}")


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--input", type=Path, required=True, help="UECFOOD256 root folder")
    p.add_argument("--output", type=Path, required=True, help="Output YOLO dataset folder")
    p.add_argument("--split", type=float, default=0.85, help="Train fraction")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--symlink", action="store_true", help="Symlink images instead of copying when possible")
    p.add_argument("--clean", action="store_true", help="Delete output folder before converting")
    args = p.parse_args(argv)
    convert(args.input, args.output, split=args.split, seed=args.seed, symlink=args.symlink, clean=args.clean)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
