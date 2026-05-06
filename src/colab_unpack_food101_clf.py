#!/usr/bin/env python3
"""Unpack ``<PROJECT>/datasets/food101_clf.tar`` into ``/content/food101_clf``.

Run at the **start of every Colab session** when you keep a single archive on
Drive and avoid extracting 100k files onto Drive (slow). Training then uses
local paths, e.g. ``ImageFolder("/content/food101_clf/train")``.

One-time archive layout (create elsewhere): ``cd /content && tar -cf …/food101_clf.tar food101_clf``

Example::

    python src/colab_unpack_food101_clf.py --project /content/drive/MyDrive/food_project
    python src/colab_unpack_food101_clf.py --project /content/drive/MyDrive/food_project --copy-first
"""

from __future__ import annotations

import argparse
import shutil
import subprocess
import sys
from pathlib import Path


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--project", type=Path, required=True, help="food_project root on Drive")
    p.add_argument(
        "--copy-first",
        action="store_true",
        help="Copy .tar to /content then extract (often faster than streaming extract from Drive).",
    )
    p.add_argument(
        "--dest-root",
        type=Path,
        default=Path("/content"),
        help="Where to extract (default /content → /content/food101_clf)",
    )
    args = p.parse_args(argv)

    archive = args.project / "datasets" / "food101_clf.tar"
    if not archive.is_file():
        print(f"ERROR: not found: {archive}", file=sys.stderr)
        return 1

    dest_root = args.dest_root
    out = dest_root / "food101_clf"
    if out.exists():
        shutil.rmtree(out)

    dest_root.mkdir(parents=True, exist_ok=True)

    if args.copy_first:
        local_tar = dest_root / "food101_clf.tar"
        print(f"Copying archive → {local_tar} …", flush=True)
        shutil.copy2(archive, local_tar)
        subprocess.run(["tar", "-xf", str(local_tar), "-C", str(dest_root)], check=True)
        local_tar.unlink(missing_ok=True)
    else:
        print(f"Extracting {archive} → {dest_root} …", flush=True)
        subprocess.run(["tar", "-xf", str(archive), "-C", str(dest_root)], check=True)

    if not (out / "train").is_dir():
        print(f"ERROR: expected {out/'train'} after extract", file=sys.stderr)
        return 1

    print("Ready:", out)
    print("  TRAIN_ROOT =", out / "train")
    print("  VAL_ROOT   =", out / "val")
    print("  TEST_ROOT  =", out / "test")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
