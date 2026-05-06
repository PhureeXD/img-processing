#!/usr/bin/env python3
"""YOLOv8 helpers for UECFOOD256 detection and food-item counting."""

from __future__ import annotations

import argparse
from pathlib import Path

import cv2

try:
    from ultralytics import YOLO
except ImportError as e:
    raise ImportError("Install ultralytics first: pip install ultralytics") from e

try:
    from src.evaluate import counting_metrics, write_metrics
except ImportError:
    from evaluate import counting_metrics, write_metrics


def train_yolov8(
    *,
    data_yaml: Path,
    project: Path,
    model: str = "yolov8s.pt",
    name: str = "yolov8s_uecfood",
    epochs: int = 50,
    imgsz: int = 640,
    batch: int = 32,
    save_period: int = 5,
) -> object:
    """Train YOLOv8 and return Ultralytics training results."""
    yolo = YOLO(model)
    return yolo.train(
        data=str(data_yaml),
        epochs=epochs,
        imgsz=imgsz,
        batch=batch,
        project=str(project),
        name=name,
        save=True,
        save_period=save_period,
    )


def validate_yolov8(*, weights: Path, data_yaml: Path, imgsz: int = 640) -> object:
    """Run YOLO validation and return Ultralytics metrics object."""
    yolo = YOLO(str(weights))
    return yolo.val(data=str(data_yaml), imgsz=imgsz)


def detect_and_count(model: YOLO, img_path: str | Path, conf: float = 0.5) -> tuple[object, int]:
    """Run one-image inference and return ``(result, count)``."""
    result = model(str(img_path), conf=conf)[0]
    return result, int(len(result.boxes))


def count_folder(
    *,
    weights: Path,
    image_paths: list[Path],
    true_counts: list[int] | None = None,
    conf: float = 0.5,
) -> tuple[list[int], dict[str, float] | None]:
    """Predict counts for a list of images; optionally compute MAE/RMSE."""
    model = YOLO(str(weights))
    pred_counts: list[int] = []
    for i, img_path in enumerate(image_paths, start=1):
        _, count = detect_and_count(model, img_path, conf=conf)
        pred_counts.append(count)
        if i == 1 or i % 20 == 0 or i == len(image_paths):
            print(f"[count] {i}/{len(image_paths)} {img_path.name}: {count}", flush=True)
    metrics = None if true_counts is None else counting_metrics(pred_counts, true_counts)
    return pred_counts, metrics


def save_detection_examples(
    *,
    weights: Path,
    image_paths: list[Path],
    out_dir: Path,
    conf: float = 0.5,
    max_images: int = 5,
) -> None:
    """Save YOLO prediction images for presentation/reporting."""
    model = YOLO(str(weights))
    out_dir.mkdir(parents=True, exist_ok=True)
    for img_path in image_paths[:max_images]:
        result = model(str(img_path), conf=conf)[0]
        plotted = result.plot()
        out_path = out_dir / f"{img_path.stem}_yolo.jpg"
        cv2.imwrite(str(out_path), plotted)
        print(f"saved -> {out_path}")


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest="cmd", required=True)

    tr = sub.add_parser("train", help="Train YOLOv8")
    tr.add_argument("--data", type=Path, required=True)
    tr.add_argument("--project", type=Path, required=True)
    tr.add_argument("--model", default="yolov8s.pt")
    tr.add_argument("--name", default="yolov8s_uecfood")
    tr.add_argument("--epochs", type=int, default=50)
    tr.add_argument("--imgsz", type=int, default=640)
    tr.add_argument("--batch", type=int, default=32)
    tr.add_argument("--save-period", type=int, default=5)

    va = sub.add_parser("val", help="Validate YOLOv8")
    va.add_argument("--weights", type=Path, required=True)
    va.add_argument("--data", type=Path, required=True)
    va.add_argument("--imgsz", type=int, default=640)
    va.add_argument("--out", type=Path, default=None, help="Optional metrics text path")

    args = p.parse_args(argv)
    if args.cmd == "train":
        train_yolov8(
            data_yaml=args.data,
            project=args.project,
            model=args.model,
            name=args.name,
            epochs=args.epochs,
            imgsz=args.imgsz,
            batch=args.batch,
            save_period=args.save_period,
        )
    elif args.cmd == "val":
        metrics = validate_yolov8(weights=args.weights, data_yaml=args.data, imgsz=args.imgsz)
        if args.out is not None:
            write_metrics(args.out, {"map50": float(metrics.box.map50), "map50_95": float(metrics.box.map)})
        print(metrics)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
