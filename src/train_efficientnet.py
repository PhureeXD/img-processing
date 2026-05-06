#!/usr/bin/env python3
"""Train EfficientNet-B0 on Food-101 ImageFolder splits.

Colab recommended dataset path:

```
python src/colab_unpack_food101_clf.py --project /content/drive/MyDrive/food_project
python src/train_efficientnet.py --project /content/drive/MyDrive/food_project --food-root /content/food101_clf
```
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import torch
from torch import nn
from torch.utils.data import DataLoader
from torchvision.datasets import ImageFolder

try:
    import timm
except ImportError as e:
    raise ImportError("Install timm first: pip install timm") from e

try:
    from src.augment import get_train_transforms, get_val_transforms
    from src.evaluate import evaluate_classifier, write_metrics
except ImportError:
    from augment import get_train_transforms, get_val_transforms
    from evaluate import evaluate_classifier, write_metrics


def build_model(num_classes: int = 101, pretrained: bool = True) -> nn.Module:
    """EfficientNet-B0 with all but last two blocks and classifier frozen."""
    model = timm.create_model("efficientnet_b0", pretrained=pretrained)
    for name, param in model.named_parameters():
        if not any(k in name for k in ("blocks.5", "blocks.6", "classifier")):
            param.requires_grad = False
    in_features = model.classifier.in_features
    model.classifier = nn.Linear(in_features, num_classes)
    return model


def _loader(
    root: Path,
    *,
    train: bool,
    size: int,
    batch_size: int,
    workers: int,
) -> tuple[ImageFolder, DataLoader]:
    ds = ImageFolder(root, transform=get_train_transforms(size) if train else get_val_transforms(size))
    dl = DataLoader(
        ds,
        batch_size=batch_size,
        shuffle=train,
        num_workers=workers,
        pin_memory=torch.cuda.is_available(),
    )
    return ds, dl


def train(
    *,
    food_root: Path,
    project: Path,
    epochs: int = 15,
    lr: float = 1e-3,
    batch_size: int = 64,
    size: int = 224,
    workers: int = 2,
    weight_decay: float = 1e-4,
    device: str | None = None,
) -> dict[str, list[float] | float | str]:
    """Train EfficientNet and save best checkpoint/curves to project folders."""
    train_root = food_root / "train"
    val_root = food_root / "val"
    if not train_root.is_dir() or not val_root.is_dir():
        raise FileNotFoundError(f"Expected ImageFolder train/val under {food_root}")

    results_dir = project / "results"
    models_dir = project / "models"
    results_dir.mkdir(parents=True, exist_ok=True)
    models_dir.mkdir(parents=True, exist_ok=True)

    train_ds, train_dl = _loader(train_root, train=True, size=size, batch_size=batch_size, workers=workers)
    val_ds, val_dl = _loader(val_root, train=False, size=size, batch_size=batch_size, workers=workers)
    if train_ds.classes != val_ds.classes:
        raise RuntimeError("Train/val class lists differ; rebuild food101_clf.")

    dev = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
    model = build_model(num_classes=len(train_ds.classes)).to(dev)
    opt = torch.optim.Adam(
        filter(lambda p: p.requires_grad, model.parameters()),
        lr=lr,
        weight_decay=weight_decay,
    )
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
    criterion = nn.CrossEntropyLoss()

    best_acc = 0.0
    ckpt_path = models_dir / "efficientnet_food101.pt"
    history: dict[str, list[float] | float | str] = {
        "train_loss": [],
        "val_top1": [],
        "val_top5": [],
        "best_val_top1": 0.0,
        "checkpoint": str(ckpt_path),
    }

    print(f"Device: {dev}")
    print(f"Train images: {len(train_ds)}  Val images: {len(val_ds)}  Classes: {len(train_ds.classes)}")
    for epoch in range(epochs):
        model.train()
        running_loss = 0.0
        seen = 0
        for step, (imgs, labels) in enumerate(train_dl, start=1):
            imgs = imgs.to(dev, non_blocking=True)
            labels = labels.to(dev, non_blocking=True)
            opt.zero_grad(set_to_none=True)
            logits = model(imgs)
            loss = criterion(logits, labels)
            loss.backward()
            opt.step()
            running_loss += loss.item() * labels.size(0)
            seen += labels.size(0)
            if step == 1 or step % 100 == 0 or step == len(train_dl):
                print(f"epoch {epoch + 1}/{epochs} step {step}/{len(train_dl)} loss={loss.item():.4f}", flush=True)
        sched.step()

        train_loss = running_loss / max(1, seen)
        metrics = evaluate_classifier(model, val_dl, dev)
        history["train_loss"].append(float(train_loss))  # type: ignore[index]
        history["val_top1"].append(metrics["top1"])  # type: ignore[index]
        history["val_top5"].append(metrics["top5"])  # type: ignore[index]
        print(
            f"Epoch {epoch + 1}/{epochs}: train_loss={train_loss:.4f} "
            f"val_top1={metrics['top1']:.4f} val_top5={metrics['top5']:.4f}"
        )
        if metrics["top1"] > best_acc:
            best_acc = metrics["top1"]
            history["best_val_top1"] = float(best_acc)
            torch.save(
                {
                    "model_state": model.state_dict(),
                    "classes": train_ds.classes,
                    "size": size,
                    "val_top1": best_acc,
                    "epoch": epoch + 1,
                },
                ckpt_path,
            )
            print(f"  checkpoint saved -> {ckpt_path}")

        (results_dir / "efficientnet_history.json").write_text(json.dumps(history, indent=2), encoding="utf-8")

    _save_curve(history, results_dir / "efficientnet_training_curve.png")
    write_metrics(
        results_dir / "efficientnet_val_metrics.txt",
        {"best_val_top1": best_acc, "checkpoint": str(ckpt_path)},
    )
    return history


def _save_curve(history: dict[str, list[float] | float | str], out_path: Path) -> None:
    epochs = list(range(1, len(history["train_loss"]) + 1))  # type: ignore[arg-type]
    plt.figure(figsize=(8, 4))
    plt.plot(epochs, history["train_loss"], label="train loss")  # type: ignore[arg-type]
    plt.plot(epochs, history["val_top1"], label="val top-1")  # type: ignore[arg-type]
    plt.plot(epochs, history["val_top5"], label="val top-5")  # type: ignore[arg-type]
    plt.xlabel("epoch")
    plt.grid(alpha=0.3)
    plt.legend()
    plt.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(out_path, dpi=150)
    plt.close()


def evaluate_test(
    *,
    food_root: Path,
    checkpoint: Path,
    batch_size: int = 64,
    workers: int = 2,
    device: str | None = None,
) -> dict[str, float]:
    """Load a saved checkpoint and evaluate Food-101 test Top-1/Top-5."""
    ckpt = torch.load(checkpoint, map_location="cpu")
    classes = ckpt["classes"]
    size = int(ckpt.get("size", 224))
    test_ds, test_dl = _loader(food_root / "test", train=False, size=size, batch_size=batch_size, workers=workers)
    if test_ds.classes != classes:
        raise RuntimeError("Test class list differs from checkpoint classes.")
    dev = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
    model = build_model(num_classes=len(classes), pretrained=False).to(dev)
    model.load_state_dict(ckpt["model_state"])
    return evaluate_classifier(model, test_dl, dev)


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--project", type=Path, required=True)
    p.add_argument("--food-root", type=Path, default=None, help="ImageFolder root; defaults to /content/food101_clf if present")
    p.add_argument("--epochs", type=int, default=15)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--batch-size", type=int, default=64)
    p.add_argument("--size", type=int, default=224)
    p.add_argument("--workers", type=int, default=2)
    p.add_argument("--weight-decay", type=float, default=1e-4)
    p.add_argument("--device", default=None)
    p.add_argument("--eval-test", action="store_true", help="Evaluate test split after training")
    args = p.parse_args(argv)

    food_root = args.food_root
    if food_root is None:
        local = Path("/content/food101_clf")
        food_root = local if local.is_dir() else args.project / "datasets" / "food101_clf"

    train(
        food_root=food_root,
        project=args.project,
        epochs=args.epochs,
        lr=args.lr,
        batch_size=args.batch_size,
        size=args.size,
        workers=args.workers,
        weight_decay=args.weight_decay,
        device=args.device,
    )
    if args.eval_test:
        metrics = evaluate_test(
            food_root=food_root,
            checkpoint=args.project / "models" / "efficientnet_food101.pt",
            batch_size=args.batch_size,
            workers=args.workers,
            device=args.device,
        )
        write_metrics(args.project / "results" / "efficientnet_test_metrics.txt", metrics)
        print(metrics)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
