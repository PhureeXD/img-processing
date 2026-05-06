"""Evaluation helpers for Student 3.

The functions here are intentionally small so they can be imported from Colab
notebooks or training scripts without pulling in heavy dependencies unless the
specific feature needs them.
"""

from __future__ import annotations

from pathlib import Path
from typing import Iterable

import numpy as np
import torch


def top_k_accuracy(logits: torch.Tensor, labels: torch.Tensor, k: int = 5) -> float:
    """Return top-k accuracy for a batch of classification logits."""
    if logits.ndim != 2:
        raise ValueError(f"logits must be (N, C), got {tuple(logits.shape)}")
    if labels.ndim != 1:
        raise ValueError(f"labels must be (N,), got {tuple(labels.shape)}")
    k = min(k, logits.shape[1])
    topk = logits.topk(k, dim=1).indices
    return (topk == labels.unsqueeze(1)).any(dim=1).float().mean().item()


@torch.no_grad()
def evaluate_classifier(
    model: torch.nn.Module,
    dataloader: torch.utils.data.DataLoader,
    device: torch.device | str,
) -> dict[str, float]:
    """Evaluate loss-free Top-1 and Top-5 accuracy over a dataloader."""
    model.eval()
    total = 0
    top1_correct = 0
    top5_correct = 0
    dev = torch.device(device)
    for imgs, labels in dataloader:
        imgs = imgs.to(dev, non_blocking=True)
        labels = labels.to(dev, non_blocking=True)
        logits = model(imgs)
        total += labels.numel()
        top1_correct += (logits.argmax(dim=1) == labels).sum().item()
        top5 = logits.topk(min(5, logits.shape[1]), dim=1).indices
        top5_correct += (top5 == labels.unsqueeze(1)).any(dim=1).sum().item()
    if total == 0:
        raise RuntimeError("Cannot evaluate on an empty dataloader.")
    return {
        "top1": float(top1_correct / total),
        "top5": float(top5_correct / total),
        "n": float(total),
    }


def counting_metrics(pred_counts: Iterable[int], true_counts: Iterable[int]) -> dict[str, float]:
    """Return MAE/RMSE for item counting predictions."""
    pred = np.asarray(list(pred_counts), dtype=np.float64)
    true = np.asarray(list(true_counts), dtype=np.float64)
    if pred.shape != true.shape:
        raise ValueError(f"Shape mismatch: pred {pred.shape}, true {true.shape}")
    if pred.size == 0:
        raise ValueError("No count rows were provided.")
    errs = pred - true
    return {
        "MAE": round(float(np.abs(errs).mean()), 3),
        "RMSE": round(float(np.sqrt(np.mean(errs**2))), 3),
    }


def make_gradcam(
    model: torch.nn.Module,
    img_tensor: torch.Tensor,
    target_layer: torch.nn.Module,
    class_idx: int | None = None,
) -> np.ndarray:
    """Return a Grad-CAM mask for one normalized image tensor.

    Requires ``pip install grad-cam``. ``img_tensor`` should be ``(C,H,W)`` and
    already normalized exactly like the training input.
    """
    try:
        from pytorch_grad_cam import GradCAM
        from pytorch_grad_cam.utils.model_targets import ClassifierOutputTarget
    except ImportError as e:
        raise ImportError("Install Grad-CAM first: pip install grad-cam") from e

    targets = None if class_idx is None else [ClassifierOutputTarget(class_idx)]
    cam = GradCAM(model=model, target_layers=[target_layer])
    mask = cam(input_tensor=img_tensor.unsqueeze(0), targets=targets)[0]
    return mask


def write_metrics(path: str | Path, metrics: dict[str, float | int | str]) -> None:
    """Write key/value metrics as a small text artifact."""
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    lines = [f"{k}: {v}" for k, v in metrics.items()]
    out.write_text("\n".join(lines) + "\n", encoding="utf-8")
