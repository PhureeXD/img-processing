"""Classical CV baselines: watershed, HOG+SVM, and blob counting.

All image inputs are ``uint8`` BGR ``(H, W, 3)`` arrays unless noted, matching
``src.preprocess`` conventions.
"""

from __future__ import annotations

import json
import xml.etree.ElementTree as ET
from functools import lru_cache
from pathlib import Path
from typing import Iterable, Literal, Tuple

import cv2
import joblib
import numpy as np
from scipy import ndimage
from sklearn.metrics import accuracy_score
from sklearn.svm import LinearSVC, SVC
from skimage.feature import hog


def watershed_segment(img: np.ndarray) -> np.ndarray:
    """Marker-based watershed for natural food photos; returns int32 labels.

    Convention (OpenCV): ``-1`` = boundary, ``1`` = sure background,
    ``2`` and above = individual regions / foreground seeds.
    """
    if img.ndim != 3 or img.shape[2] != 3:
        raise ValueError("watershed_segment expects a BGR image with shape (H, W, 3).")
    if img.dtype != np.uint8:
        raise TypeError("watershed_segment expects uint8 BGR input.")

    # Plain grayscale Otsu often segments the plate/shadow/background instead of
    # food. A coarse GrabCut foreground gives watershed a more realistic object
    # mask while keeping this a classical, non-trained segmentation baseline.
    h, w = img.shape[:2]
    rect_margin_x = max(1, int(0.04 * w))
    rect_margin_y = max(1, int(0.04 * h))
    grab_mask = np.zeros((h, w), dtype=np.uint8)
    rect = (
        rect_margin_x,
        rect_margin_y,
        w - 2 * rect_margin_x,
        h - 2 * rect_margin_y,
    )
    bgd_model = np.zeros((1, 65), dtype=np.float64)
    fgd_model = np.zeros((1, 65), dtype=np.float64)
    cv2.grabCut(img, grab_mask, rect, bgd_model, fgd_model, 5, cv2.GC_INIT_WITH_RECT)
    fg_mask = np.where(
        (grab_mask == cv2.GC_FGD) | (grab_mask == cv2.GC_PR_FGD),
        255,
        0,
    ).astype(np.uint8)

    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))
    fg_mask = cv2.morphologyEx(fg_mask, cv2.MORPH_OPEN, kernel, iterations=1)
    fg_mask = cv2.morphologyEx(fg_mask, cv2.MORPH_CLOSE, kernel, iterations=2)

    dist = ndimage.distance_transform_edt(fg_mask)
    mx = float(dist.max())
    if mx <= 0:
        markers = np.ones(img.shape[:2], dtype=np.int32)
        return markers

    fg = np.where(dist > 0.35 * mx, 255, 0).astype(np.uint8)
    bg = cv2.dilate(fg_mask, kernel, iterations=3)
    unk = cv2.subtract(bg, fg)
    _, markers = cv2.connectedComponents(fg)
    markers = markers.astype(np.int32) + 1
    markers[unk == 255] = 0
    return cv2.watershed(img, markers)


def markers_to_bgr(markers: np.ndarray) -> np.ndarray:
    """Colour-code watershed markers for saving / slides (BGR uint8)."""
    if markers.dtype != np.int32:
        markers = markers.astype(np.int32)
    vis = np.zeros((*markers.shape, 3), dtype=np.uint8)
    vis[markers == -1] = (0, 0, 255)  # boundary: red in BGR
    vis[markers == 1] = (40, 40, 40)  # background: dark gray
    rng = np.random.default_rng(0)
    max_id = int(markers.max())
    for m in range(2, max_id + 1):
        mask = markers == m
        if not np.any(mask):
            continue
        colour = rng.integers(64, 256, size=3, dtype=np.uint8)
        vis[mask] = colour
    return vis


def extract_hog(
    img: np.ndarray,
    pixels_per_cell: Tuple[int, int] = (16, 16),
    cells_per_block: Tuple[int, int] = (2, 2),
    resize: Tuple[int, int] = (128, 128),
) -> np.ndarray:
    """Dense HOG feature vector from a BGR image."""
    if img.ndim != 3 or img.shape[2] != 3:
        raise ValueError("extract_hog expects BGR (H, W, 3).")
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    gray = cv2.resize(gray, resize, interpolation=cv2.INTER_AREA)
    return hog(
        gray,
        pixels_per_cell=pixels_per_cell,
        cells_per_block=cells_per_block,
        feature_vector=True,
    )


def extract_hog_with_visual(
    img: np.ndarray,
    pixels_per_cell: Tuple[int, int] = (16, 16),
    cells_per_block: Tuple[int, int] = (2, 2),
    resize: Tuple[int, int] = (128, 128),
) -> Tuple[np.ndarray, np.ndarray]:
    """Return ``(feature_vector, hog_image_u8)`` for reporting.

    ``skimage.hog(..., visualize=True)`` returns a floating HOG drawing whose
    absolute scale varies by image. Rescale it robustly for display instead of
    multiplying by 255, which can saturate the figure into white starbursts.
    """
    if img.ndim != 3 or img.shape[2] != 3:
        raise ValueError("extract_hog_with_visual expects BGR (H, W, 3).")
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    gray = cv2.resize(gray, resize, interpolation=cv2.INTER_AREA)
    feat, hog_img = hog(
        gray,
        pixels_per_cell=pixels_per_cell,
        cells_per_block=cells_per_block,
        feature_vector=True,
        visualize=True,
    )
    hi = float(np.percentile(hog_img, 99))
    if hi <= 0:
        hog_u8 = np.zeros_like(hog_img, dtype=np.uint8)
    else:
        hog_u8 = (hog_img / hi * 255).clip(0, 255).astype(np.uint8)
    return feat, hog_u8


def train_svm_baseline(
    X_train: np.ndarray,
    y_train: np.ndarray,
    out_path: str | Path,
    *,
    kernel: Literal["linear", "rbf"] = "linear",
    C: float | None = None,
    verbose: bool = False,
) -> LinearSVC | SVC:
    """Train a multiclass SVM on HOG rows and persist with joblib.

    Default is ``LinearSVC`` (liblinear): usually **much faster** than RBF
    ``SVC`` on dense HOG at 10k–70k samples, and accuracy is often **similar or
    better** when training data per class is small (RBF is easier to overfit /
    slow to fit). Use ``kernel=\"rbf\"`` to match the older RBF baseline
    (``C=10``, ``gamma=\"scale\"``).
    """
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    n_cls = int(len(np.unique(y_train)))
    n_samples, n_features = X_train.shape[0], X_train.shape[1]

    if kernel == "linear":
        c = 1.0 if C is None else float(C)
        # n_samples > n_features → primal (dual=False) is faster / stable for HOG
        dual = False if n_samples > n_features else True
        clf = LinearSVC(
            C=c,
            max_iter=50_000,
            dual=dual,
            random_state=42,
        )
        if verbose:
            print(
                f"[SVM] fitting LinearSVC (C={c}) on {n_samples} samples, "
                f"{n_features} features, {n_cls} classes…",
                flush=True,
            )
    else:
        c = 10.0 if C is None else float(C)
        clf = SVC(kernel="rbf", C=c, gamma="scale", probability=True, random_state=42)
        if verbose:
            print(
                f"[SVM] fitting RBF SVC (C={c}) on {n_samples} samples, "
                f"{n_features} features, {n_cls} classes (no per-iter progress)…",
                flush=True,
            )

    clf.fit(X_train, y_train)
    joblib.dump(clf, out_path)
    print(f"SVM saved to {out_path}")
    return clf


def svm_top1_accuracy(
    clf: LinearSVC | SVC,
    X: np.ndarray,
    y: np.ndarray,
    *,
    verbose: bool = False,
) -> float:
    """Fraction of correct labels (Top-1)."""
    if verbose:
        print(f"[SVM] predicting on {X.shape[0]} rows…", flush=True)
    pred = clf.predict(X)
    return float(accuracy_score(y, pred))


def count_items_blob(img: np.ndarray) -> int:
    """SimpleBlobDetector count on a heavily blurred grayscale view."""
    if img.ndim != 3 or img.shape[2] != 3:
        raise ValueError("count_items_blob expects BGR (H, W, 3).")
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    blur = cv2.GaussianBlur(gray, (11, 11), 0)
    params = cv2.SimpleBlobDetector_Params()
    params.filterByArea = True
    params.minArea = 500
    detector = cv2.SimpleBlobDetector_create(params)
    return len(detector.detect(blur))


def _unimib_txt_instance_count(txt_path: Path) -> int:
    """Instances in UNIMIB-style one-line polygon dump (see Food-Instance-Segmentation)."""
    raw = txt_path.read_text(encoding="utf-8", errors="ignore").strip()
    if not raw:
        return 0
    line = raw.splitlines()[0]
    segments = [s for s in line.split("]")[:-2] if s.strip()]
    return len(segments)


def _coco_image_stem_instance_counts(data: dict) -> dict[str, int]:
    """Map tray image stem → instance count from a COCO-style dict (``images`` + ``annotations``)."""
    images = data.get("images") or []
    anns = data.get("annotations") or []
    id_to_stem: dict[int, str] = {}
    for im in images:
        mid = im.get("id")
        if mid is None:
            continue
        fn = im.get("file_name") or ""
        id_to_stem[int(mid)] = Path(str(fn)).stem
    counts: dict[str, int] = {}
    for ann in anns:
        iid = ann.get("image_id")
        if iid is None:
            continue
        stem = id_to_stem.get(int(iid))
        if stem is None:
            continue
        counts[stem] = counts.get(stem, 0) + 1
    return counts


@lru_cache(maxsize=32)
def _unimib_json_stem_to_count(path_resolved: str) -> dict[str, int]:
    """Parse UNIMIB split JSON and return ``stem -> instance_count`` (cached)."""
    raw = json.loads(Path(path_resolved).read_text(encoding="utf-8"))
    if not isinstance(raw, dict):
        raise TypeError(f"Expected JSON object at {path_resolved}, got {type(raw).__name__}")
    if "images" in raw and "annotations" in raw:
        return _coco_image_stem_instance_counts(raw)
    out: dict[str, int] = {}
    for k, v in raw.items():
        if not isinstance(v, list):
            continue
        out[str(k)] = len(v)
    if not out:
        raise ValueError(
            f"No countable image entries in {path_resolved} "
            f"(expected COCO with images/annotations or id→[instances] map)."
        )
    return out


def unimib_pre8_split_annotation_path(pre8_root: Path | str, split: str) -> Path | None:
    """Resolve annotation file for Kaggle ``pre8/pre8`` layout.

    Tries, in order:

    1. ``{pre8_root}/{split}/annotation.json`` (per-split copy)
    2. ``{pre8_root}/annotationtrain.json`` / ``annotationtest.json`` / ``annotationval.json``
    """
    root = Path(pre8_root)
    s = split.lower().strip()
    if s not in ("train", "test", "val"):
        raise ValueError(f"split must be train|test|val, got {split!r}")

    local = root / s / "annotation.json"
    if local.is_file():
        return local

    names = {
        "train": "annotationtrain.json",
        "test": "annotationtest.json",
        "val": "annotationval.json",
    }
    cand = root / names[s]
    return cand if cand.is_file() else None


def unimib_pre8_instance_count(split_json: Path | str, image_stem: str) -> int:
    """Instance count for one tray from a split JSON (native id→list **or** COCO ``images``/``annotations``).

    ``image_stem`` is the filename without extension (e.g. ``20151130_113729`` for ``…/20151130_113729.jpg``).
    """
    p = Path(split_json).resolve()
    if not p.is_file():
        raise FileNotFoundError(f"Split annotation JSON not found: {p}")
    counts = _unimib_json_stem_to_count(str(p))
    if image_stem not in counts:
        raise KeyError(f"No annotations for image id {image_stem!r} in {p.name}")
    return counts[image_stem]


def ground_truth_instance_count(
    annotation_path: str | Path,
    *,
    image_stem: str | None = None,
) -> int:
    """Best-effort instance count (VOC XML, UNIMIB ``.txt``, or JSON).

    For **pre8** split JSON (dict of image id → instance list), pass ``image_stem`` matching the
    filename without extension (e.g. ``20151130_113729`` for ``20151130_113729.jpg``).
    """
    p = Path(annotation_path)
    if not p.is_file():
        raise FileNotFoundError(f"Annotation not found: {p}")

    suf = p.suffix.lower()
    if suf == ".xml":
        if image_stem is not None:
            raise ValueError("image_stem is only used with JSON polygon splits.")
        root = ET.parse(p).getroot()
        return len(root.findall("object"))
    if suf == ".txt":
        if image_stem is not None:
            raise ValueError("image_stem is only used with JSON polygon splits.")
        return _unimib_txt_instance_count(p)
    if suf == ".json":
        if image_stem is not None:
            return unimib_pre8_instance_count(p, image_stem)
        data = json.loads(p.read_text(encoding="utf-8"))
        if isinstance(data, list):
            return len(data)
        if isinstance(data, dict):
            if len(data) == 1:
                _, v = next(iter(data.items()))
                if isinstance(v, list):
                    return len(v)
            if "objects" in data and isinstance(data["objects"], list):
                return len(data["objects"])
        raise ValueError(f"Unsupported JSON layout for counting: {p}")

    raise ValueError(f"Unsupported annotation extension: {p.suffix}")


def build_hog_matrix(
    image_paths: Iterable[str | Path],
    label_ids: Iterable[int],
    *,
    pixels_per_cell: Tuple[int, int] = (16, 16),
    cells_per_block: Tuple[int, int] = (2, 2),
    resize: Tuple[int, int] = (128, 128),
    progress_every: int | None = None,
    progress_label: str = "",
) -> Tuple[np.ndarray, np.ndarray]:
    """Stack HOG features and parallel integer labels.

    If ``progress_every`` is a positive integer, print ``i/total`` every that many
    images (plus first and last) so long Colab runs show liveness. ``progress_label``
    is optional text after ``[HOG]`` (e.g. ``\"train\"``).

    HOG defaults match the original baseline: resize to 128×128 with
    ``pixels_per_cell=(16, 16)`` and ``cells_per_block=(2, 2)``. Pass different
    values here to run ablations, and use the exact same values for train/val/test.
    """
    pairs = list(zip(image_paths, label_ids))
    n = len(pairs)
    tag = f"[HOG {progress_label}]" if progress_label.strip() else "[HOG]"
    xs: list[np.ndarray] = []
    ys: list[int] = []
    for i, (path, y) in enumerate(pairs):
        path = Path(path)
        img = cv2.imread(str(path), cv2.IMREAD_COLOR)
        if img is None:
            print(f"[build_hog_matrix] skip (unreadable): {path}")
            continue
        xs.append(
            extract_hog(
                img,
                pixels_per_cell=pixels_per_cell,
                cells_per_block=cells_per_block,
                resize=resize,
            )
        )
        ys.append(int(y))
        if progress_every is not None and progress_every > 0 and n > 0:
            scanned = i + 1
            if scanned == 1 or scanned == n or scanned % progress_every == 0:
                print(
                    f"{tag} scanned {scanned}/{n} images, {len(xs)} feature rows ({path.name})",
                    flush=True,
                )
    if not xs:
        raise RuntimeError("No rows were produced for HOG matrix.")
    if progress_every is not None and progress_every > 0:
        print(f"{tag} done: {len(xs)} rows × {xs[0].shape[0]} HOG dims", flush=True)
    return np.stack(xs, axis=0), np.array(ys, dtype=np.int64)


def imagefolder_class_names(root: Path | str) -> list[str]:
    """Sorted ImageFolder class names under ``root``."""
    root = Path(root)
    if not root.is_dir():
        raise FileNotFoundError(f"ImageFolder root not found: {root}")

    classes = sorted([d for d in root.iterdir() if d.is_dir()], key=lambda p: p.name)
    if not classes:
        raise RuntimeError(f"No class subfolders under {root}")
    return [c.name for c in classes]


def stratified_paths_from_imagefolder(
    root: Path,
    extensions: Tuple[str, ...] = (".jpg", ".jpeg", ".png"),
    max_per_class: int | None = 30,
    seed: int = 0,
    class_names: list[str] | None = None,
) -> Tuple[list[Path], list[int]]:
    """Collect ``(path, class_index)`` from an ImageFolder-style tree.

    Pass ``class_names`` from the training split to force val/test labels to use
    the exact same class→index mapping. Without it, labels are assigned from the
    sorted subfolders under ``root`` (ImageFolder's default behaviour).
    """
    root = Path(root)
    if not root.is_dir():
        raise FileNotFoundError(f"ImageFolder root not found: {root}")

    if class_names is None:
        class_names = imagefolder_class_names(root)
    else:
        missing = [name for name in class_names if not (root / name).is_dir()]
        if missing:
            raise RuntimeError(f"{root} is missing class folders: {missing[:5]}")

    class_to_idx = {name: i for i, name in enumerate(class_names)}
    rng = np.random.default_rng(seed)
    paths: list[Path] = []
    labels: list[int] = []

    for cls_name in class_names:
        cls_dir = root / cls_name
        files = [
            p
            for p in cls_dir.iterdir()
            if p.suffix.lower() in extensions and p.is_file()
        ]
        if not files:
            continue
        rng.shuffle(files)
        take = files if max_per_class is None else files[:max_per_class]
        idx = class_to_idx[cls_name]
        paths.extend(take)
        labels.extend([idx] * len(take))

    if not paths:
        raise RuntimeError("No images were collected.")
    return paths, labels
