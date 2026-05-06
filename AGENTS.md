# Food Recognition & Item Counting System

## AGENTS.md — Project Reference for AI-Assisted Development

**Runtime:** Google Colab (Tesla T4, 16 GB VRAM)  
**Course:** Image Processing  
**Deadline:** Presentation 5 May 2025  
**Team size:** 3–4 members

---

## Directory Structure

All project files live on Google Drive so they survive session disconnects.

```
MyDrive/food_project/
├── AGENTS.md
├── data/
│   ├── food101/                  # Downloaded from Kaggle
│   │   ├── images/               # 101 category folders
│   │   └── meta/
│   │       ├── train.txt
│   │       └── test.txt
│   ├── uecfood256/               # Downloaded from foodcam.mobi
│   │   └── UECFOOD256/
│   │       └── <category_id>/
│   │           ├── *.jpg
│   │           └── bb_info.txt   # Bounding box annotations
│   └── unimib2016/               # Canteen tray images with boxes
│       ├── images/
│       └── annotations/
│
├── datasets/                     # Processed, model-ready splits
│   ├── food101_clf/              # train/ val/ test/ (for EfficientNet)
│   └── uecfood256_yolo/          # images/ labels/ data.yaml (for YOLOv8)
│       ├── images/
│       │   ├── train/
│       │   └── val/
│       ├── labels/
│       │   ├── train/            # .txt files with YOLO box coords
│       │   └── val/
│       └── data.yaml
│
├── notebooks/                    # One notebook per student
│   ├── student1_preprocessing.ipynb
│   ├── student2_classical.ipynb
│   ├── student3_deeplearning.ipynb
│   └── student4_optional.ipynb
│
├── src/
│   ├── preprocess.py
│   ├── filters.py
│   ├── augment.py
│   ├── classical.py
│   ├── convert_uec_to_yolo.py
│   ├── train_efficientnet.py
│   ├── train_yolov8.py
│   ├── evaluate.py
│   └── visualize.py
│
├── models/
│   ├── svm_baseline.pkl
│   ├── efficientnet_food101.pt
│   └── yolov8s_uecfood/
│       └── weights/
│           └── best.pt
│
└── results/
    ├── classification_report.txt
    ├── detection_metrics.txt
    ├── counting_mae.txt
    ├── confusion_matrix.png
    └── gradcam/
```

---

## Colab Setup — Run This First in Every Notebook

Paste this block at the top of every notebook. It mounts Drive, sets the
project root, and installs the packages Colab does not pre-install.

```python
# ── 1. Mount Google Drive ──────────────────────────────────────────────────
from google.colab import drive
drive.mount('/content/drive')

PROJECT = "/content/drive/MyDrive/food_project"

# ── 2. GPU sanity check ────────────────────────────────────────────────────
import torch
print(torch.cuda.get_device_name(0))                          # Tesla T4
print(f"{torch.cuda.get_device_properties(0).total_memory / 1e9:.1f} GB VRAM")

# ── 3. Install packages not pre-installed on Colab ─────────────────────────
# torch, torchvision, opencv-python, sklearn, numpy, matplotlib are
# already available — do NOT reinstall them (slows startup, risks conflicts)
!pip install -q timm ultralytics grad-cam scikit-image
```

---

## Datasets

### Food-101 (classification training)

```python
# Upload your kaggle.json first (one-time setup per session)
from google.colab import files
files.upload()                    # select kaggle.json from your computer
!mkdir -p ~/.kaggle
!mv kaggle.json ~/.kaggle/
!chmod 600 ~/.kaggle/kaggle.json

# Download + unzip into Drive (only needs to run once — data persists on Drive)
import os
if not os.path.exists(f"{PROJECT}/data/food101/images"):
    !kaggle datasets download -d dansbecker/food-101 -p {PROJECT}/data/food101
    !unzip -q {PROJECT}/data/food101/food-101.zip -d {PROJECT}/data/food101
    print("Done")
else:
    print("Already downloaded")
```

Build the ImageFolder tree for Student 2 / Student 3 (run once after images exist):

```bash
python {PROJECT}/src/build_food101_clf.py --project {PROJECT} --symlink
# After an interrupt, same command with --resume skips files that already look done.
# Omit --symlink on Windows if symlinks fail; that mode copies files (slower, larger).
```

Reads `data/food101/meta/train.txt` and `test.txt` (lines like `apple_pie/1011328`), copies or links `*.jpg` into `datasets/food101_clf/{train,val,test}/`. The official **test** split goes to `test/`; **train** is split **90% / 10%** per class into `train/` and `val/` (seed 42). Use `--val-fraction 0.15` to change the holdout.

**Faster on Colab (avoid 100k Drive-to-Drive copies):** build from Hugging Face [`ethz/food101`](https://huggingface.co/datasets/ethz/food101) — same 75,750 / 25,250 official split; HF names the test split `validation`. Write to **local** disk first, then **one archive** to Drive (see below — prefer **`.tar` without compression** over `zip`: JPEGs barely shrink, and `zip` spends time compressing).

**Write straight to Drive (simplest, no zip):** same splits, but ~100k files on Drive can be slow.

```bash
pip install -q datasets
python {PROJECT}/src/build_food101_clf_hf.py --project {PROJECT}
# → {PROJECT}/datasets/food101_clf/{train,val,test}/...
```

**CPU session — build on `/content`, pack one `.tar` to Drive (no compression = fast):**

```bash
pip install -q datasets
python {PROJECT}/src/build_food101_clf_hf.py --out /content/food101_clf
mkdir -p {PROJECT}/datasets
cd /content && tar -cf {PROJECT}/datasets/food101_clf.tar food101_clf
```

(`cd /content` so the archive top-level is `food101_clf/…`.)  
Optional smaller archive (slower): `tar -czf …/food101_clf.tar.gz food101_clf` — JPEGs gain little from gzip.

**Recommended Colab workflow — only the `.tar` lives on Drive; unpack to `/content` every session**

Extracting 100k files **onto Drive** is slow. Keep **`{PROJECT}/datasets/food101_clf.tar`** as the only large artifact on Drive; **each new runtime** unpack to **local** disk (fast I/O for training):

```bash
python {PROJECT}/src/colab_unpack_food101_clf.py --project {PROJECT}
# Optional: copy the archive to /content first, then extract (often fastest)
python {PROJECT}/src/colab_unpack_food101_clf.py --project {PROJECT} --copy-first
```

This creates **`/content/food101_clf/{train,val,test}/`**. Point Student 2 / 3 at:

```python
TRAIN_ROOT = Path("/content/food101_clf/train")
VAL_ROOT = Path("/content/food101_clf/val")
```

Re-run the unpack script (or the `tar` commands below) **after every** Colab reconnect — `/content` is wiped when the VM ends.

Shell equivalent of the helper:

```bash
rm -rf /content/food101_clf
tar -xf {PROJECT}/datasets/food101_clf.tar -C /content
```

**One-time — create the archive on Drive (Python paths):**

```python
import subprocess
from pathlib import Path

PROJECT = Path("/content/drive/MyDrive/food_project")
archive = PROJECT / "datasets" / "food101_clf.tar"
archive.parent.mkdir(parents=True, exist_ok=True)
subprocess.run(["bash", "-lc", f"cd /content && tar -cf '{archive}' food101_clf"], check=True)
```

### UECFOOD256 (detection + counting training)

```python
# Manual download — no Kaggle API available for this one:
# 1. Go to http://foodcam.mobi/dataset256.html
# 2. Download the zip (~1.2 GB)
# 3. Upload to Drive at: MyDrive/food_project/data/uecfood256/

# Then convert bb_info.txt annotations to YOLO format (run once):
import os
if not os.path.exists(f"{PROJECT}/datasets/uecfood256_yolo/data.yaml"):
    !python {PROJECT}/src/convert_uec_to_yolo.py \
        --input  {PROJECT}/data/uecfood256/UECFOOD256 \
        --output {PROJECT}/datasets/uecfood256_yolo \
        --split  0.85
else:
    print("Already converted")
```

**What convert_uec_to_yolo.py does:**
Each `bb_info.txt` has rows: `img_id  x1  y1  x2  y2  category_id`
The script converts each box to YOLO format `class cx cy w h` (normalised 0–1)
and writes one `.txt` per image in `labels/`.

> ⚠️ UECFOOD256 category IDs start at **1**, not 0. The convert script must
> subtract 1 before writing the YOLO class index, otherwise class 0 is skipped
> and all labels are off by one.

### UNIMIB2016 (counting evaluation)

The official release is sometimes shared via the authors’ GitHub
(`https://github.com/juanlpnl/UNIMIB2016`). If that is unavailable, use a public
mirror on Kaggle (same dataset: tray photos + polygon-style instance
annotations). **Still cite the original UNIMIB2016 paper / DISCO lab** in your
report and state where you downloaded the files (Kaggle vs. authors).

**Kaggle mirror (works with `kaggle.json` like Food-101):**  
https://www.kaggle.com/datasets/dangvanthuc0209/unimib2016

```python
# Download the mirror into Drive (requires ~/.kaggle/kaggle.json, same as Food-101).
import os, glob, zipfile

dst = f"{PROJECT}/data/unimib2016"
os.makedirs(dst, exist_ok=True)

if not os.path.isdir(f"{dst}/images"):
    !kaggle datasets download -d dangvanthuc0209/unimib2016 -p {dst}
    for z in glob.glob(f"{dst}/*.zip"):
        with zipfile.ZipFile(z, "r") as zf:
            zf.extractall(dst)
        print("extracted:", z)
    print("Next: rename/move subfolders to images/ and annotations/ if needed")
else:
    print("Already present")

# Kaggle ``pre8/pre8`` layout (supported by ``student2`` + ``src.classical``):
#   data/unimib2016/pre8/pre8/
#     annotationtrain.json   annotationtest.json   annotationval.json   # optional
#     train/   test/   val/          # tray images here or under train/img/, …
#       annotation.json         # optional per-split copy of the same data
#
# Each split JSON is either:
#   • a dict ``image_id -> [ { "pasta": {"BR": [...], "BB": [...]} }, ... ]``, or
#   • COCO-style ``{ "images": [...], "annotations": [...] }``.
#
# Legacy flat layout still works:
#   data/unimib2016/images/          # tray .jpg / .png
#   data/unimib2016/annotations/     # per-image .txt / .xml (or annotations_txt/)
```

If you use another archive layout, symlink or copy files so one of the
trees above matches, or adapt paths in `notebooks/student2_classical.ipynb`.

---

## Student 1 — Preprocessing & Filtering

**File:** `src/preprocess.py`, `src/filters.py`, `src/augment.py`
**Notebook:** `notebooks/student1_preprocessing.ipynb`

```python
import cv2
import numpy as np
from torchvision import transforms

# ── preprocess.py ──────────────────────────────────────────────────────────

def load_and_resize(img_path, size=(640, 640)) -> np.ndarray:
    """Load image, resize to square, return uint8 BGR array."""
    img = cv2.imread(img_path)
    return cv2.resize(img, size, interpolation=cv2.INTER_LINEAR)

def normalize_imagenet(img: np.ndarray) -> np.ndarray:
    """Normalise to ImageNet mean/std. Input: float32 [0,1] RGB."""
    mean = np.array([0.485, 0.456, 0.406])
    std  = np.array([0.229, 0.224, 0.225])
    return (img - mean) / std

def apply_clahe(img: np.ndarray, clip=2.0, tile=(8, 8)) -> np.ndarray:
    """CLAHE on L channel (LAB colour space). Input: uint8 BGR."""
    lab        = cv2.cvtColor(img, cv2.COLOR_BGR2LAB)
    l, a, b    = cv2.split(lab)
    clahe      = cv2.createCLAHE(clipLimit=clip, tileGridSize=tile)
    l_eq       = clahe.apply(l)
    return cv2.cvtColor(cv2.merge([l_eq, a, b]), cv2.COLOR_LAB2BGR)

def denoise_gaussian(img: np.ndarray, sigma=1.5) -> np.ndarray:
    ksize = int(6 * sigma + 1) | 1   # nearest odd number
    return cv2.GaussianBlur(img, (ksize, ksize), sigma)

# ── filters.py ────────────────────────────────────────────────────────────

def gaussian_blur(img, ksize=5) -> np.ndarray:
    return cv2.GaussianBlur(img, (ksize, ksize), 0)

def canny_edges(img, low=50, high=150) -> np.ndarray:
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    return cv2.Canny(gray, low, high)

def morphological_ops(mask, op="dilate", ksize=3) -> np.ndarray:
    kernel = np.ones((ksize, ksize), np.uint8)
    fn     = cv2.dilate if op == "dilate" else cv2.erode
    return fn(mask, kernel, iterations=1)

# ── augment.py ────────────────────────────────────────────────────────────

def get_train_transforms(size=640):
    return transforms.Compose([
        transforms.Resize((size, size)),
        transforms.RandomHorizontalFlip(),
        transforms.RandomRotation(15),
        transforms.ColorJitter(brightness=0.3, contrast=0.3, saturation=0.3),
        transforms.RandomErasing(p=0.2),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
    ])

def get_val_transforms(size=640):
    return transforms.Compose([
        transforms.Resize((size, size)),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
    ])
```

### Deliverable checklist

- CLAHE before/after comparison figure saved to `results/`
- Canny edge output on 3 sample images saved to `results/`
- Augmented sample grid (8 variants of one image) saved to `results/`
- Preprocessing pipeline runs end-to-end on a full Food-101 batch

---

## Student 2 — Classical Methods & Baseline

**File:** `src/classical.py`
**Notebook:** `notebooks/student2_classical.ipynb`

```python
import cv2
import numpy as np
from scipy import ndimage
from skimage.feature import hog
from sklearn.svm import LinearSVC, SVC
import joblib

# ── Watershed segmentation ─────────────────────────────────────────────────

def watershed_segment(img: np.ndarray) -> np.ndarray:
    """Returns marker array: -1 = boundary, 1 = background, 2+ = regions."""
    gray  = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    blur  = cv2.GaussianBlur(gray, (5, 5), 0)
    _, th = cv2.threshold(blur, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    dist  = ndimage.distance_transform_edt(th)
    # Increase threshold (0.8) if over-segmenting, decrease (0.4) if under
    _, fg = cv2.threshold(dist, 0.7 * dist.max(), 255, 0)
    fg    = np.uint8(fg)
    bg    = cv2.dilate(th, np.ones((3, 3)), iterations=3)
    unk   = cv2.subtract(bg, fg)
    _, markers = cv2.connectedComponents(fg)
    markers = markers + 1
    markers[unk == 255] = 0
    return cv2.watershed(img, markers)

# ── HOG + SVM baseline ─────────────────────────────────────────────────────

def extract_hog(img, pixels_per_cell=(16, 16), cells_per_block=(2, 2)):
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    gray = cv2.resize(gray, (128, 128))
    return hog(gray, pixels_per_cell=pixels_per_cell,
               cells_per_block=cells_per_block, feature_vector=True)

def train_svm_baseline(X_train, y_train, out_path, *, kernel="linear"):
    n, d = X_train.shape
    if kernel == "linear":
        clf = LinearSVC(C=1.0, max_iter=50000, dual=(n <= d), random_state=42)
    else:
        clf = SVC(kernel="rbf", C=10, gamma="scale", probability=True, random_state=42)
    clf.fit(X_train, y_train)
    joblib.dump(clf, out_path)
    print(f"SVM saved to {out_path}")
    return clf

# ── Classical item counting ────────────────────────────────────────────────

def count_items_blob(img: np.ndarray) -> int:
    """Blob detector baseline counter."""
    gray   = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    blur   = cv2.GaussianBlur(gray, (11, 11), 0)
    params = cv2.SimpleBlobDetector_Params()
    params.filterByArea = True
    params.minArea      = 500
    detector = cv2.SimpleBlobDetector_create(params)
    return len(detector.detect(blur))
```

### Deliverable checklist

- Watershed output on 5 sample images saved to `results/`
- HOG feature visualisation on a sample image
- SVM trained, Top-1 accuracy on Food-101 val set recorded
- Blob detector count vs ground truth on 20 UNIMIB2016 images

---

## Student 3 — Deep Learning

**Files:** `src/convert_uec_to_yolo.py`, `src/train_efficientnet.py`, `src/train_yolov8.py`
**Notebook:** `notebooks/student3_deeplearning.ipynb`

### EfficientNet-B0 — Food Classification

```python
import timm, torch
from torch import nn
from torch.utils.data import DataLoader
from torchvision.datasets import ImageFolder

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

def build_model(num_classes=101):
    model = timm.create_model("efficientnet_b0", pretrained=True)
    # Freeze everything except last 2 blocks + classifier head
    for name, param in model.named_parameters():
        if not any(k in name for k in ["blocks.5", "blocks.6", "classifier"]):
            param.requires_grad = False
    model.classifier = nn.Linear(model.classifier.in_features, num_classes)
    return model.to(DEVICE)

def train(epochs=15, lr=1e-3, batch_size=64):
    # Colab (tar on Drive, unpack to /content): FOOD101_ROOT = "/content/food101_clf"
    food_root = f"{PROJECT}/datasets/food101_clf"
    train_ds = ImageFolder(f"{food_root}/train", transform=get_train_transforms())
    val_ds   = ImageFolder(f"{food_root}/val",   transform=get_val_transforms())
    train_dl = DataLoader(train_ds, batch_size=batch_size, shuffle=True,
                          num_workers=2, pin_memory=True)
    val_dl   = DataLoader(val_ds,   batch_size=batch_size, shuffle=False,
                          num_workers=2, pin_memory=True)

    model     = build_model()
    opt       = torch.optim.Adam(
                    filter(lambda p: p.requires_grad, model.parameters()), lr=lr)
    sched     = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
    criterion = nn.CrossEntropyLoss()

    best_acc = 0
    for epoch in range(epochs):
        model.train()
        for imgs, labels in train_dl:
            imgs, labels = imgs.to(DEVICE), labels.to(DEVICE)
            opt.zero_grad()
            loss = criterion(model(imgs), labels)
            loss.backward()
            opt.step()
        sched.step()

        # Save checkpoint to Drive after every epoch — survives disconnects
        acc = evaluate_top1(model, val_dl)
        print(f"Epoch {epoch+1}/{epochs}  val_top1={acc:.3f}")
        if acc > best_acc:
            best_acc = acc
            torch.save(model.state_dict(),
                       f"{PROJECT}/models/efficientnet_food101.pt")
            print("  checkpoint saved")

# Expected: ~82-85% Top-1 after 15 epochs (~45 min on T4)
# Baseline to beat: HOG+SVM ~55% Top-1
```

### YOLOv8s — Detection & Counting

```python
# ── Training ───────────────────────────────────────────────────────────────
!yolo train \
    model=yolov8s.pt \
    data={PROJECT}/datasets/uecfood256_yolo/data.yaml \
    epochs=50 \
    imgsz=640 \
    batch=32 \
    project={PROJECT}/models \
    name=yolov8s_uecfood \
    save=True \
    save_period=5        # checkpoint every 5 epochs — survives session drops

# ── Validation ────────────────────────────────────────────────────────────
!yolo val \
    model={PROJECT}/models/yolov8s_uecfood/weights/best.pt \
    data={PROJECT}/datasets/uecfood256_yolo/data.yaml

# ── Inference + counting ───────────────────────────────────────────────────
from ultralytics import YOLO

model = YOLO(f"{PROJECT}/models/yolov8s_uecfood/weights/best.pt")

def detect_and_count(img_path, conf=0.5):
    results = model(img_path, conf=conf)[0]
    count   = len(results.boxes)
    return results, count
```

**data.yaml — use the absolute Drive path, not a relative path:**

```yaml
path: /content/drive/MyDrive/food_project/datasets/uecfood256_yolo
train: images/train
val: images/val
nc: 256
names: [category_1, category_2, ...] # auto-generated by convert script
```

> ⚠️ YOLOv8 resolves paths from its working directory, which is `/content/`
> in Colab. Relative paths will silently fail to find your data.

### Deliverable checklist

- EfficientNet training loss/accuracy curve saved to `results/`
- Top-1 and Top-5 accuracy on Food-101 test set recorded
- YOLOv8 mAP@50 on UECFOOD256 val set recorded
- Counting MAE and RMSE on UNIMIB2016 recorded
- Grad-CAM heatmaps on 5 sample images saved to `results/gradcam/`

---

## Student 4 — Optional Pipeline

**Notebook:** `notebooks/student4_optional.ipynb`

```python
# CLIP must be installed from GitHub — it is not on PyPI
!pip install -q git+https://github.com/openai/CLIP.git
```

### Option A — CLIP zero-shot (no training required)

```python
import clip, torch
from PIL import Image

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
model, preprocess = clip.load("ViT-B/32", device=DEVICE)

food_classes = ["pizza", "sushi", "fried rice", "ramen", "burger"]  # extend as needed

def classify_zero_shot(img_path):
    img    = preprocess(Image.open(img_path)).unsqueeze(0).to(DEVICE)
    tokens = clip.tokenize([f"a photo of {c}" for c in food_classes]).to(DEVICE)
    with torch.no_grad():
        logits, _ = model(img, tokens)
    probs = logits.softmax(dim=-1)
    return food_classes[probs.argmax()]

# Note: CLIP will score lower than EfficientNet — it has no food-specific
# fine-tuning. Document this gap as part of the analysis (expected).
```

### Option B — Segment Anything Model (SAM)

```python
!pip install -q segment-anything
!wget -q https://dl.fbaipublicfiles.com/segment_anything/sam_vit_b_01ec64.pth \
    -O {PROJECT}/models/sam_vit_b.pth

from segment_anything import SamAutomaticMaskGenerator, sam_model_registry

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
sam = sam_model_registry["vit_b"](
        checkpoint=f"{PROJECT}/models/sam_vit_b.pth").to(DEVICE)
gen = SamAutomaticMaskGenerator(sam)

def segment_and_count(img: np.ndarray):
    masks = gen.generate(img)
    large = [m for m in masks if m["area"] > 2000]   # filter noise
    return large, len(large)
```

---

## Evaluation

**File:** `src/evaluate.py`

```python
import numpy as np
import torch
from pytorch_grad_cam import GradCAM
from pytorch_grad_cam.utils.image import show_cam_on_image

# ── Classification ─────────────────────────────────────────────────────────

def top_k_accuracy(logits: torch.Tensor, labels: torch.Tensor, k=5) -> float:
    topk = logits.topk(k, dim=1).indices
    return (topk == labels.unsqueeze(1)).any(dim=1).float().mean().item()

# ── Counting ───────────────────────────────────────────────────────────────

def counting_metrics(pred_counts, true_counts) -> dict:
    errs = np.array(pred_counts) - np.array(true_counts)
    return {
        "MAE":  round(float(np.abs(errs).mean()), 3),
        "RMSE": round(float(np.sqrt((errs ** 2).mean())), 3)
    }

# ── Grad-CAM ───────────────────────────────────────────────────────────────

def make_gradcam(model, img_tensor, target_layer):
    cam  = GradCAM(model=model, target_layers=[target_layer])
    mask = cam(input_tensor=img_tensor.unsqueeze(0))[0]
    return mask    # overlay with show_cam_on_image(rgb_img_float, mask)
```

---

## Expected Results

| Metric                  | Classical baseline   | Deep learning target   |
| ----------------------- | -------------------- | ---------------------- |
| Food-101 Top-1 accuracy | ~55% (HOG+SVM)       | >80% (EfficientNet-B0) |
| Food-101 Top-5 accuracy | ~80% (HOG+SVM)       | >95% (EfficientNet-B0) |
| UECFOOD256 mAP@50       | n/a                  | >45% (YOLOv8s)         |
| UNIMIB2016 count MAE    | ~2.5 (blob detector) | <1.5 (YOLOv8s)         |

---

## Common Issues

**CUDA out of memory**
Reduce `batch=32` to `batch=16` for YOLOv8, or set `imgsz=320`.
For EfficientNet, reduce `batch_size=64` to `batch_size=32`.

**Session disconnects mid-training**
This is the biggest Colab risk. Mitigate with:

- `save_period=5` in the YOLOv8 train command (checkpoints every 5 epochs)
- EfficientNet saves to Drive after every epoch (already in the code above)
- Keep the browser tab active — Colab disconnects idle sessions after ~90 min

**UECFOOD256 category IDs start at 1, not 0**
Subtract 1 in `convert_uec_to_yolo.py` before writing the YOLO class index.
Otherwise class 0 is skipped and all labels are off by one.

**YOLOv8 cannot find dataset**
Use absolute Drive paths in `data.yaml` (see note above).
Verify with: `!ls {PROJECT}/datasets/uecfood256_yolo/images/train | head`

**Watershed over-segments**
Increase the distance transform threshold from `0.7` to `0.8`, or apply
morphological opening before the distance transform step.

**EfficientNet overfits early**
`RandomErasing(p=0.2)` is already in the augmentation pipeline. If still
overfitting, add `weight_decay=1e-4` to the Adam optimiser.

**CLIP accuracy lower than EfficientNet**
Expected — CLIP is zero-shot with no food-specific fine-tuning.
Document this gap as part of the Student 4 analysis section.

**RuntimeError: Expected all tensors to be on the same device**
Add `.to(DEVICE)` to input tensors inside the training loop and confirm
the model was moved with `.to(DEVICE)` before the loop starts.

---

## Presentation Checklist (5 May)

- Problem & motivation slide
- Dataset overview slide (Food-101, UECFOOD256, UNIMIB2016)
- Pipeline diagram slide
- Preprocessing before/after figures (CLAHE, Canny, augmentation grid)
- Classical segmentation output + SVM baseline accuracy
- EfficientNet training curves + Top-1/Top-5 results
- YOLOv8 detection demo images + mAP table
- Counting comparison: blob detector MAE vs YOLOv8 MAE on UNIMIB2016
- Grad-CAM heatmaps (5 examples showing model attention)
- Confusion matrix (top 20 classes)
- Conclusions & limitations slide

# Behavioral guidelines to reduce common LLM coding mistakes. Merge with project-specific instructions as needed.

**Tradeoff:** These guidelines bias toward caution over speed. For trivial tasks, use judgment.

## 1. Think Before Coding

**Don't assume. Don't hide confusion. Surface tradeoffs.**

Before implementing:

- State your assumptions explicitly. If uncertain, ask.
- If multiple interpretations exist, present them - don't pick silently.
- If a simpler approach exists, say so. Push back when warranted.
- If something is unclear, stop. Name what's confusing. Ask.

## 2. Simplicity First

**Minimum code that solves the problem. Nothing speculative.**

- No features beyond what was asked.
- No abstractions for single-use code.
- No "flexibility" or "configurability" that wasn't requested.
- No error handling for impossible scenarios.
- If you write 200 lines and it could be 50, rewrite it.

Ask yourself: "Would a senior engineer say this is overcomplicated?" If yes, simplify.

## 3. Surgical Changes

**Touch only what you must. Clean up only your own mess.**

When editing existing code:

- Don't "improve" adjacent code, comments, or formatting.
- Don't refactor things that aren't broken.
- Match existing style, even if you'd do it differently.
- If you notice unrelated dead code, mention it - don't delete it.

When your changes create orphans:

- Remove imports/variables/functions that YOUR changes made unused.
- Don't remove pre-existing dead code unless asked.

The test: Every changed line should trace directly to the user's request.

## 4. Goal-Driven Execution

**Define success criteria. Loop until verified.**

Transform tasks into verifiable goals:

- "Add validation" → "Write tests for invalid inputs, then make them pass"
- "Fix the bug" → "Write a test that reproduces it, then make it pass"
- "Refactor X" → "Ensure tests pass before and after"

For multi-step tasks, state a brief plan:

```
1. [Step] → verify: [check]
2. [Step] → verify: [check]
3. [Step] → verify: [check]
```

Strong success criteria let you loop independently. Weak criteria ("make it work") require constant clarification.

---

**These guidelines are working if:** fewer unnecessary changes in diffs, fewer rewrites due to overcomplication, and clarifying questions come before implementation rather than after mistakes.
