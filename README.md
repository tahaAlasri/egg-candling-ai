# Egg Candling AI

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/tahaAlasri/egg-candling-ai/blob/main/colab_train.ipynb)

An end-to-end computer vision pipeline for classifying chicken egg candling images using **Ultralytics YOLO11m-cls (`320x320`)** and exporting verified **TensorFlow Lite (`.tflite`)** models for offline, on-device mobile inference.

Companion mobile app: **[HatchLens](https://github.com/tahaAlasri/hatchlens)**

---

## Overview

During poultry incubation, candling eggs with a bright light reveals whether an embryo is developing. **Egg Candling AI** automates this inspection pipeline—from secure dataset acquisition and deduplication to training and mobile deployment—enabling real-time classification directly on smartphones via [HatchLens](https://github.com/tahaAlasri/hatchlens) without requiring an internet connection.

---

## Dataset & Model Performance

The current production model is trained on **2,459 unique images** after automated image validation, class unification (`--schema full_4class`), and duplicate removal (exact `SHA-256` + perceptual `dHash`) with an 80/20 stratified train/validation split.

### Class Distribution

| Class | Description | Train | Validation | Total |
| :--- | :--- | :---: | :---: | :---: |
| `alive` | Fertile egg with a developing living embryo | 710 | 178 | **888** |
| `infertile` | Unfertilized / clear egg | 618 | 154 | **772** |
| `not_egg` | Non-egg objects & backgrounds (reject class) | 639 | 160 | **799** |
| **Total** | **3 active classes** | **1,967** | **492** | **2,459** |

### Model Metrics & Exported Artifacts

| Metric / Artifact | Value |
| :--- | :--- |
| **Base Architecture** | `yolo11n-cls.pt` |
| **Input Resolution** | `224 x 224` |
| **Top-1 Validation Accuracy** | **`97.97%`** (`top1_accuracy = 0.9797`) |
| **Best Epoch / Validation Loss** | Epoch **18** (`val/loss = 0.048`) |
| **PyTorch Weights (`best.pt`)** | ~3.0 MB |
| **Mobile Export (`best.tflite`)** | ~5.9 MB |

---

## Project Structure

```text
egg-candling-ai/
├── configs/
│   └── class_mapping.yaml       # Extensible class schemas (basic_3class, full_4class, embryo_age)
├── scripts/
│   ├── download_datasets.py     # Searches & downloads Kaggle/Roboflow egg datasets + not_egg samples
│   ├── prepare_data.py          # Validates images, crops YOLO boxes, unifies classes, deduplicates & splits 80/20
│   ├── train.py                 # Trains YOLO11m-cls (320px), syncs Drive checkpoints, exports verified Float32 TFLite
│   ├── export_and_verify.py     # Reproducible TFLite export/normalization (float32/float16), verification & confusion matrix
│   └── predict.py               # Single-image inference (imgsz=320) supporting both .pt and .tflite (CLI & JSON)
├── tests/
│   └── test_pipeline.py         # Unit tests for export normalization, TFLite verification, labels, and inference
├── colab_train.ipynb            # Ready-to-run Google Colab training & Google Drive export notebook
├── requirements.txt             # Python dependencies
└── .env.example                 # Environment variable template for API tokens
```

### Scripts Summary

- **`scripts/download_datasets.py`** — Authenticates securely via `KAGGLE_API_TOKEN` (and optionally `ROBOFLOW_API_KEY`), discovers chicken egg candling datasets on Kaggle (including fertile/infertile and dead/blood-ring queries), and optionally extracts ~800 diverse non-egg images into `data/raw/not_egg_dataset/not_egg/` via `--include-not-egg`.
- **`scripts/prepare_data.py`** — Scans classification folders, Roboflow `_classes.csv`, and YOLO detection datasets (`data.yaml` + `.txt` labels, auto-cropping bounding boxes), removes corrupted files, maps heterogeneous labels using `configs/class_mapping.yaml`, deduplicates with `SHA-256` and `dHash`, and generates a stratified 80/20 split in `dataset_unified/`.
- **`scripts/train.py`** — Trains `yolo11m-cls.pt` at `imgsz=320` (`epochs=60`, `patience=15`, `AdamW`, `cos_lr`, `label_smoothing=0.05`, strong candling augmentations), supports Drive checkpoint backups/auto-resume, exports Float32 `best.tflite`, and saves `weights/training_metadata.json`.
- **`scripts/export_and_verify.py`** — Reproducibly exports and verifies `best.pt` / `best.tflite` (safely handling `best_float32.tflite`, `best_float16.tflite`, and `best_saved_model/*.tflite`), writes `labels.txt`, checks tensor shapes/dtypes, and locates or generates `confusion_matrix_normalized.png` without missing-file `RuntimeError`s.
- **`scripts/predict.py`** — Runs classification (`imgsz=320`) on a single image using either `.pt` or `.tflite` weights (or an export directory) and outputs predicted class and full class probability distribution (plain text or `--json`).

---

## Usage

### Option 1: Train on Google Colab (Recommended)

Launch the notebook directly in Google Colab (enable **T4 GPU** under `Runtime` → `Change runtime type`):

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/tahaAlasri/egg-candling-ai/blob/main/colab_train.ipynb)

Add your `KAGGLE_API_TOKEN` in **Colab Secrets** (optional: place custom Roboflow `.zip` archives inside `/content/drive/MyDrive/egg-candling-custom/` to auto-extract them before data preparation), then run all cells sequentially. Trained weights (`best.pt`, `best.tflite`) and training plots are automatically backed up to Google Drive.

### Option 2: Run Locally

#### 1. Install Dependencies & Configure Credentials
```bash
python3 -m venv .venv
source .venv/bin/activate
pip install --upgrade pip
pip install -r requirements.txt

cp .env.example .env
# Edit .env and set KAGGLE_API_TOKEN=KGAT_... (never commit .env)
```

#### 2. Download Datasets
```bash
python scripts/download_datasets.py \
  --max-datasets 8 \
  --max-size-mb 1500 \
  --skip-roboflow \
  --include-not-egg \
  --not-egg-count 800
```

#### 3. Clean, Unify, Deduplicate & Split
```bash
python scripts/prepare_data.py \
  --input-dir data/raw \
  --output-dir dataset_unified \
  --schema full_4class \
  --train-ratio 0.8 \
  --dedup-mode both
```

#### 4. Train & Export to TFLite
```bash
python scripts/train.py \
  --model yolo11m-cls.pt \
  --imgsz 320 \
  --epochs 60 \
  --patience 15 \
  --batch 32 \
  --export-tflite
```

#### 5. Reproducible Export, TFLite Verification & Confusion Matrix
```bash
# Export/verify from a Google Drive export folder (e.g. on Colab after mounting Drive):
python scripts/export_and_verify.py \
  --export-dir /content/drive/MyDrive/egg-candling-ai-exports/yolo11m_cls_320_20270101_210605 \
  --data dataset_unified \
  --imgsz 320

# Verify already-exported TFLite without re-exporting:
python scripts/export_and_verify.py \
  --export-dir /content/drive/MyDrive/egg-candling-ai-exports/yolo11m_cls_320_20270101_210605 \
  --skip-export

# Dry-run path & config check:
python scripts/export_and_verify.py --export-dir /path/to/export_dir --dry-run
```

#### 6. Run Single-Image Inference (`.pt` or `.tflite` at `imgsz=320`)
```bash
# Using PyTorch weights (.pt):
python scripts/predict.py path/to/egg.jpg --weights weights/best.pt --imgsz 320

# Using exported TFLite weights (.tflite) with sibling training_metadata.json / labels.txt:
python scripts/predict.py path/to/egg.jpg \
  --weights /content/drive/MyDrive/egg-candling-ai-exports/yolo11m_cls_320_20270101_210605/best.tflite \
  --imgsz 320

# Pass an export directory directly with JSON output (preferring TFLite):
python scripts/predict.py --image path/to/egg.jpg \
  --weights /content/drive/MyDrive/egg-candling-ai-exports/yolo11m_cls_320_20270101_210605 \
  --prefer-tflite --json
```

#### 7. Run Unit Tests
```bash
python3 -m unittest discover -s tests -v
```

---

## Roadmap

- **`dead` Class Support (Dead Embryo / Blood Ring):** Collect and annotate local candling images of blood rings and early/late embryonic mortality to activate full 4-class training (`alive`, `dead`, `infertile`, `not_egg`) using the preconfigured `full_4class` schema in `configs/class_mapping.yaml`.
- **Embryo Age Estimation (`embryo_age`):** Expand local dataset labeling by incubation week (`alive_day_1_7`, `alive_day_8_14`, `alive_day_15_21`) using the built-in `embryo_age` schema (`python scripts/prepare_data.py --schema embryo_age`).
