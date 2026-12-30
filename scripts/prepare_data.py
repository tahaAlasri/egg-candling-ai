#!/usr/bin/env python3
"""Validate, map classes, crop YOLO detection boxes, deduplicate, and split datasets.

Features:
    - Scans raw dataset directories recursively for:
        1. Classification folder datasets (e.g., Kaggle datasets)
        2. YOLO Object Detection datasets (e.g., Roboflow exports containing
           `data.yaml` and `.txt` bounding-box labels) -> automatically crops
           each annotated egg bounding box into the unified classification class.
    - Detects and discards corrupted, truncated, or tiny invalid images/crops.
    - Maps heterogeneous class folder/file/YAML names into unified classes defined in
      `configs/class_mapping.yaml` (default: `infertile`, `alive`, `dead`), with
      built-in extensibility for future embryo-age schemas (`--schema embryo_age`).
    - Removes duplicate images/crops using SHA-256 (exact match) and/or 64-bit
      perceptual dHash (catches re-encoded duplicates across datasets).
    - Performs deterministic stratified train/val splitting (default 80% / 20%)
      into `dataset_unified/` compatible with Ultralytics YOLO Classification.

Usage:
    python scripts/prepare_data.py
    python scripts/prepare_data.py --input-dir data/raw --output-dir dataset_unified
    python scripts/prepare_data.py --schema embryo_age --train-ratio 0.8 --crop-padding 0.05
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import logging
import math
import random
import re
import shutil
import sys
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import yaml
from PIL import Image, ImageOps, UnidentifiedImageError

try:
    from tqdm import tqdm
except ImportError:  # pragma: no cover
    def tqdm(iterable, **_kwargs):
        return iterable

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)-8s | %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger("prepare_data")

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_INPUT_DIR = PROJECT_ROOT / "data" / "raw"
DEFAULT_OUTPUT_DIR = PROJECT_ROOT / "dataset_unified"
DEFAULT_CONFIG_PATH = PROJECT_ROOT / "configs" / "class_mapping.yaml"

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tif", ".tiff"}


@dataclass
class ValidatedSample:
    source_path: Path
    dataset_name: str
    mapped_class: str
    sha256: str
    dhash: str
    crop_box: Optional[Tuple[int, int, int, int]] = None


class ClassMapper:
    """Extensible class mapper backed by `configs/class_mapping.yaml`."""

    def __init__(self, config_path: Path, schema_override: Optional[str] = None) -> None:
        if not config_path.is_file():
            raise FileNotFoundError(f"Class mapping config not found: {config_path}")

        raw_cfg = yaml.safe_load(config_path.read_text(encoding="utf-8")) or {}
        schemas = raw_cfg.get("schemas") or {}
        self.schema_name = schema_override or raw_cfg.get("active_schema", "basic_3class")
        if self.schema_name not in schemas:
            available = ", ".join(sorted(schemas.keys()))
            raise ValueError(
                f"Schema '{self.schema_name}' not found in {config_path}. "
                f"Available schemas: {available}"
            )

        schema = schemas[self.schema_name]
        self.classes: List[str] = list(schema.get("classes", []))
        self.priority_order: List[str] = list(schema.get("priority_order", self.classes))
        self.ignore_folders: set[str] = {
            self.normalize(name) for name in raw_cfg.get("ignore_folders", [])
        }

        raw_aliases = schema.get("aliases", {})
        self.exact_aliases: Dict[str, set[str]] = {}
        self.token_patterns: Dict[str, List[re.Pattern[str]]] = {}

        for cls_name in self.priority_order:
            alias_list = raw_aliases.get(cls_name, [cls_name])
            normalized_aliases = {self.normalize(a) for a in alias_list if a}
            normalized_aliases.add(self.normalize(cls_name))
            self.exact_aliases[cls_name] = normalized_aliases

            # Sort longer aliases first so multi-word phrases match before single tokens
            sorted_aliases = sorted(normalized_aliases, key=len, reverse=True)
            patterns = []
            for alias in sorted_aliases:
                # Word/underscore boundary match so "infertile" never matches "fertile"
                pattern = re.compile(rf"(?:^|_){re.escape(alias)}(?:$|_)")
                patterns.append(pattern)
            self.token_patterns[cls_name] = patterns

    @staticmethod
    def normalize(text: str) -> str:
        """Normalize a folder or filename string to lowercase underscore tokens."""
        cleaned = re.sub(r"[^a-zA-Z0-9]+", "_", text.strip().lower())
        return cleaned.strip("_")

    def match_text(self, text: str) -> Optional[str]:
        """Match a single normalized string against priority-ordered aliases."""
        norm = self.normalize(text)
        if not norm or norm in self.ignore_folders:
            return None

        # Pass 1: exact normalized match (highest precision)
        for cls_name in self.priority_order:
            if norm in self.exact_aliases[cls_name]:
                return cls_name

        # Pass 2: token-boundary match (handles names like "01_infertile_eggs")
        for cls_name in self.priority_order:
            for pattern in self.token_patterns[cls_name]:
                if pattern.search(norm):
                    return cls_name

        return None

    def match_all_classes(self, text: str) -> List[str]:
        """Return all distinct target classes whose aliases appear in `text`."""
        norm = self.normalize(text)
        if not norm or norm in self.ignore_folders:
            return []

        matched_classes: List[str] = []
        for cls_name in self.priority_order:
            if norm in self.exact_aliases[cls_name]:
                matched_classes.append(cls_name)
                continue
            for pattern in self.token_patterns[cls_name]:
                if pattern.search(norm):
                    matched_classes.append(cls_name)
                    break
        return matched_classes

    def infer_class(self, image_path: Path, input_root: Path) -> Tuple[Optional[str], str]:
        """Infer unified class name from parent directories (closest first) or filename.

        Returns `(mapped_class, hint_folder)` where `hint_folder` helps report unmapped folders.
        """
        rel_path = image_path.relative_to(input_root)
        parent_parts = list(rel_path.parent.parts)
        hint_folder = "/".join(parent_parts[-2:]) if parent_parts else "<root>"

        # Skip index 0 when it represents a Kaggle dataset slug directory
        # (either when nested folders exist, or when a flat dataset folder uses
        # the `owner__slug` naming convention from download_datasets.py).
        is_custom_drive = bool(parent_parts) and self.normalize(parent_parts[0]) == "custom_drive"
        if len(parent_parts) > 1:
            candidate_dirs = parent_parts[1:]
        elif len(parent_parts) == 1 and "__" in parent_parts[0]:
            candidate_dirs = []
        else:
            candidate_dirs = parent_parts

        for idx_from_right, folder_name in enumerate(reversed(candidate_dirs)):
            # For `data/raw/custom_drive/<archive_name>/<subfolders>/img.jpg`,
            # avoid mislabeling unknown subfolders using a multi-class archive title
            # (e.g., `fertile_and_dead_eggs`). Single-class archive names (e.g., `dead_eggs`)
            # are still allowed as fallback.
            is_custom_archive_root = (
                is_custom_drive
                and len(candidate_dirs) > 1
                and idx_from_right == len(candidate_dirs) - 1
            )
            if is_custom_archive_root and len(self.match_all_classes(folder_name)) > 1:
                continue

            matched = self.match_text(folder_name)
            if matched is not None:
                return matched, hint_folder

        # Fallback: try matching filename stem (e.g., "infertile_0012.jpg")
        matched_stem = self.match_text(image_path.stem)
        if matched_stem is not None:
            return matched_stem, hint_folder

        return None, hint_folder


def compute_sha256(file_path: Path) -> str:
    """Compute SHA-256 hash of raw file bytes."""
    hasher = hashlib.sha256()
    with file_path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            hasher.update(chunk)
    return hasher.hexdigest()


def compute_image_sha256(img: Image.Image) -> str:
    """Compute deterministic SHA-256 hash from an in-memory RGB PIL image (used for crops)."""
    hasher = hashlib.sha256()
    hasher.update(f"{img.width}x{img.height}:".encode("ascii"))
    hasher.update(img.tobytes())
    return hasher.hexdigest()


def compute_dhash(img: Image.Image, hash_size: int = 8) -> str:
    """Compute a 64-bit difference hash (dHash) for near-duplicate detection."""
    gray = img.convert("L").resize((hash_size + 1, hash_size), Image.Resampling.LANCZOS)
    pixels = gray.tobytes()
    bits = 0
    for row in range(hash_size):
        row_start = row * (hash_size + 1)
        for col in range(hash_size):
            bits = (bits << 1) | int(pixels[row_start + col] > pixels[row_start + col + 1])
    return f"{bits:0{hash_size * hash_size // 4}x}"


def validate_image(
    file_path: Path, min_size: int = 16
) -> Tuple[Optional[Image.Image], Optional[str]]:
    """Verify an image file is readable, non-corrupted, and meets minimum resolution.

    Returns `(rgb_image, None)` on success or `(None, reason)` on failure.
    """
    if file_path.stat().st_size == 0:
        return None, "empty_file"

    try:
        with Image.open(file_path) as img:
            img.verify()
    except (UnidentifiedImageError, OSError, ValueError) as exc:
        return None, f"verify_failed:{type(exc).__name__}"

    try:
        with Image.open(file_path) as img:
            img = ImageOps.exif_transpose(img)
            img.load()
            width, height = img.size
            if width < min_size or height < min_size:
                return None, f"too_small:{width}x{height}"
            rgb = img.convert("RGB")
            return rgb, None
    except (UnidentifiedImageError, OSError, ValueError) as exc:
        return None, f"decode_failed:{type(exc).__name__}"


def _is_relative_to(path: Path, parent: Path) -> bool:
    try:
        path.resolve().relative_to(parent.resolve())
        return True
    except ValueError:
        return False


def _has_yolo_label_files(dataset_root: Path) -> bool:
    """Return True if `dataset_root` contains at least one YOLO `.txt` annotation file."""
    ignored_txt = {"classes.txt", "readme.txt", "readme.dataset.txt", "readme.roboflow.txt"}
    for p in dataset_root.rglob("*.txt"):
        if not p.is_file() or "__MACOSX" in p.parts or p.name.startswith("._"):
            continue
        low_name = p.name.lower()
        if low_name in ignored_txt or low_name.startswith("readme"):
            continue
        return True
    return False


def discover_yolo_detection_datasets(input_dir: Path) -> List[Path]:
    """Find Roboflow / YOLO Object Detection datasets (containing `data.yaml` + `.txt` labels)."""
    yaml_candidates = sorted(
        p
        for p in input_dir.rglob("*")
        if p.is_file()
        and p.name.lower() in {"data.yaml", "dataset.yaml"}
        and "__MACOSX" not in p.parts
    )
    valid_yamls: List[Path] = []
    for yaml_path in yaml_candidates:
        try:
            cfg = yaml.safe_load(yaml_path.read_text(encoding="utf-8"))
        except Exception as exc:
            logger.warning("Skipping unreadable YAML %s: %s", yaml_path, exc)
            continue
        if not (isinstance(cfg, dict) and cfg.get("names")):
            continue
        if not _has_yolo_label_files(yaml_path.parent):
            logger.info(
                "Found %s without YOLO .txt label files; treating folder as classification dataset.",
                yaml_path.relative_to(input_dir),
            )
            continue
        valid_yamls.append(yaml_path)
    return valid_yamls


def load_roboflow_classes_csv(
    folder: Path,
    cache: Dict[Path, Optional[Dict[str, List[str]]]],
) -> Optional[Dict[str, List[str]]]:
    """Load Roboflow `_classes.csv` multi-class/multi-label CSV if present in `folder`."""
    if folder in cache:
        return cache[folder]

    csv_path = folder / "_classes.csv"
    if not csv_path.is_file():
        cache[folder] = None
        return None

    mapping: Dict[str, List[str]] = {}
    try:
        with csv_path.open("r", encoding="utf-8-sig", newline="") as f:
            reader = csv.DictReader(f)
            if not reader.fieldnames or len(reader.fieldnames) < 2:
                cache[folder] = None
                return None
            filename_col = reader.fieldnames[0]
            class_cols = [c for c in reader.fieldnames[1:] if c and c.strip()]
            for row in reader:
                fname = (row.get(filename_col) or "").strip()
                if not fname:
                    continue
                positives: List[str] = []
                for col in class_cols:
                    val = (row.get(col) or "").strip().lower()
                    if val in {"1", "1.0", "true", "yes"}:
                        positives.append(col.strip())
                if positives:
                    mapping[fname] = positives
    except Exception as exc:
        logger.warning("Failed to parse Roboflow CSV %s: %s", csv_path, exc)
        cache[folder] = None
        return None

    cache[folder] = mapping
    return mapping


def _dataset_source_label(rel_parts: Sequence[str], fallback: str = "root") -> str:
    """Build a readable per-dataset source name (distinguishing `custom_drive/<archive>`)."""
    if not rel_parts:
        return fallback
    if rel_parts[0].lower() == "custom_drive" and len(rel_parts) >= 2:
        return f"custom_drive/{rel_parts[1]}"
    return rel_parts[0]


def parse_yolo_class_names(yaml_path: Path) -> Dict[int, str]:
    """Extract `{class_id: class_name}` from a YOLO `data.yaml` file."""
    cfg = yaml.safe_load(yaml_path.read_text(encoding="utf-8")) or {}
    names = cfg.get("names")
    if isinstance(names, list):
        return {idx: str(name) for idx, name in enumerate(names)}
    if isinstance(names, dict):
        parsed: Dict[int, str] = {}
        for key, value in names.items():
            try:
                parsed[int(key)] = str(value)
            except (TypeError, ValueError):
                continue
        return parsed
    return {}


def resolve_yolo_label_path(image_path: Path, dataset_root: Path) -> Optional[Path]:
    """Locate the YOLO `.txt` label file corresponding to `image_path`."""
    try:
        rel_parts = list(image_path.relative_to(dataset_root).parts)
    except ValueError:
        rel_parts = []

    # Replace the nearest `images` directory component with `labels` (case-tolerant)
    for idx in range(len(rel_parts) - 2, -1, -1):
        if rel_parts[idx].lower() == "images":
            for label_dir_name in ("labels", "Labels", "LABELS"):
                label_parts = list(rel_parts)
                label_parts[idx] = label_dir_name
                candidate = dataset_root.joinpath(*label_parts).with_suffix(".txt")
                if candidate.is_file():
                    return candidate
            break

    # Fallback: sibling `.txt` next to image
    sibling = image_path.with_suffix(".txt")
    if sibling.is_file():
        return sibling
    return None


def parse_yolo_label_line(
    line: str,
    img_w: int,
    img_h: int,
    padding_ratio: float = 0.05,
) -> Optional[Tuple[int, Tuple[int, int, int, int]]]:
    """Parse one YOLO detection (or polygon) label line into `(class_id, (x1, y1, x2, y2))`."""
    parts = line.strip().split()
    if len(parts) < 5:
        return None
    try:
        class_id = int(float(parts[0]))
        coords = [float(v) for v in parts[1:]]
    except ValueError:
        return None

    if len(coords) == 4:
        # Standard YOLO detection bbox: x_center y_center width height (normalized)
        xc, yc, bw, bh = coords
        if bw <= 0 or bh <= 0:
            return None
        x1 = (xc - bw / 2.0) * img_w
        y1 = (yc - bh / 2.0) * img_h
        x2 = (xc + bw / 2.0) * img_w
        y2 = (yc + bh / 2.0) * img_h
    elif len(coords) >= 6 and len(coords) % 2 == 0:
        # YOLO segmentation polygon: x1 y1 x2 y2 ... -> enclosing bounding box
        xs = coords[0::2]
        ys = coords[1::2]
        x1 = min(xs) * img_w
        y1 = min(ys) * img_h
        x2 = max(xs) * img_w
        y2 = max(ys) * img_h
    else:
        return None

    if padding_ratio > 0:
        pad_x = (x2 - x1) * padding_ratio
        pad_y = (y2 - y1) * padding_ratio
        x1 -= pad_x
        y1 -= pad_y
        x2 += pad_x
        y2 += pad_y

    ix1 = max(0, min(img_w, int(math.floor(x1))))
    iy1 = max(0, min(img_h, int(math.floor(y1))))
    ix2 = max(0, min(img_w, int(math.ceil(x2))))
    iy2 = max(0, min(img_h, int(math.ceil(y2))))

    if ix2 <= ix1 or iy2 <= iy1:
        return None
    return class_id, (ix1, iy1, ix2, iy2)


def discover_image_files(
    input_dir: Path,
    exclude_dirs: Sequence[Path] = (),
) -> List[Path]:
    """Recursively collect candidate image files under `input_dir`, skipping `exclude_dirs`."""
    resolved_excludes = [d.resolve() for d in exclude_dirs]
    files = []
    for p in input_dir.rglob("*"):
        if (
            not p.is_file()
            or p.suffix.lower() not in IMAGE_EXTENSIONS
            or "__MACOSX" in p.parts
            or p.name.startswith("._")
        ):
            continue
        if any(_is_relative_to(p, ex) for ex in resolved_excludes):
            continue
        files.append(p)
    return sorted(files)


def stratified_split(
    samples_by_class: Dict[str, List[ValidatedSample]],
    train_ratio: float,
    seed: int,
) -> Tuple[Dict[str, List[ValidatedSample]], Dict[str, List[ValidatedSample]]]:
    """Split each class deterministically into train and validation partitions."""
    rng = random.Random(seed)
    train_split: Dict[str, List[ValidatedSample]] = {}
    val_split: Dict[str, List[ValidatedSample]] = {}

    for cls_name, items in sorted(samples_by_class.items()):
        shuffled = list(items)
        rng.shuffle(shuffled)
        total = len(shuffled)
        if total == 0:
            continue
        if total == 1:
            train_split[cls_name] = shuffled
            val_split[cls_name] = []
            continue

        n_train = int(round(total * train_ratio))
        n_train = max(1, min(total - 1, n_train))
        train_split[cls_name] = shuffled[:n_train]
        val_split[cls_name] = shuffled[n_train:]

    return train_split, val_split


def save_split_images(
    split_name: str,
    split_data: Dict[str, List[ValidatedSample]],
    output_dir: Path,
    keep_original_format: bool,
    jpeg_quality: int,
) -> Dict[str, int]:
    """Write split images to `output_dir/<split_name>/<class_name>/`."""
    counts: Dict[str, int] = {}
    for cls_name, samples in sorted(split_data.items()):
        if not samples:
            continue
        cls_dir = output_dir / split_name / cls_name
        cls_dir.mkdir(parents=True, exist_ok=True)

        for idx, sample in enumerate(samples, start=1):
            short_hash = sample.sha256[:10]
            if sample.crop_box is not None:
                dst = cls_dir / f"{cls_name}_{idx:05d}_{short_hash}.jpg"
                with Image.open(sample.source_path) as img:
                    img = ImageOps.exif_transpose(img).convert("RGB")
                    crop = img.crop(sample.crop_box)
                    crop.save(dst, format="JPEG", quality=jpeg_quality, optimize=True)
            elif keep_original_format:
                ext = sample.source_path.suffix.lower()
                dst = cls_dir / f"{cls_name}_{idx:05d}_{short_hash}{ext}"
                shutil.copy2(sample.source_path, dst)
            else:
                dst = cls_dir / f"{cls_name}_{idx:05d}_{short_hash}.jpg"
                with Image.open(sample.source_path) as img:
                    img = ImageOps.exif_transpose(img).convert("RGB")
                    img.save(dst, format="JPEG", quality=jpeg_quality, optimize=True)

        counts[cls_name] = len(samples)
    return counts


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Clean, unify classes, deduplicate, and split Egg Candling datasets for YOLO-cls."
    )
    parser.add_argument(
        "--input-dir",
        type=Path,
        default=DEFAULT_INPUT_DIR,
        help=f"Directory containing raw downloaded datasets (default: {DEFAULT_INPUT_DIR})",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=DEFAULT_OUTPUT_DIR,
        help=f"Output YOLO classification dataset directory (default: {DEFAULT_OUTPUT_DIR})",
    )
    parser.add_argument(
        "--config",
        type=Path,
        default=DEFAULT_CONFIG_PATH,
        help=f"Path to class mapping YAML config (default: {DEFAULT_CONFIG_PATH})",
    )
    parser.add_argument(
        "--schema",
        type=str,
        default=None,
        help="Override active_schema in class_mapping.yaml (e.g., basic_3class, full_4class, embryo_age).",
    )
    parser.add_argument(
        "--train-ratio",
        type=float,
        default=0.8,
        help="Fraction of images allocated to train split (default: 0.8 -> 80%% train / 20%% val).",
    )
    parser.add_argument(
        "--dedup-mode",
        choices=["both", "sha256", "dhash", "none"],
        default="both",
        help="Deduplication strategy (default: both -> exact SHA-256 + perceptual dHash).",
    )
    parser.add_argument(
        "--min-size",
        type=int,
        default=16,
        help="Minimum width/height in pixels for valid images and crops (default: 16).",
    )
    parser.add_argument(
        "--crop-padding",
        type=float,
        default=0.05,
        help="Relative margin added around YOLO detection bounding boxes when cropping (default: 0.05 = 5%%).",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Random seed for reproducible train/val splitting (default: 42).",
    )
    parser.add_argument(
        "--keep-original-format",
        action="store_true",
        help="Copy original files instead of normalizing to clean RGB .jpg images.",
    )
    parser.add_argument(
        "--jpeg-quality",
        type=int,
        default=95,
        help="JPEG quality when saving normalized RGB images (default: 95).",
    )
    parser.add_argument(
        "--no-clean",
        action="store_true",
        help="Do not delete existing output-dir before writing the new split.",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()

    if not 0.1 <= args.train_ratio <= 0.95:
        logger.error("--train-ratio must be between 0.1 and 0.95 (got %s).", args.train_ratio)
        return 1

    if not 0.0 <= args.crop_padding <= 0.5:
        logger.error("--crop-padding must be between 0.0 and 0.5 (got %s).", args.crop_padding)
        return 1

    if not args.input_dir.is_dir():
        logger.error(
            "Input directory not found: %s\n"
            "Run `python scripts/download_datasets.py` first to download raw datasets.",
            args.input_dir,
        )
        return 1

    try:
        mapper = ClassMapper(args.config, schema_override=args.schema)
    except Exception as exc:
        logger.error("Failed to load class mapping config: %s", exc)
        return 1

    logger.info(
        "Loaded schema '%s' with target classes: %s",
        mapper.schema_name,
        ", ".join(mapper.classes),
    )

    detection_yamls = discover_yolo_detection_datasets(args.input_dir)
    detection_roots = [yaml_path.parent for yaml_path in detection_yamls]
    if detection_yamls:
        logger.info(
            "Detected %d YOLO Detection dataset(s) (will crop egg bounding boxes):",
            len(detection_yamls),
        )
        for yaml_path in detection_yamls:
            logger.info("  - %s", yaml_path.relative_to(args.input_dir))

    image_files = discover_image_files(args.input_dir, exclude_dirs=detection_roots)
    if not image_files and not detection_yamls:
        logger.error("No image files or YOLO detection datasets found under %s.", args.input_dir)
        return 1

    seen_sha256: set[str] = set()
    seen_dhash: set[str] = set()
    samples_by_class: Dict[str, List[ValidatedSample]] = defaultdict(list)

    corrupted_reasons: Counter[str] = Counter()
    unmapped_folders: Counter[str] = Counter()
    unmapped_detection_classes: Counter[str] = Counter()
    exact_dups = 0
    perceptual_dups = 0

    detection_images_scanned = 0
    detection_crops_extracted = 0
    detection_missing_labels = 0
    detection_invalid_boxes = 0

    # -------------------------------------------------------------------------
    # 1. Process classification folder & Roboflow CSV datasets
    # -------------------------------------------------------------------------
    if image_files:
        logger.info(
            "Found %d candidate classification image files under %s. Scanning...",
            len(image_files),
            args.input_dir,
        )

    csv_cache: Dict[Path, Optional[Dict[str, List[str]]]] = {}
    for img_path in tqdm(image_files, desc="Validating classification", unit="img"):
        mapped_cls: Optional[str] = None
        hint_folder = ""

        # Support Roboflow Classification `_classes.csv` when present in the image's folder
        csv_labels = load_roboflow_classes_csv(img_path.parent, csv_cache)
        if csv_labels is not None and img_path.name in csv_labels:
            raw_csv_classes = csv_labels[img_path.name]
            matched_csv = [
                m for raw_name in raw_csv_classes
                if (m := mapper.match_text(raw_name)) is not None
            ]
            if matched_csv:
                # Follow schema priority_order if multiple CSV columns are positive
                priority_index = {c: i for i, c in enumerate(mapper.priority_order)}
                matched_csv.sort(key=lambda c: priority_index.get(c, len(priority_index)))
                mapped_cls = matched_csv[0]
            else:
                hint_folder = "csv:" + ",".join(raw_csv_classes)
        else:
            mapped_cls, hint_folder = mapper.infer_class(img_path, args.input_dir)

        if mapped_cls is None:
            unmapped_folders[hint_folder] += 1
            continue

        rgb_img, error_reason = validate_image(img_path, min_size=args.min_size)
        if rgb_img is None:
            corrupted_reasons[error_reason or "unknown"] += 1
            continue

        file_sha = compute_sha256(img_path)
        file_dhash = compute_dhash(rgb_img)
        rgb_img.close()

        if args.dedup_mode in ("both", "sha256") and file_sha in seen_sha256:
            exact_dups += 1
            continue
        if args.dedup_mode in ("both", "dhash") and file_dhash in seen_dhash:
            perceptual_dups += 1
            continue

        seen_sha256.add(file_sha)
        seen_dhash.add(file_dhash)

        rel_parts = img_path.relative_to(args.input_dir).parts
        dataset_name = _dataset_source_label(rel_parts[:-1], fallback="root")

        samples_by_class[mapped_cls].append(
            ValidatedSample(
                source_path=img_path,
                dataset_name=dataset_name,
                mapped_class=mapped_cls,
                sha256=file_sha,
                dhash=file_dhash,
            )
        )

    # -------------------------------------------------------------------------
    # 2. Process YOLO Object Detection datasets (e.g., Roboflow) by cropping boxes
    # -------------------------------------------------------------------------
    for yaml_path in detection_yamls:
        dataset_root = yaml_path.parent
        rel_root = dataset_root.relative_to(args.input_dir)
        dataset_name = _dataset_source_label(rel_root.parts, fallback=dataset_root.name)

        raw_class_names = parse_yolo_class_names(yaml_path)
        id_to_mapped: Dict[int, Optional[str]] = {}
        logger.info("YOLO Detection class mapping for '%s':", rel_root)
        for cls_id, raw_name in sorted(raw_class_names.items()):
            mapped = mapper.match_text(raw_name)
            id_to_mapped[cls_id] = mapped
            logger.info("  [%d] %-24s -> %s", cls_id, raw_name, mapped or "<UNMAPPED>")

        det_images = discover_image_files(dataset_root)
        detection_images_scanned += len(det_images)
        logger.info("Found %d images in YOLO detection dataset '%s'. Cropping...", len(det_images), rel_root)

        for img_path in tqdm(det_images, desc=f"Cropping {dataset_name}", unit="img"):
            label_path = resolve_yolo_label_path(img_path, dataset_root)
            if label_path is None:
                detection_missing_labels += 1
                continue

            try:
                label_lines = [
                    ln.strip()
                    for ln in label_path.read_text(encoding="utf-8", errors="replace").splitlines()
                    if ln.strip()
                ]
            except OSError:
                detection_missing_labels += 1
                continue

            if not label_lines:
                continue

            rgb_img, error_reason = validate_image(img_path, min_size=args.min_size)
            if rgb_img is None:
                corrupted_reasons[error_reason or "unknown"] += 1
                continue

            img_w, img_h = rgb_img.size
            try:
                for line in label_lines:
                    parsed = parse_yolo_label_line(
                        line=line,
                        img_w=img_w,
                        img_h=img_h,
                        padding_ratio=args.crop_padding,
                    )
                    if parsed is None:
                        detection_invalid_boxes += 1
                        continue

                    cls_id, crop_box = parsed
                    if cls_id not in id_to_mapped:
                        unmapped_detection_classes[f"class_id:{cls_id}"] += 1
                        continue

                    mapped_cls = id_to_mapped[cls_id]
                    if mapped_cls is None:
                        unmapped_detection_classes[raw_class_names.get(cls_id, str(cls_id))] += 1
                        continue

                    crop_w = crop_box[2] - crop_box[0]
                    crop_h = crop_box[3] - crop_box[1]
                    if crop_w < args.min_size or crop_h < args.min_size:
                        detection_invalid_boxes += 1
                        continue

                    crop_img = rgb_img.crop(crop_box)
                    crop_sha = compute_image_sha256(crop_img)
                    crop_dhash = compute_dhash(crop_img)
                    crop_img.close()

                    if args.dedup_mode in ("both", "sha256") and crop_sha in seen_sha256:
                        exact_dups += 1
                        continue
                    if args.dedup_mode in ("both", "dhash") and crop_dhash in seen_dhash:
                        perceptual_dups += 1
                        continue

                    seen_sha256.add(crop_sha)
                    seen_dhash.add(crop_dhash)
                    detection_crops_extracted += 1

                    samples_by_class[mapped_cls].append(
                        ValidatedSample(
                            source_path=img_path,
                            dataset_name=dataset_name,
                            mapped_class=mapped_cls,
                            sha256=crop_sha,
                            dhash=crop_dhash,
                            crop_box=crop_box,
                        )
                    )
            finally:
                rgb_img.close()

    total_valid = sum(len(v) for v in samples_by_class.values())
    if total_valid == 0:
        logger.error(
            "0 valid mapped images or crops were found! Check the unmapped folders/classes "
            "below and add aliases to %s.",
            args.config,
        )
        for folder, count in unmapped_folders.most_common(20):
            logger.error("  Unmapped folder: %-40s (%d images)", folder, count)
        for cls_label, count in unmapped_detection_classes.most_common(20):
            logger.error("  Unmapped YOLO detection class: %-28s (%d boxes)", cls_label, count)
        return 1

    # Warn if any schema class has 0 samples (avoid empty folders which break YOLO ImageFolder)
    missing_classes = [c for c in mapper.classes if len(samples_by_class.get(c, [])) == 0]
    if missing_classes:
        logger.warning(
            "Target classes with 0 samples (omitted from output to keep YOLO compatible): %s",
            ", ".join(missing_classes),
        )

    populated_classes = [c for c in mapper.classes if len(samples_by_class.get(c, [])) > 0]
    if len(populated_classes) < 2:
        logger.warning(
            "Only %d populated class(es) found (%s). Classification training requires >= 2 classes.",
            len(populated_classes),
            ", ".join(populated_classes),
        )

    if args.output_dir.exists() and not args.no_clean:
        logger.info("Cleaning previous output directory: %s", args.output_dir)
        shutil.rmtree(args.output_dir)
    args.output_dir.mkdir(parents=True, exist_ok=True)

    train_split, val_split = stratified_split(
        samples_by_class=samples_by_class,
        train_ratio=args.train_ratio,
        seed=args.seed,
    )

    logger.info("Writing unified dataset to %s...", args.output_dir)
    train_counts = save_split_images(
        split_name="train",
        split_data=train_split,
        output_dir=args.output_dir,
        keep_original_format=args.keep_original_format,
        jpeg_quality=args.jpeg_quality,
    )
    val_counts = save_split_images(
        split_name="val",
        split_data=val_split,
        output_dir=args.output_dir,
        keep_original_format=args.keep_original_format,
        jpeg_quality=args.jpeg_quality,
    )

    source_class_counts: Dict[str, Dict[str, int]] = defaultdict(lambda: defaultdict(int))
    for cls_name, sample_list in samples_by_class.items():
        for sample in sample_list:
            source_class_counts[sample.dataset_name][cls_name] += 1
    source_breakdown = {
        src: {
            "total": sum(cls_map.values()),
            "classes": dict(sorted(cls_map.items())),
        }
        for src, cls_map in sorted(source_class_counts.items())
    }

    summary = {
        "schema": mapper.schema_name,
        "input_dir": str(args.input_dir),
        "output_dir": str(args.output_dir),
        "train_ratio": args.train_ratio,
        "dedup_mode": args.dedup_mode,
        "crop_padding": args.crop_padding,
        "seed": args.seed,
        "total_scanned_classification": len(image_files),
        "yolo_detection_datasets_found": len(detection_yamls),
        "yolo_detection_images_scanned": detection_images_scanned,
        "yolo_detection_crops_extracted": detection_crops_extracted,
        "yolo_detection_missing_labels": detection_missing_labels,
        "yolo_detection_invalid_boxes": detection_invalid_boxes,
        "total_valid_unique": total_valid,
        "removed_corrupted": sum(corrupted_reasons.values()),
        "corrupted_breakdown": dict(corrupted_reasons),
        "removed_exact_duplicates": exact_dups,
        "removed_perceptual_duplicates": perceptual_dups,
        "skipped_unmapped_classification": sum(unmapped_folders.values()),
        "unmapped_folders_top20": dict(unmapped_folders.most_common(20)),
        "skipped_unmapped_detection_boxes": sum(unmapped_detection_classes.values()),
        "unmapped_detection_classes": dict(unmapped_detection_classes),
        "populated_classes": populated_classes,
        "missing_classes": missing_classes,
        "train_counts": train_counts,
        "val_counts": val_counts,
        "source_breakdown": source_breakdown,
    }
    summary_path = args.output_dir / "dataset_summary.json"
    summary_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")

    logger.info("=" * 60)
    logger.info("Dataset Preparation Summary (%s)", mapper.schema_name)
    logger.info("=" * 60)
    logger.info("  Classification images    : %d", len(image_files))
    logger.info("  YOLO detection datasets  : %d (%d images -> %d unique crops)", len(detection_yamls), detection_images_scanned, detection_crops_extracted)
    logger.info("  Removed corrupted/invalid: %d", sum(corrupted_reasons.values()))
    logger.info("  Removed exact duplicates : %d", exact_dups)
    logger.info("  Removed dHash duplicates : %d", perceptual_dups)
    logger.info("  Skipped unmapped folders : %d", sum(unmapped_folders.values()))
    logger.info("  Skipped unmapped det box : %d", sum(unmapped_detection_classes.values()))
    logger.info("  Final unique images/crops: %d", total_valid)
    logger.info("  Accepted counts per class (train_counts / val_counts):")
    for cls_name in populated_classes:
        logger.info(
            "    - %-16s train=%-5d val=%-5d total=%d",
            cls_name,
            train_counts.get(cls_name, 0),
            val_counts.get(cls_name, 0),
            train_counts.get(cls_name, 0) + val_counts.get(cls_name, 0),
        )
    logger.info("  Accepted counts by source dataset:")
    for src_name, src_info in source_breakdown.items():
        cls_str = ", ".join(f"{k}={v}" for k, v in src_info["classes"].items())
        logger.info("    - %-36s total=%-5d (%s)", src_name, src_info["total"], cls_str)
    if unmapped_folders:
        logger.warning(
            "  ⚠️ IGNORED unmapped classification folders/labels (top 20 — add aliases to %s):",
            args.config,
        )
        for folder, count in unmapped_folders.most_common(20):
            logger.warning("    * %-40s (%d images)", folder, count)
    if unmapped_detection_classes:
        logger.warning(
            "  ⚠️ IGNORED unmapped YOLO detection classes (add aliases to %s):",
            args.config,
        )
        for cls_label, count in unmapped_detection_classes.most_common(20):
            logger.warning("    * %-40s (%d boxes)", cls_label, count)
    if not unmapped_folders and not unmapped_detection_classes:
        logger.info("  ✅ All scanned folders and detection classes mapped cleanly (0 unmapped).")
    logger.info("Summary written to: %s", summary_path)
    return 0


if __name__ == "__main__":
    sys.exit(main())
