#!/usr/bin/env python3
"""Train a YOLO11-cls (or YOLOv8-cls) model for Egg Candling classification.

Defaults:
    - Model    : yolo11n-cls.pt
    - Image sz : 224
    - Epochs   : 30
    - Patience : 10
    - Dataset  : dataset_unified/

Usage:
    python scripts/train.py
    python scripts/train.py --model yolo11n-cls.pt --epochs 30 --imgsz 224 --export-tflite
    python scripts/train.py --model yolov8n-cls.pt --batch 64 --export-tflite --int8
"""

from __future__ import annotations

import argparse
import json
import logging
import shutil
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Optional

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)-8s | %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger("train")

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_DATA_DIR = PROJECT_ROOT / "dataset_unified"
DEFAULT_RUNS_DIR = PROJECT_ROOT / "runs" / "classify"
DEFAULT_WEIGHTS_DIR = PROJECT_ROOT / "weights"


def validate_dataset_dir(data_dir: Path) -> list[str]:
    """Ensure YOLO classification dataset directory has valid train/ and val/ splits."""
    if not data_dir.is_dir():
        raise FileNotFoundError(
            f"Dataset directory not found: {data_dir}\n"
            "Run `python scripts/prepare_data.py` first."
        )

    train_dir = data_dir / "train"
    val_dir = data_dir / "val"
    if not train_dir.is_dir() or not val_dir.is_dir():
        raise FileNotFoundError(
            f"Expected 'train/' and 'val/' subdirectories inside {data_dir}."
        )

    train_classes = sorted(d.name for d in train_dir.iterdir() if d.is_dir())
    val_classes = sorted(d.name for d in val_dir.iterdir() if d.is_dir())

    if len(train_classes) < 2:
        raise ValueError(
            f"Classification training requires at least 2 classes in {train_dir}, "
            f"found: {train_classes}"
        )

    empty_train = [c for c in train_classes if not any((train_dir / c).iterdir())]
    empty_val = [c for c in val_classes if not any((val_dir / c).iterdir())]
    if empty_train or empty_val:
        raise ValueError(
            f"Found empty class folders (train={empty_train}, val={empty_val}). "
            "Re-run `python scripts/prepare_data.py` to rebuild a clean split."
        )

    if set(train_classes) != set(val_classes):
        logger.warning(
            "Train classes %s differ from val classes %s. "
            "Some classes may have too few samples.",
            train_classes,
            val_classes,
        )

    return train_classes


def export_to_tflite(
    best_weights: Path,
    weights_dir: Path,
    imgsz: int,
    int8: bool = False,
    half: bool = False,
    data_dir: Optional[Path] = None,
) -> Optional[Path]:
    """Export trained YOLO-cls weights to TFLite for mobile deployment."""
    from ultralytics import YOLO

    logger.info("Exporting %s to TFLite (imgsz=%d, int8=%s, half=%s)...", best_weights, imgsz, int8, half)
    try:
        model = YOLO(str(best_weights))
        export_kwargs = {
            "format": "tflite",
            "imgsz": imgsz,
            "int8": int8,
            "half": half,
        }
        if int8 and data_dir is not None:
            export_kwargs["data"] = str(data_dir.resolve())
        exported = model.export(**export_kwargs)
    except Exception as exc:
        logger.error(
            "TFLite export failed: %s\n"
            "Hint: Ensure TFLite export dependencies are installed, e.g.:\n"
            "  pip install tensorflow onnx onnx2tf sng4onnx onnx_graphsurgeon onnxslim ai-edge-litert",
            exc,
        )
        return None

    try:
        exported_path = Path(str(exported)) if exported else None
        if exported_path and exported_path.is_file():
            target = weights_dir / exported_path.name
            if exported_path.resolve() != target.resolve():
                shutil.copy2(exported_path, target)
            logger.info("Saved TFLite model to: %s", target)
            return target

        # Ultralytics sometimes writes into `<stem>_saved_model/` next to best.pt
        saved_model_dir = best_weights.parent / f"{best_weights.stem}_saved_model"
        if saved_model_dir.is_dir():
            tflite_candidates = sorted(saved_model_dir.glob("*.tflite"))
            if tflite_candidates:
                copied: Optional[Path] = None
                for candidate in tflite_candidates:
                    target = weights_dir / candidate.name
                    if candidate.resolve() != target.resolve():
                        shutil.copy2(candidate, target)
                    logger.info("Saved TFLite model to: %s", target)
                    copied = target
                return copied
    except Exception as exc:
        logger.error("Failed while organizing exported TFLite file(s): %s", exc)
        return None

    logger.warning("TFLite export completed, but no .tflite file was located automatically.")
    return None


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Train a YOLO11-cls / YOLOv8-cls Egg Candling classifier."
    )
    parser.add_argument(
        "--data",
        type=Path,
        default=DEFAULT_DATA_DIR,
        help=f"Path to unified YOLO classification dataset (default: {DEFAULT_DATA_DIR})",
    )
    parser.add_argument(
        "--model",
        type=str,
        default="yolo11n-cls.pt",
        help="Pretrained YOLO classification checkpoint (default: yolo11n-cls.pt; also supports yolov8n-cls.pt).",
    )
    parser.add_argument(
        "--imgsz",
        type=int,
        default=224,
        help="Input image size (default: 224).",
    )
    parser.add_argument(
        "--epochs",
        type=int,
        default=30,
        help="Number of training epochs (default: 30).",
    )
    parser.add_argument(
        "--patience",
        type=int,
        default=10,
        help="Early stopping patience in epochs (default: 10).",
    )
    parser.add_argument(
        "--batch",
        type=int,
        default=32,
        help="Batch size (default: 32; use -1 for AutoBatch).",
    )
    parser.add_argument(
        "--device",
        type=str,
        default=None,
        help="Compute device: None (auto GPU/CPU), '0', 'cpu', or 'mps'.",
    )
    parser.add_argument(
        "--workers",
        type=int,
        default=2,
        help="Dataloader worker count (default: 2, safe for Colab).",
    )
    parser.add_argument(
        "--project",
        type=Path,
        default=DEFAULT_RUNS_DIR,
        help=f"Directory where Ultralytics training runs are saved (default: {DEFAULT_RUNS_DIR}).",
    )
    parser.add_argument(
        "--name",
        type=str,
        default="egg_candling_cls",
        help="Experiment run name (default: egg_candling_cls).",
    )
    parser.add_argument(
        "--weights-dir",
        type=Path,
        default=DEFAULT_WEIGHTS_DIR,
        help=f"Directory where final best.pt and exports are copied (default: {DEFAULT_WEIGHTS_DIR}).",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Random seed for reproducibility (default: 42).",
    )
    parser.add_argument(
        "--export-tflite",
        action="store_true",
        help="Export best.pt to TFLite format for mobile deployment after training.",
    )
    parser.add_argument(
        "--int8",
        action="store_true",
        help="Enable INT8 quantization when exporting to TFLite.",
    )
    parser.add_argument(
        "--half",
        action="store_true",
        help="Enable FP16 quantization when exporting to TFLite.",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()

    try:
        classes = validate_dataset_dir(args.data)
    except Exception as exc:
        logger.error("%s", exc)
        return 1

    try:
        from ultralytics import YOLO
    except ImportError:
        logger.error(
            "`ultralytics` is not installed. Install dependencies with:\n"
            "  pip install -r requirements.txt"
        )
        return 1

    logger.info("Starting YOLO classification training")
    logger.info("  Model    : %s", args.model)
    logger.info("  Dataset  : %s (classes: %s)", args.data, ", ".join(classes))
    logger.info("  Settings : imgsz=%d, epochs=%d, patience=%d, batch=%d", args.imgsz, args.epochs, args.patience, args.batch)

    model = YOLO(args.model)

    train_kwargs = {
        "data": str(args.data.resolve()),
        "imgsz": args.imgsz,
        "epochs": args.epochs,
        "patience": args.patience,
        "batch": args.batch,
        "workers": args.workers,
        "project": str(args.project.resolve()),
        "name": args.name,
        "seed": args.seed,
        "pretrained": True,
        "verbose": True,
    }
    if args.device is not None:
        train_kwargs["device"] = args.device

    try:
        model.train(**train_kwargs)
    except Exception as exc:
        logger.error("Training failed: %s", exc)
        return 1

    save_dir = Path(model.trainer.save_dir)
    run_best_pt = save_dir / "weights" / "best.pt"
    if not run_best_pt.is_file():
        # Fallback to last.pt if best.pt wasn't created (rare edge case)
        run_last_pt = save_dir / "weights" / "last.pt"
        if run_last_pt.is_file():
            logger.warning("best.pt not found; falling back to last.pt.")
            run_best_pt = run_last_pt
        else:
            logger.error("No trained weights found in %s", save_dir / "weights")
            return 1

    args.weights_dir.mkdir(parents=True, exist_ok=True)
    final_best_pt = args.weights_dir / "best.pt"
    if run_best_pt.resolve() != final_best_pt.resolve():
        shutil.copy2(run_best_pt, final_best_pt)
    logger.info("Saved best model weights to: %s", final_best_pt)

    # Evaluate best.pt on validation split for clean summary metrics
    metrics_dict = {}
    try:
        best_model = YOLO(str(final_best_pt))
        val_metrics = best_model.val(data=str(args.data.resolve()), imgsz=args.imgsz)
        if hasattr(val_metrics, "top1"):
            metrics_dict["top1_accuracy"] = round(float(val_metrics.top1), 4)
        if hasattr(val_metrics, "top5"):
            metrics_dict["top5_accuracy"] = round(float(val_metrics.top5), 4)
        logger.info("Validation metrics: %s", metrics_dict)
    except Exception as exc:
        logger.warning("Post-training validation step skipped due to error: %s", exc)

    tflite_path: Optional[Path] = None
    try:
        if args.export_tflite:
            tflite_path = export_to_tflite(
                best_weights=final_best_pt,
                weights_dir=args.weights_dir,
                imgsz=args.imgsz,
                int8=args.int8,
                half=args.half,
                data_dir=args.data,
            )
    except Exception as exc:
        logger.error("Unexpected error during TFLite export (continuing to save metadata): %s", exc)
    finally:
        metadata = {
            "timestamp_utc": datetime.now(timezone.utc).isoformat(),
            "base_model": args.model,
            "dataset_dir": str(args.data.resolve()),
            "classes": classes,
            "imgsz": args.imgsz,
            "epochs": args.epochs,
            "patience": args.patience,
            "batch": args.batch,
            "run_dir": str(save_dir),
            "best_pt": str(final_best_pt),
            "tflite": str(tflite_path) if tflite_path else None,
            "metrics": metrics_dict,
        }
        metadata_path = args.weights_dir / "training_metadata.json"
        metadata_path.write_text(json.dumps(metadata, indent=2, ensure_ascii=False), encoding="utf-8")
        logger.info("Training metadata saved to: %s", metadata_path)

    return 0


if __name__ == "__main__":
    sys.exit(main())
