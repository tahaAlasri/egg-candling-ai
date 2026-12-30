#!/usr/bin/env python3
"""Train a YOLO11m-cls (or compatible YOLO-cls) model for Egg Candling classification.

Defaults:
    - Model           : yolo11m-cls.pt
    - Image size      : 320
    - Epochs          : 60 (patience=15)
    - Batch size      : 32
    - Optimizer       : AdamW (lr0=0.001, cos_lr=True, weight_decay=0.0005)
    - Regularization  : dropout=0.2, label_smoothing=0.05
    - Augmentations   : degrees=25.0, fliplr=0.5, flipud=0.5,
                        hsv_h=0.015, hsv_s=0.4, hsv_v=0.4, erasing=0.2
    - Dataset         : dataset_unified/ (3 active classes: alive, infertile, not_egg)
    - TFLite Export   : Float32 (`best.tflite`, half=False) with automatic shape
                        verification ([1, 3, imgsz, imgsz] -> [1, num_classes])
    - Checkpointing   : Optional Google Drive backup (`last.pt`, `best.pt`, `results.csv`)
                        with automatic resume on Colab disconnects

Usage:
    python scripts/train.py --export-tflite
    python scripts/train.py --model yolo11m-cls.pt --imgsz 320 --epochs 60 --export-tflite
    python scripts/train.py --drive-backup-dir /content/drive/MyDrive/egg-candling-ai-checkpoints/yolo11m_cls_320 \\
                            --drive-export-dir /content/drive/MyDrive/egg-candling-ai-exports/run_latest \\
                            --export-tflite
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import shutil
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Optional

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

REQUIRED_EXPORT_FILES: tuple[str, ...] = (
    "best.pt",
    "best.tflite",
    "training_metadata.json",
    "results.csv",
    "confusion_matrix_normalized.png",
)


class LabelSmoothingClassificationLoss:
    """Wrap Ultralytics classification loss to apply PyTorch CrossEntropy label smoothing.

    Ultralytics >=8.3 deprecated/removed the `label_smoothing` CLI/config key and
    computes plain `F.cross_entropy` inside `v8ClassificationLoss`. Attaching this
    wrapper only during training epochs (`on_train_epoch_start` -> `on_train_epoch_end`)
    enables genuine label smoothing across all Ultralytics 8.x versions while keeping
    saved checkpoints (`best.pt`, `last.pt`) 100% pure and pickle-safe.
    """

    def __init__(self, base_criterion: Any, smoothing: float) -> None:
        self.base_criterion = base_criterion
        self.smoothing = float(smoothing)
        self._returns_dict: Optional[bool] = None
        self._dict_key: str = "loss"

    def __call__(self, preds: Any, batch: dict[str, Any]):
        import torch
        import torch.nn.functional as F

        logits = preds[1] if isinstance(preds, (list, tuple)) else preds
        weight = getattr(self.base_criterion, "class_weights", None)
        loss = F.cross_entropy(
            logits,
            batch["cls"],
            weight=weight,
            label_smoothing=self.smoothing,
            reduction="mean",
        )

        if self._returns_dict is None:
            with torch.no_grad():
                _, probe_items = self.base_criterion(preds, batch)
            if isinstance(probe_items, dict):
                self._returns_dict = True
                self._dict_key = next(iter(probe_items.keys()), "loss")
            else:
                self._returns_dict = False

        if self._returns_dict:
            return loss, {self._dict_key: loss.detach()}
        return loss, loss.detach()


def safe_copy_file(src: Path, dst: Path) -> bool:
    """Copy a file atomically when possible to prevent half-written Drive backups."""
    if not src.is_file():
        return False
    dst.parent.mkdir(parents=True, exist_ok=True)
    if src.resolve() == dst.resolve():
        return True

    tmp_dst = dst.with_name(f".{dst.name}.tmp")
    try:
        shutil.copy2(src, tmp_dst)
        os.replace(tmp_dst, dst)
        return True
    except OSError:
        # Fallback for virtual filesystems (e.g., Google Drive FUSE edge cases)
        try:
            if tmp_dst.exists():
                tmp_dst.unlink(missing_ok=True)
        except OSError:
            pass
        shutil.copy2(src, dst)
        return True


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


def inspect_checkpoint(ckpt_path: Path) -> Optional[dict[str, Any]]:
    """Inspect a Ultralytics `.pt` checkpoint to check if it is valid and resumable."""
    if not ckpt_path.is_file() or ckpt_path.stat().st_size == 0:
        return None
    try:
        import torch

        ckpt = torch.load(str(ckpt_path), map_location="cpu", weights_only=False)
    except Exception as exc:
        logger.warning("Skipping unreadable checkpoint %s: %s", ckpt_path, exc)
        return None

    if not isinstance(ckpt, dict):
        return None

    raw_epoch = ckpt.get("epoch", -1)
    epoch = int(raw_epoch) if isinstance(raw_epoch, int) else -1
    has_optimizer = ckpt.get("optimizer") is not None
    train_args = ckpt.get("train_args") or {}
    if not isinstance(train_args, dict):
        train_args = {}

    return {
        "path": ckpt_path,
        "epoch": epoch,
        "has_optimizer": has_optimizer,
        "resumable": epoch >= 0 and has_optimizer,
        "train_args": train_args,
    }


def _is_checkpoint_compatible(
    info: dict[str, Any],
    expected_model: str,
    expected_imgsz: int,
) -> tuple[bool, str]:
    """Verify an auto-discovered checkpoint matches the target model and resolution."""
    if not info["resumable"]:
        return False, "training already finished (or optimizer stripped)"

    train_args = info["train_args"]
    ckpt_epochs = train_args.get("epochs")
    if isinstance(ckpt_epochs, int) and info["epoch"] + 1 >= ckpt_epochs:
        return False, f"already reached target epochs ({info['epoch'] + 1}/{ckpt_epochs})"

    ckpt_imgsz = train_args.get("imgsz")
    if ckpt_imgsz is not None:
        try:
            if int(ckpt_imgsz) != int(expected_imgsz):
                return False, f"imgsz mismatch (ckpt={ckpt_imgsz}, requested={expected_imgsz})"
        except (TypeError, ValueError):
            pass

    ckpt_model = train_args.get("model")
    if ckpt_model:
        ckpt_model_name = Path(str(ckpt_model)).name
        expected_model_name = Path(expected_model).name
        # Allow resuming when ckpt_model was itself `last.pt` from a previous resume
        if ckpt_model_name not in {expected_model_name, "last.pt"}:
            return False, f"model mismatch (ckpt={ckpt_model_name}, requested={expected_model_name})"

    return True, "ok"


def resolve_resume_checkpoint(
    explicit_resume: Optional[Path],
    auto_resume: bool,
    target_run_dir: Path,
    drive_backup_dir: Optional[Path],
    expected_model: str,
    expected_imgsz: int,
) -> Optional[Path]:
    """Locate and restore an interrupted checkpoint (`last.pt`) if available."""
    if explicit_resume is not None:
        info = inspect_checkpoint(explicit_resume)
        if info is None or not info["resumable"]:
            raise ValueError(
                f"Explicit --resume checkpoint is missing or not resumable: {explicit_resume}"
            )
        logger.info(
            "Resuming from explicit checkpoint: %s (completed epoch %d)",
            explicit_resume,
            info["epoch"] + 1,
        )
        return explicit_resume.resolve()

    if not auto_resume:
        return None

    local_weights_dir = target_run_dir / "weights"
    local_last = local_weights_dir / "last.pt"
    drive_last = (drive_backup_dir / "last.pt") if drive_backup_dir is not None else None

    candidates: list[tuple[str, dict[str, Any]]] = []
    for source_label, candidate_path in (("local", local_last), ("drive", drive_last)):
        if candidate_path is None or not candidate_path.is_file():
            continue
        info = inspect_checkpoint(candidate_path)
        if info is None:
            continue
        compatible, reason = _is_checkpoint_compatible(
            info=info,
            expected_model=expected_model,
            expected_imgsz=expected_imgsz,
        )
        if compatible:
            candidates.append((source_label, info))
        else:
            logger.info("Ignoring %s checkpoint %s: %s", source_label, candidate_path, reason)

    if not candidates:
        return None

    # Prefer the checkpoint with the highest completed epoch (tie-break: local first)
    candidates.sort(key=lambda item: (item[1]["epoch"], 1 if item[0] == "local" else 0), reverse=True)
    source_label, best_info = candidates[0]
    chosen_path: Path = best_info["path"]

    if source_label == "drive" and drive_backup_dir is not None:
        local_weights_dir.mkdir(parents=True, exist_ok=True)
        safe_copy_file(chosen_path, local_last)
        drive_best = drive_backup_dir / "best.pt"
        if drive_best.is_file():
            safe_copy_file(drive_best, local_weights_dir / "best.pt")
        drive_csv = drive_backup_dir / "results.csv"
        if drive_csv.is_file():
            safe_copy_file(drive_csv, target_run_dir / "results.csv")
        logger.info(
            "Restored interrupted checkpoint from Google Drive (%s) at epoch %d -> %s",
            drive_backup_dir,
            best_info["epoch"] + 1,
            local_last,
        )
        return local_last.resolve()

    logger.info(
        "Auto-resuming from local checkpoint %s (completed epoch %d)",
        chosen_path,
        best_info["epoch"] + 1,
    )
    return chosen_path.resolve()


def register_training_callbacks(
    model: Any,
    label_smoothing: float,
    degrees: float,
    drive_backup_dir: Optional[Path],
) -> None:
    """Attach callbacks for label smoothing, rotation augmentation, and Drive backups."""
    # 1) Apply RandomRotation for classification when degrees > 0
    if degrees > 0.0:
        def _inject_rotation_augmentation(trainer: Any) -> None:
            try:
                import torchvision.transforms as T

                dataset = getattr(getattr(trainer, "train_loader", None), "dataset", None)
                torch_transforms = getattr(dataset, "torch_transforms", None)
                transforms_list = getattr(torch_transforms, "transforms", None)
                if isinstance(transforms_list, list) and not any(
                    isinstance(t, T.RandomRotation) for t in transforms_list
                ):
                    transforms_list.insert(0, T.RandomRotation(degrees=float(degrees)))
                    logger.info(
                        "Enabled classification RandomRotation(degrees=%.1f) in training pipeline.",
                        degrees,
                    )
            except Exception as exc:
                logger.warning("Could not attach RandomRotation transform: %s", exc)

        model.add_callback("on_train_start", _inject_rotation_augmentation)

    # 2) Apply CrossEntropy label smoothing during training epochs only (pickle-safe)
    if label_smoothing > 0.0:
        ls_state: dict[str, Any] = {
            "base_criterion": None,
            "wrapper": None,
            "logged": False,
        }

        def _enable_label_smoothing(trainer: Any) -> None:
            raw_model = trainer.model.module if hasattr(trainer.model, "module") else trainer.model
            if getattr(raw_model, "criterion", None) is None:
                raw_model.criterion = raw_model.init_criterion()
            if not isinstance(raw_model.criterion, LabelSmoothingClassificationLoss):
                ls_state["base_criterion"] = raw_model.criterion
                if ls_state["wrapper"] is None:
                    ls_state["wrapper"] = LabelSmoothingClassificationLoss(
                        base_criterion=raw_model.criterion,
                        smoothing=label_smoothing,
                    )
                else:
                    ls_state["wrapper"].base_criterion = raw_model.criterion
                raw_model.criterion = ls_state["wrapper"]
                if not ls_state["logged"]:
                    logger.info(
                        "Enabled CrossEntropy label_smoothing=%.4f for classification training.",
                        label_smoothing,
                    )
                    ls_state["logged"] = True

        def _restore_base_criterion(trainer: Any) -> None:
            raw_model = trainer.model.module if hasattr(trainer.model, "module") else trainer.model
            if isinstance(getattr(raw_model, "criterion", None), LabelSmoothingClassificationLoss):
                raw_model.criterion = ls_state.get("base_criterion")

        model.add_callback("on_train_epoch_start", _enable_label_smoothing)
        model.add_callback("on_train_epoch_end", _restore_base_criterion)
        model.add_callback("on_train_end", _restore_base_criterion)

    # 3) Back up last.pt, best.pt, and results.csv to Google Drive after every saved epoch
    if drive_backup_dir is not None:
        backup_root = drive_backup_dir

        def _sync_checkpoints_to_drive(trainer: Any) -> None:
            try:
                save_dir = Path(trainer.save_dir)
                weights_sub = save_dir / "weights"
                backup_root.mkdir(parents=True, exist_ok=True)
                copied: list[str] = []
                for src, name in (
                    (weights_sub / "last.pt", "last.pt"),
                    (weights_sub / "best.pt", "best.pt"),
                    (save_dir / "results.csv", "results.csv"),
                ):
                    if safe_copy_file(src, backup_root / name):
                        copied.append(name)
                if copied:
                    epoch_num = getattr(trainer, "epoch", -1) + 1
                    logger.info(
                        "Synced checkpoint backup (epoch %d) to %s: %s",
                        epoch_num,
                        backup_root,
                        ", ".join(copied),
                    )
            except Exception as exc:
                logger.warning("Drive checkpoint sync failed (continuing training): %s", exc)

        model.add_callback("on_fit_epoch_end", _sync_checkpoints_to_drive)
        model.add_callback("on_train_end", _sync_checkpoints_to_drive)


def _locate_exported_tflite(
    exported: Any,
    best_weights: Path,
    prefer_int8: bool = False,
) -> Optional[Path]:
    """Locate the exported `.tflite` file across modern LiteRT and legacy SavedModel layouts."""
    candidates: list[Path] = []

    if exported:
        exported_path = Path(str(exported))
        if exported_path.is_file() and exported_path.suffix.lower() == ".tflite":
            return exported_path
        if exported_path.is_dir():
            candidates.extend(sorted(exported_path.glob("*.tflite")))

    # Check sibling paths next to best.pt
    for sibling in (
        best_weights.with_suffix(".tflite"),
        best_weights.with_name(f"{best_weights.stem}_float32.tflite"),
        best_weights.with_name(f"{best_weights.stem}_int8.tflite"),
    ):
        if sibling.is_file():
            candidates.append(sibling)

    saved_model_dir = best_weights.parent / f"{best_weights.stem}_saved_model"
    if saved_model_dir.is_dir():
        candidates.extend(sorted(saved_model_dir.glob("*.tflite")))

    if not candidates:
        return None

    # Deduplicate preserving order
    unique_candidates: list[Path] = []
    seen: set[Path] = set()
    for path in candidates:
        resolved = path.resolve()
        if resolved not in seen:
            seen.add(resolved)
            unique_candidates.append(path)

    if prefer_int8:
        for path in unique_candidates:
            if "int8" in path.stem.lower():
                return path
    else:
        for path in unique_candidates:
            stem_low = path.stem.lower()
            if "float32" in stem_low or stem_low == best_weights.stem.lower():
                return path
        # Avoid accidentally picking float16 if another candidate exists
        for path in unique_candidates:
            if "float16" not in path.stem.lower() and "fp16" not in path.stem.lower():
                return path

    return unique_candidates[0]


def verify_tflite_model(
    tflite_path: Path,
    expected_imgsz: int,
    expected_num_classes: int,
    expect_float32: bool = True,
) -> dict[str, Any]:
    """Verify exported Float32 TFLite model input/output shapes and run a dummy forward pass."""
    expected_input_shape = [1, 3, expected_imgsz, expected_imgsz]
    expected_output_shape = [1, expected_num_classes]

    report: dict[str, Any] = {
        "path": str(tflite_path),
        "exists": tflite_path.is_file(),
        "size_mb": round(tflite_path.stat().st_size / (1024 * 1024), 3) if tflite_path.is_file() else 0.0,
        "expected_input_shape": expected_input_shape,
        "expected_output_shape": expected_output_shape,
        "actual_input_shape": None,
        "actual_output_shape": None,
        "input_dtype": None,
        "output_dtype": None,
        "runtime": None,
        "inference_ok": False,
        "verified": False,
        "error": None,
    }

    if not tflite_path.is_file():
        report["error"] = f"TFLite file not found: {tflite_path}"
        logger.error("TFLite verification failed: %s", report["error"])
        return report

    interpreter_cls = None
    runtime_name = None
    for module_name, attr_path in (
        ("ai_edge_litert.interpreter", ("Interpreter",)),
        ("tensorflow.lite", ("Interpreter",)),
        ("tflite_runtime.interpreter", ("Interpreter",)),
    ):
        try:
            mod = __import__(module_name, fromlist=list(attr_path))
            interpreter_cls = getattr(mod, attr_path[0])
            runtime_name = module_name
            break
        except Exception:
            continue

    if interpreter_cls is None:
        report["error"] = (
            "No TFLite interpreter available (tried ai_edge_litert, tensorflow.lite, tflite_runtime)."
        )
        logger.warning("TFLite shape verification skipped: %s", report["error"])
        return report

    try:
        import numpy as np

        interpreter = interpreter_cls(model_path=str(tflite_path))
        interpreter.allocate_tensors()
        input_details = interpreter.get_input_details()
        output_details = interpreter.get_output_details()

        actual_input_shape = [int(d) for d in input_details[0]["shape"]]
        actual_output_shape = [int(d) for d in output_details[0]["shape"]]
        input_dtype = np.dtype(input_details[0]["dtype"]).name
        output_dtype = np.dtype(output_details[0]["dtype"]).name

        # Run a zero-filled dummy inference pass to validate runtime execution
        dummy_input = np.zeros(actual_input_shape, dtype=input_details[0]["dtype"])
        interpreter.set_tensor(input_details[0]["index"], dummy_input)
        interpreter.invoke()
        dummy_output = interpreter.get_tensor(output_details[0]["index"])
        inference_ok = list(dummy_output.shape) == actual_output_shape

        report.update(
            {
                "runtime": runtime_name,
                "actual_input_shape": actual_input_shape,
                "actual_output_shape": actual_output_shape,
                "input_dtype": input_dtype,
                "output_dtype": output_dtype,
                "inference_ok": inference_ok,
            }
        )

        mismatches: list[str] = []
        if actual_input_shape != expected_input_shape:
            mismatches.append(
                f"input shape {actual_input_shape} != expected {expected_input_shape}"
            )
        if actual_output_shape != expected_output_shape:
            mismatches.append(
                f"output shape {actual_output_shape} != expected {expected_output_shape}"
            )
        if expect_float32 and (input_dtype != "float32" or output_dtype != "float32"):
            mismatches.append(
                f"dtypes (input={input_dtype}, output={output_dtype}) != expected float32"
            )
        if not inference_ok:
            mismatches.append("dummy inference output shape mismatch")

        if not mismatches:
            report["verified"] = True
            logger.info(
                "TFLite verification PASSED (%s): input=%s (%s), output=%s (%s), size=%.2f MB",
                runtime_name,
                actual_input_shape,
                input_dtype,
                actual_output_shape,
                output_dtype,
                report["size_mb"],
            )
        else:
            report["error"] = "; ".join(mismatches)
            logger.error(
                "TFLite verification FAILED (%s): %s",
                runtime_name,
                report["error"],
            )
    except Exception as exc:
        report["error"] = str(exc)
        logger.error("TFLite verification encountered an error: %s", exc)

    return report


def export_to_tflite(
    best_weights: Path,
    weights_dir: Path,
    imgsz: int,
    num_classes: int,
    int8: bool = False,
    data_dir: Optional[Path] = None,
) -> tuple[Optional[Path], Optional[dict[str, Any]]]:
    """Export trained YOLO-cls weights to Float32 `best.tflite` (half=False) and verify shapes."""
    from ultralytics import YOLO

    logger.info(
        "Exporting %s to TFLite Float32 (imgsz=%d, int8=%s, half=False)...",
        best_weights,
        imgsz,
        int8,
    )
    try:
        model = YOLO(str(best_weights))
        export_kwargs: dict[str, Any] = {
            "format": "tflite",
            "imgsz": imgsz,
            "int8": int8,
            "half": False,  # Strictly Float32 to avoid FP16 TFLite/LiteRT export errors
        }
        if int8 and data_dir is not None:
            export_kwargs["data"] = str(data_dir.resolve())
        exported = model.export(**export_kwargs)
    except Exception as exc:
        logger.error(
            "TFLite export failed: %s\n"
            "Hint: Ensure TFLite/LiteRT export dependencies are installed, e.g.:\n"
            "  pip install 'ultralytics[export-litert]' ai-edge-litert litert-torch",
            exc,
        )
        return None, {
            "verified": False,
            "error": f"export failed: {exc}",
            "expected_input_shape": [1, 3, imgsz, imgsz],
            "expected_output_shape": [1, num_classes],
        }

    try:
        source_tflite = _locate_exported_tflite(
            exported=exported,
            best_weights=best_weights,
            prefer_int8=int8,
        )
        if source_tflite is None or not source_tflite.is_file():
            logger.error("TFLite export completed, but no .tflite file was located.")
            return None, {
                "verified": False,
                "error": "No .tflite file found after export.",
                "expected_input_shape": [1, 3, imgsz, imgsz],
                "expected_output_shape": [1, num_classes],
            }

        target = weights_dir / "best.tflite"
        safe_copy_file(source_tflite, target)
        logger.info("Saved Float32 TFLite model to: %s", target)

        verification = verify_tflite_model(
            tflite_path=target,
            expected_imgsz=imgsz,
            expected_num_classes=num_classes,
            expect_float32=not int8,
        )
        return target, verification
    except Exception as exc:
        logger.error("Failed while organizing or verifying exported TFLite file: %s", exc)
        return None, {
            "verified": False,
            "error": str(exc),
            "expected_input_shape": [1, 3, imgsz, imgsz],
            "expected_output_shape": [1, num_classes],
        }


def sync_export_artifacts_to_drive(
    drive_export_dir: Path,
    weights_dir: Path,
    run_dir: Path,
    val_dir: Optional[Path] = None,
    drive_backup_dir: Optional[Path] = None,
    data_dir: Optional[Path] = None,
) -> list[str]:
    """Copy all final model artifacts and plots to Google Drive export folder and verify them."""
    drive_export_dir.mkdir(parents=True, exist_ok=True)
    copied_names: list[str] = []

    # 1) Primary weight & metadata artifacts
    for filename in ("best.pt", "best.tflite", "training_metadata.json"):
        src = weights_dir / filename
        if safe_copy_file(src, drive_export_dir / filename):
            copied_names.append(filename)

    # 2) Training curves, metrics CSV, and confusion matrices (with fallbacks)
    search_dirs = [d for d in (run_dir, val_dir, drive_backup_dir) if d is not None and d.is_dir()]
    for filename in (
        "results.csv",
        "confusion_matrix_normalized.png",
        "confusion_matrix.png",
        "results.png",
    ):
        for candidate_dir in search_dirs:
            src = candidate_dir / filename
            if src.is_file():
                if safe_copy_file(src, drive_export_dir / filename):
                    copied_names.append(filename)
                break

    # 3) Optional dataset summary if available
    if data_dir is not None:
        summary_file = data_dir / "dataset_summary.json"
        if safe_copy_file(summary_file, drive_export_dir / "dataset_summary.json"):
            copied_names.append("dataset_summary.json")

    missing_required = [f for f in REQUIRED_EXPORT_FILES if not (drive_export_dir / f).is_file()]
    logger.info("Exported artifacts to Google Drive folder: %s", drive_export_dir)
    for name in sorted(set(copied_names)):
        saved_path = drive_export_dir / name
        size_mb = saved_path.stat().st_size / (1024 * 1024)
        logger.info("  - %-34s (%.2f MB)", name, size_mb)
    if missing_required:
        logger.warning(
            "Missing required export artifact(s) in %s: %s",
            drive_export_dir,
            ", ".join(missing_required),
        )
    else:
        logger.info("All required export artifacts verified in %s.", drive_export_dir)

    return copied_names


def parse_args(argv: Optional[list[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Train a YOLO11m-cls Egg Candling classifier with strong augmentations, "
        "Drive checkpointing/auto-resume, and verified Float32 TFLite export."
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
        default="yolo11m-cls.pt",
        help="Pretrained YOLO classification checkpoint (default: yolo11m-cls.pt).",
    )
    parser.add_argument(
        "--imgsz",
        type=int,
        default=320,
        help="Input image size (default: 320 for clearer blood-vessel detail).",
    )
    parser.add_argument(
        "--epochs",
        type=int,
        default=60,
        help="Number of training epochs (default: 60).",
    )
    parser.add_argument(
        "--patience",
        type=int,
        default=15,
        help="Early stopping patience in epochs (default: 15).",
    )
    parser.add_argument(
        "--batch",
        type=int,
        default=32,
        help="Batch size (default: 32; use -1 for AutoBatch).",
    )
    parser.add_argument(
        "--optimizer",
        type=str,
        default="AdamW",
        help="Optimizer choice (default: AdamW).",
    )
    parser.add_argument(
        "--lr0",
        type=float,
        default=0.001,
        help="Initial learning rate (default: 0.001).",
    )
    parser.add_argument(
        "--cos-lr",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Use cosine learning rate scheduler (default: True).",
    )
    parser.add_argument(
        "--dropout",
        type=float,
        default=0.2,
        help="Classifier dropout regularization (default: 0.2).",
    )
    parser.add_argument(
        "--weight-decay",
        type=float,
        default=0.0005,
        help="Optimizer weight decay (default: 0.0005).",
    )
    parser.add_argument(
        "--label-smoothing",
        type=float,
        default=0.05,
        help="CrossEntropy label smoothing to reduce overconfidence (default: 0.05).",
    )
    parser.add_argument(
        "--degrees",
        type=float,
        default=25.0,
        help="Random rotation range in degrees (default: 25.0).",
    )
    parser.add_argument(
        "--fliplr",
        type=float,
        default=0.5,
        help="Horizontal flip probability (default: 0.5).",
    )
    parser.add_argument(
        "--flipud",
        type=float,
        default=0.5,
        help="Vertical flip probability (default: 0.5).",
    )
    parser.add_argument(
        "--hsv-h",
        type=float,
        default=0.015,
        help="HSV-Hue augmentation fraction (default: 0.015).",
    )
    parser.add_argument(
        "--hsv-s",
        type=float,
        default=0.4,
        help="HSV-Saturation augmentation fraction (default: 0.4).",
    )
    parser.add_argument(
        "--hsv-v",
        type=float,
        default=0.4,
        help="HSV-Value/brightness augmentation fraction (default: 0.4).",
    )
    parser.add_argument(
        "--erasing",
        type=float,
        default=0.2,
        help="Random erasing probability (default: 0.2).",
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
        default="yolo11m_cls_320",
        help="Experiment run name (default: yolo11m_cls_320).",
    )
    parser.add_argument(
        "--weights-dir",
        type=Path,
        default=DEFAULT_WEIGHTS_DIR,
        help=f"Directory where final best.pt, best.tflite, and metadata are copied (default: {DEFAULT_WEIGHTS_DIR}).",
    )
    parser.add_argument(
        "--drive-backup-dir",
        type=Path,
        default=None,
        help="Optional Google Drive directory to sync last.pt, best.pt, and results.csv every epoch for disconnect recovery.",
    )
    parser.add_argument(
        "--drive-export-dir",
        type=Path,
        default=None,
        help="Optional Google Drive directory where final export artifacts (best.pt, best.tflite, metadata, results.csv, confusion_matrix_normalized.png) are saved.",
    )
    parser.add_argument(
        "--auto-resume",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Automatically resume from an interrupted last.pt in local runs or --drive-backup-dir (default: True).",
    )
    parser.add_argument(
        "--resume",
        type=Path,
        default=None,
        help="Explicit path to a last.pt checkpoint to resume from.",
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
        help="Export best.pt to Float32 best.tflite (half=False) and verify input/output shapes.",
    )
    parser.add_argument(
        "--int8",
        action="store_true",
        help="Optional INT8 quantization when exporting to TFLite (default: Float32).",
    )
    return parser.parse_args(argv)


def main(argv: Optional[list[str]] = None) -> int:
    args = parse_args(argv)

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

    target_run_dir = (args.project / args.name).resolve()

    try:
        resume_ckpt = resolve_resume_checkpoint(
            explicit_resume=args.resume,
            auto_resume=args.auto_resume,
            target_run_dir=target_run_dir,
            drive_backup_dir=args.drive_backup_dir,
            expected_model=args.model,
            expected_imgsz=args.imgsz,
        )
    except Exception as exc:
        logger.error("%s", exc)
        return 1

    logger.info("Starting YOLO classification training")
    logger.info("  Model          : %s", args.model)
    logger.info("  Dataset        : %s (%d classes: %s)", args.data, len(classes), ", ".join(classes))
    logger.info(
        "  Core Settings  : imgsz=%d, epochs=%d, patience=%d, batch=%d",
        args.imgsz,
        args.epochs,
        args.patience,
        args.batch,
    )
    logger.info(
        "  Optimization   : optimizer=%s, lr0=%g, cos_lr=%s, dropout=%g, weight_decay=%g, label_smoothing=%g",
        args.optimizer,
        args.lr0,
        args.cos_lr,
        args.dropout,
        args.weight_decay,
        args.label_smoothing,
    )
    logger.info(
        "  Augmentations  : degrees=%g, fliplr=%g, flipud=%g, hsv=(%g, %g, %g), erasing=%g",
        args.degrees,
        args.fliplr,
        args.flipud,
        args.hsv_h,
        args.hsv_s,
        args.hsv_v,
        args.erasing,
    )
    if args.drive_backup_dir is not None:
        logger.info("  Drive Backup   : %s (auto_resume=%s)", args.drive_backup_dir, args.auto_resume)
    if args.drive_export_dir is not None:
        logger.info("  Drive Export   : %s", args.drive_export_dir)

    if resume_ckpt is not None:
        logger.info("  Resume Ckpt    : %s", resume_ckpt)
        model = YOLO(str(resume_ckpt))
        register_training_callbacks(
            model=model,
            label_smoothing=args.label_smoothing,
            degrees=args.degrees,
            drive_backup_dir=args.drive_backup_dir,
        )
        train_kwargs: dict[str, Any] = {
            "resume": True,
            "data": str(args.data.resolve()),
        }
        if args.device is not None:
            train_kwargs["device"] = args.device
    else:
        model = YOLO(args.model)
        register_training_callbacks(
            model=model,
            label_smoothing=args.label_smoothing,
            degrees=args.degrees,
            drive_backup_dir=args.drive_backup_dir,
        )
        train_kwargs = {
            "data": str(args.data.resolve()),
            "imgsz": args.imgsz,
            "epochs": args.epochs,
            "patience": args.patience,
            "batch": args.batch,
            "optimizer": args.optimizer,
            "lr0": args.lr0,
            "cos_lr": args.cos_lr,
            "dropout": args.dropout,
            "weight_decay": args.weight_decay,
            "degrees": args.degrees,
            "fliplr": args.fliplr,
            "flipud": args.flipud,
            "hsv_h": args.hsv_h,
            "hsv_s": args.hsv_s,
            "hsv_v": args.hsv_v,
            "erasing": args.erasing,
            "workers": args.workers,
            "project": str(args.project.resolve()),
            "name": args.name,
            "exist_ok": True,
            "seed": args.seed,
            "pretrained": True,
            "plots": True,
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
        if args.drive_backup_dir is not None and (args.drive_backup_dir / "best.pt").is_file():
            logger.warning("Local best.pt not found; recovering best.pt from Drive backup.")
            run_best_pt = args.drive_backup_dir / "best.pt"
        else:
            run_last_pt = save_dir / "weights" / "last.pt"
            if run_last_pt.is_file():
                logger.warning("best.pt not found; falling back to last.pt.")
                run_best_pt = run_last_pt
            else:
                logger.error("No trained weights found in %s", save_dir / "weights")
                return 1

    args.weights_dir.mkdir(parents=True, exist_ok=True)
    final_best_pt = args.weights_dir / "best.pt"
    safe_copy_file(run_best_pt, final_best_pt)
    logger.info("Saved best model weights to: %s", final_best_pt)

    # Evaluate best.pt on validation split for clean summary metrics and confusion matrix fallback
    metrics_dict: dict[str, Any] = {}
    val_save_dir: Optional[Path] = None
    try:
        best_model = YOLO(str(final_best_pt))
        val_metrics = best_model.val(
            data=str(args.data.resolve()),
            imgsz=args.imgsz,
            plots=True,
        )
        if hasattr(val_metrics, "top1"):
            metrics_dict["top1_accuracy"] = round(float(val_metrics.top1), 4)
        if hasattr(val_metrics, "top5"):
            metrics_dict["top5_accuracy"] = round(float(val_metrics.top5), 4)
        if hasattr(val_metrics, "save_dir") and val_metrics.save_dir is not None:
            val_save_dir = Path(val_metrics.save_dir)
        logger.info("Validation metrics: %s", metrics_dict)
    except Exception as exc:
        logger.warning("Post-training validation step skipped due to error: %s", exc)

    tflite_path: Optional[Path] = None
    tflite_verification: Optional[dict[str, Any]] = None
    try:
        if args.export_tflite:
            tflite_path, tflite_verification = export_to_tflite(
                best_weights=final_best_pt,
                weights_dir=args.weights_dir,
                imgsz=args.imgsz,
                num_classes=len(classes),
                int8=args.int8,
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
            "num_classes": len(classes),
            "imgsz": args.imgsz,
            "epochs": args.epochs,
            "patience": args.patience,
            "batch": args.batch,
            "optimizer": args.optimizer,
            "lr0": args.lr0,
            "cos_lr": args.cos_lr,
            "dropout": args.dropout,
            "weight_decay": args.weight_decay,
            "label_smoothing": args.label_smoothing,
            "augmentations": {
                "degrees": args.degrees,
                "fliplr": args.fliplr,
                "flipud": args.flipud,
                "hsv_h": args.hsv_h,
                "hsv_s": args.hsv_s,
                "hsv_v": args.hsv_v,
                "erasing": args.erasing,
            },
            "resumed_from": str(resume_ckpt) if resume_ckpt else None,
            "drive_backup_dir": str(args.drive_backup_dir) if args.drive_backup_dir else None,
            "drive_export_dir": str(args.drive_export_dir) if args.drive_export_dir else None,
            "run_dir": str(save_dir),
            "val_dir": str(val_save_dir) if val_save_dir else None,
            "best_pt": str(final_best_pt),
            "tflite": str(tflite_path) if tflite_path else None,
            "tflite_precision": "int8" if args.int8 else "float32",
            "tflite_verification": tflite_verification,
            "metrics": metrics_dict,
        }
        metadata_path = args.weights_dir / "training_metadata.json"
        metadata_path.write_text(json.dumps(metadata, indent=2, ensure_ascii=False), encoding="utf-8")
        logger.info("Training metadata saved to: %s", metadata_path)

        if args.drive_export_dir is not None:
            try:
                sync_export_artifacts_to_drive(
                    drive_export_dir=args.drive_export_dir,
                    weights_dir=args.weights_dir,
                    run_dir=save_dir,
                    val_dir=val_save_dir,
                    drive_backup_dir=args.drive_backup_dir,
                    data_dir=args.data,
                )
            except Exception as exc:
                logger.error("Failed to sync export artifacts to Google Drive: %s", exc)

    if args.export_tflite and tflite_verification is not None and not tflite_verification.get("verified", False):
        logger.warning(
            "Training & backups succeeded, but TFLite verification did not pass: %s",
            tflite_verification.get("error"),
        )

    return 0


if __name__ == "__main__":
    sys.exit(main())
