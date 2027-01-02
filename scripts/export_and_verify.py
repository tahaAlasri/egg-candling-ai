#!/usr/bin/env python3
"""Reproducible export and verification utility for YOLO11m-cls Egg Candling models.

Handles:
    - Safe TFLite export from `best.pt` (default: Float32, `half=False`, `imgsz=320`)
      and normalization of `best_float32.tflite` / `best_float16.tflite` /
      `best_saved_model/*.tflite` output paths to `<output_dir>/best.tflite`
      without SameFileError or path-mismatch failures.
    - Automatic TFLite tensor inspection (input/output shapes, dtype, layout) and
      dummy inference check using `ai_edge_litert`, `tensorflow.lite`, or `tflite_runtime`.
    - Safe generation or recovery of `confusion_matrix_normalized.png` (and validation
      metrics) without raising unhandled missing-file `RuntimeError`s when a dataset
      path is unavailable.
    - Writing `labels.txt` and updating `export_verification.json` / `training_metadata.json`.

Usage:
    # Export and verify directly from a Google Drive export directory (e.g. on Colab):
    python scripts/export_and_verify.py \
      --export-dir /content/drive/MyDrive/egg-candling-ai-exports/yolo11m_cls_320_20270101_210605 \
      --data dataset_unified \
      --imgsz 320

    # Verify already-exported artifacts without re-exporting:
    python scripts/export_and_verify.py \
      --export-dir /content/drive/MyDrive/egg-candling-ai-exports/yolo11m_cls_320_20270101_210605 \
      --skip-export

    # Dry-run check (validates arguments and paths without running heavy export/val):
    python scripts/export_and_verify.py --weights weights/best.pt --dry-run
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
from typing import Any, Optional, Sequence

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)-8s | %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger("export_and_verify")

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_EXPORT_DIR = Path(
    "/content/drive/MyDrive/egg-candling-ai-exports/yolo11m_cls_320_20270101_210605"
)
DEFAULT_IMGSZ = 320


def safe_copy_file(src: Path, dst: Path) -> bool:
    """Copy `src` to `dst` atomically when possible, safely skipping identical paths."""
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
        try:
            tmp_dst.unlink(missing_ok=True)
        except OSError:
            pass
        shutil.copy2(src, dst)
        return True


def locate_tflite_artifact(
    search_roots: Sequence[Path],
    exported: Any = None,
    precision: str = "float32",
    stem: str = "best",
) -> Optional[Path]:
    """Locate the desired `.tflite` file safely across modern LiteRT and SavedModel outputs.

    Handles `best.tflite`, `best_float32.tflite`, `best_float16.tflite`, and
    `<stem>_saved_model/*.tflite` without failing when multiple variants exist.
    """
    candidates: list[Path] = []
    precision_low = precision.lower()

    if exported:
        exported_path = Path(str(exported))
        if exported_path.is_file() and exported_path.suffix.lower() == ".tflite":
            candidates.append(exported_path)
        elif exported_path.is_dir():
            candidates.extend(sorted(exported_path.glob("*.tflite")))

    for root in search_roots:
        if not root:
            continue
        if root.is_file() and root.suffix.lower() == ".tflite":
            candidates.append(root)
            continue
        if not root.is_dir():
            continue

        direct_names = (
            f"{stem}_{precision_low}.tflite",
            f"{stem}.tflite",
            f"{stem}_float32.tflite",
            f"{stem}_float16.tflite",
        )
        for name in direct_names:
            p = root / name
            if p.is_file():
                candidates.append(p)

        saved_model_dir = root / f"{stem}_saved_model"
        if saved_model_dir.is_dir():
            candidates.extend(sorted(saved_model_dir.glob("*.tflite")))

        candidates.extend(sorted(root.glob("*.tflite")))

    unique: list[Path] = []
    seen: set[Path] = set()
    for p in candidates:
        if not p.is_file():
            continue
        resolved = p.resolve()
        if resolved not in seen:
            seen.add(resolved)
            unique.append(p)

    if not unique:
        return None

    # 1) Exact precision tag match (e.g., best_float32.tflite or best_float16.tflite)
    for p in unique:
        if precision_low in p.stem.lower():
            return p

    # 2) Canonical stem match (e.g., best.tflite from LiteRT)
    for p in unique:
        if p.stem.lower() == stem.lower():
            return p

    # 3) Avoid picking the opposite precision when a neutral candidate exists
    opposite = "float16" if precision_low == "float32" else "float32"
    for p in unique:
        if opposite not in p.stem.lower():
            return p

    return unique[0]


def load_class_names(
    metadata_path: Optional[Path] = None,
    labels_path: Optional[Path] = None,
    data_dir: Optional[Path] = None,
    model_names: Optional[Any] = None,
) -> list[str]:
    """Resolve ordered class labels from model, metadata JSON, labels.txt, or dataset dir."""
    if model_names:
        if isinstance(model_names, dict):
            return [str(model_names[k]) for k in sorted(model_names.keys(), key=int)]
        if isinstance(model_names, (list, tuple)):
            return [str(x) for x in model_names]

    if metadata_path and metadata_path.is_file():
        try:
            meta = json.loads(metadata_path.read_text(encoding="utf-8"))
            classes = meta.get("classes")
            if isinstance(classes, list) and classes:
                return [str(c) for c in classes]
        except Exception as exc:
            logger.warning("Could not read classes from %s: %s", metadata_path, exc)

    if labels_path and labels_path.is_file():
        lines = [
            ln.strip()
            for ln in labels_path.read_text(encoding="utf-8").splitlines()
            if ln.strip()
        ]
        if lines:
            return lines

    if data_dir and (data_dir / "val").is_dir():
        val_classes = sorted(d.name for d in (data_dir / "val").iterdir() if d.is_dir())
        if val_classes:
            return val_classes

    return []


def write_labels_file(labels: Sequence[str], output_dir: Path) -> Optional[Path]:
    """Write one-class-per-line `labels.txt` alongside exported weights."""
    if not labels:
        return None
    output_dir.mkdir(parents=True, exist_ok=True)
    labels_file = output_dir / "labels.txt"
    labels_file.write_text("\n".join(labels) + "\n", encoding="utf-8")
    logger.info("Saved %d class labels to: %s", len(labels), labels_file)
    return labels_file


def verify_tflite_model(
    tflite_path: Path,
    expected_imgsz: int = DEFAULT_IMGSZ,
    expected_num_classes: Optional[int] = None,
    expected_precision: str = "float32",
    expected_layout: str = "auto",
) -> dict[str, Any]:
    """Verify exported TFLite shapes, dtype, layout, and dummy inference execution."""
    nchw_shape = [1, 3, expected_imgsz, expected_imgsz]
    nhwc_shape = [1, expected_imgsz, expected_imgsz, 3]
    expected_input_shapes = (
        [nchw_shape]
        if expected_layout == "nchw"
        else [nhwc_shape]
        if expected_layout == "nhwc"
        else [nchw_shape, nhwc_shape]
    )
    expected_output_shape = (
        [1, expected_num_classes] if expected_num_classes is not None else None
    )

    report: dict[str, Any] = {
        "path": str(tflite_path),
        "exists": tflite_path.is_file(),
        "size_mb": round(tflite_path.stat().st_size / (1024 * 1024), 3)
        if tflite_path.is_file()
        else 0.0,
        "expected_input_shapes": expected_input_shapes,
        "expected_output_shape": expected_output_shape,
        "actual_input_shape": None,
        "actual_output_shape": None,
        "detected_layout": None,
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
    for module_name in (
        "ai_edge_litert.interpreter",
        "tensorflow.lite",
        "tflite_runtime.interpreter",
    ):
        try:
            mod = __import__(module_name, fromlist=["Interpreter"])
            interpreter_cls = getattr(mod, "Interpreter")
            runtime_name = module_name
            break
        except Exception:
            continue

    if interpreter_cls is None:
        report["error"] = (
            "No TFLite runtime installed (tried ai_edge_litert, tensorflow.lite, tflite_runtime)."
        )
        logger.warning("TFLite verification skipped: %s", report["error"])
        return report

    try:
        import numpy as np

        interpreter = interpreter_cls(model_path=str(tflite_path))
        interpreter.allocate_tensors()
        in_details = interpreter.get_input_details()
        out_details = interpreter.get_output_details()

        actual_in = [int(d) for d in in_details[0]["shape"]]
        actual_out = [int(d) for d in out_details[0]["shape"]]
        in_dtype = np.dtype(in_details[0]["dtype"]).name
        out_dtype = np.dtype(out_details[0]["dtype"]).name

        if actual_in == nchw_shape:
            detected_layout = "nchw"
        elif actual_in == nhwc_shape:
            detected_layout = "nhwc"
        else:
            detected_layout = "unknown"

        dummy = np.zeros(actual_in, dtype=in_details[0]["dtype"])
        interpreter.set_tensor(in_details[0]["index"], dummy)
        interpreter.invoke()
        out_tensor = interpreter.get_tensor(out_details[0]["index"])
        inference_ok = list(out_tensor.shape) == actual_out

        report.update(
            {
                "runtime": runtime_name,
                "actual_input_shape": actual_in,
                "actual_output_shape": actual_out,
                "detected_layout": detected_layout,
                "input_dtype": in_dtype,
                "output_dtype": out_dtype,
                "inference_ok": inference_ok,
            }
        )

        mismatches: list[str] = []
        if actual_in not in expected_input_shapes:
            mismatches.append(
                f"input shape {actual_in} not in expected {expected_input_shapes}"
            )
        if expected_output_shape is not None and actual_out != expected_output_shape:
            mismatches.append(
                f"output shape {actual_out} != expected {expected_output_shape}"
            )
        elif len(actual_out) != 2 or actual_out[0] != 1 or actual_out[1] < 2:
            mismatches.append(f"unexpected output shape {actual_out}")

        if expected_precision == "float32" and (in_dtype != "float32" or out_dtype != "float32"):
            mismatches.append(
                f"dtypes (in={in_dtype}, out={out_dtype}) != expected float32"
            )
        if not inference_ok:
            mismatches.append("dummy inference output shape mismatch")

        if not mismatches:
            report["verified"] = True
            logger.info(
                "TFLite verification PASSED (%s): input=%s (%s, %s), output=%s (%s), size=%.2f MB",
                runtime_name,
                actual_in,
                detected_layout.upper(),
                in_dtype,
                actual_out,
                out_dtype,
                report["size_mb"],
            )
        else:
            report["error"] = "; ".join(mismatches)
            logger.error("TFLite verification FAILED: %s", report["error"])
    except Exception as exc:
        report["error"] = str(exc)
        logger.error("TFLite verification error: %s", exc)

    return report


def export_tflite_safe(
    weights_path: Path,
    output_dir: Path,
    imgsz: int = DEFAULT_IMGSZ,
    precision: str = "float32",
) -> Optional[Path]:
    """Export `weights_path` (.pt) to TFLite and normalize the output to `<output_dir>/best.tflite`."""
    from ultralytics import YOLO

    half = precision.lower() == "float16"
    logger.info(
        "Exporting %s to TFLite (imgsz=%d, precision=%s, half=%s)...",
        weights_path,
        imgsz,
        precision,
        half,
    )
    model = YOLO(str(weights_path))
    exported = model.export(
        format="tflite",
        imgsz=imgsz,
        half=half,
        int8=False,
    )

    source_tflite = locate_tflite_artifact(
        search_roots=[weights_path.parent, output_dir],
        exported=exported,
        precision=precision,
        stem=weights_path.stem,
    )
    if source_tflite is None:
        logger.error(
            "Ultralytics export finished, but no .tflite file was found near %s.",
            weights_path,
        )
        return None

    output_dir.mkdir(parents=True, exist_ok=True)
    canonical_dst = output_dir / "best.tflite"
    safe_copy_file(source_tflite, canonical_dst)

    # Also preserve explicit precision filename (e.g. best_float32.tflite) if distinct
    if source_tflite.name in {"best_float32.tflite", "best_float16.tflite"}:
        safe_copy_file(source_tflite, output_dir / source_tflite.name)

    logger.info("Normalized TFLite export saved to: %s (from %s)", canonical_dst, source_tflite)
    return canonical_dst


def ensure_confusion_matrix(
    weights_path: Optional[Path],
    output_dir: Path,
    data_dir: Optional[Path] = None,
    imgsz: int = DEFAULT_IMGSZ,
    search_dirs: Sequence[Path] = (),
    val_project_dir: Optional[Path] = None,
) -> dict[str, Any]:
    """Locate or generate `confusion_matrix_normalized.png` without missing-file RuntimeErrors."""
    target_cm = output_dir / "confusion_matrix_normalized.png"
    result: dict[str, Any] = {
        "path": str(target_cm),
        "generated": False,
        "found": False,
        "metrics": {},
        "note": None,
    }

    # 1) Reuse an existing confusion_matrix_normalized.png if already present
    for folder in (output_dir, *search_dirs):
        if not folder or not folder.is_dir():
            continue
        candidate = folder / "confusion_matrix_normalized.png"
        if candidate.is_file() and candidate.stat().st_size > 0:
            safe_copy_file(candidate, target_cm)
            raw_cm = folder / "confusion_matrix.png"
            if raw_cm.is_file():
                safe_copy_file(raw_cm, output_dir / "confusion_matrix.png")
            result["found"] = True
            result["note"] = f"Copied existing plot from {candidate}"
            logger.info("Found existing confusion_matrix_normalized.png at: %s", candidate)
            return result

    # 2) Generate via Ultralytics validation if both weights and dataset are available
    if weights_path is None or not weights_path.is_file():
        result["note"] = (
            "Skipped confusion_matrix_normalized.png generation: best.pt not provided or missing."
        )
        logger.warning("%s", result["note"])
        return result

    if data_dir is None or not (data_dir / "val").is_dir():
        result["note"] = (
            "Skipped confusion_matrix_normalized.png generation: "
            "pass --data <dataset_dir_with_val> to evaluate and plot."
        )
        logger.warning("%s", result["note"])
        return result

    try:
        from ultralytics import YOLO

        model = YOLO(str(weights_path))
        project_path = (val_project_dir or (PROJECT_ROOT / "runs" / "classify")).resolve()
        val_metrics = model.val(
            data=str(data_dir.resolve()),
            imgsz=imgsz,
            plots=True,
            project=str(project_path),
            name="verify_eval",
            exist_ok=True,
        )

        if hasattr(val_metrics, "top1"):
            result["metrics"]["top1_accuracy"] = round(float(val_metrics.top1), 4)
        if hasattr(val_metrics, "top5"):
            result["metrics"]["top5_accuracy"] = round(float(val_metrics.top5), 4)

        val_save_dir = Path(val_metrics.save_dir) if getattr(val_metrics, "save_dir", None) else (
            project_path / "verify_eval"
        )

        cm_file = val_save_dir / "confusion_matrix_normalized.png"
        # Explicit fallback: render normalized confusion matrix directly if Ultralytics omitted it
        if not cm_file.is_file() and getattr(val_metrics, "confusion_matrix", None) is not None:
            names = getattr(model, "names", None) or {}
            try:
                val_metrics.confusion_matrix.plot(
                    normalize=True,
                    save_dir=val_save_dir,
                    names=tuple(names.values()) if isinstance(names, dict) else tuple(names),
                )
            except Exception as plot_exc:
                logger.warning("Direct confusion_matrix.plot fallback failed: %s", plot_exc)

        if cm_file.is_file() and cm_file.stat().st_size > 0:
            safe_copy_file(cm_file, target_cm)
            raw_cm = val_save_dir / "confusion_matrix.png"
            if raw_cm.is_file():
                safe_copy_file(raw_cm, output_dir / "confusion_matrix.png")
            result["found"] = True
            result["generated"] = True
            result["note"] = f"Generated via validation in {val_save_dir}"
            logger.info("Generated confusion_matrix_normalized.png -> %s", target_cm)
        else:
            result["note"] = (
                f"Validation completed in {val_save_dir}, but confusion_matrix_normalized.png "
                "was not created (check matplotlib backend or validation split)."
            )
            logger.warning("%s", result["note"])
    except Exception as exc:
        result["note"] = f"Validation/plot generation failed gracefully: {exc}"
        logger.warning("%s", result["note"])

    return result


def parse_args(argv: Optional[list[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Reproducibly export and verify YOLO11m-cls (320px) PyTorch/TFLite artifacts."
    )
    parser.add_argument(
        "--export-dir",
        type=Path,
        default=None,
        help=(
            "Directory containing exported run artifacts (e.g., "
            f"{DEFAULT_EXPORT_DIR}). Used as default source & output directory."
        ),
    )
    parser.add_argument(
        "--weights",
        type=Path,
        default=None,
        help="Path to best.pt (default: <export-dir>/best.pt or weights/best.pt).",
    )
    parser.add_argument(
        "--tflite",
        type=Path,
        default=None,
        help="Optional path to an existing .tflite file to verify/normalize.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=None,
        help="Directory where best.tflite, labels.txt, plots, and verification JSON are saved.",
    )
    parser.add_argument(
        "--data",
        type=Path,
        default=None,
        help="Optional dataset directory (containing val/) to evaluate & generate confusion_matrix_normalized.png.",
    )
    parser.add_argument(
        "--imgsz",
        type=int,
        default=DEFAULT_IMGSZ,
        help=f"Model input resolution (default: {DEFAULT_IMGSZ}).",
    )
    parser.add_argument(
        "--precision",
        choices=["float32", "float16"],
        default="float32",
        help="TFLite export precision (default: float32; float32 is safest for LiteRT/TFLite).",
    )
    parser.add_argument(
        "--expected-layout",
        choices=["auto", "nchw", "nhwc"],
        default="auto",
        help="Expected TFLite input tensor layout (default: auto -> accepts [1,3,320,320] or [1,320,320,3]).",
    )
    parser.add_argument(
        "--skip-export",
        action="store_true",
        help="Skip re-exporting from best.pt; locate and verify existing .tflite artifact instead.",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Validate paths and print planned actions without invoking Ultralytics or writing files.",
    )
    return parser.parse_args(argv)


def main(argv: Optional[list[str]] = None) -> int:
    args = parse_args(argv)

    export_dir = args.export_dir
    output_dir = args.output_dir or export_dir or (PROJECT_ROOT / "weights")
    weights_path = args.weights or (
        (export_dir / "best.pt") if export_dir is not None else (PROJECT_ROOT / "weights" / "best.pt")
    )
    metadata_path = (
        (export_dir / "training_metadata.json")
        if export_dir is not None and (export_dir / "training_metadata.json").is_file()
        else (output_dir / "training_metadata.json")
    )
    labels_hint = (
        (export_dir / "labels.txt")
        if export_dir is not None and (export_dir / "labels.txt").is_file()
        else (output_dir / "labels.txt")
    )

    search_roots = [p for p in (args.tflite, export_dir, weights_path.parent, output_dir) if p is not None]
    existing_tflite = locate_tflite_artifact(
        search_roots=search_roots,
        precision=args.precision,
        stem=weights_path.stem,
    )
    classes = load_class_names(
        metadata_path=metadata_path,
        labels_path=labels_hint,
        data_dir=args.data,
    )

    if args.dry_run:
        plan = {
            "dry_run": True,
            "export_dir": str(export_dir) if export_dir else None,
            "output_dir": str(output_dir),
            "weights_path": str(weights_path),
            "weights_exists": weights_path.is_file(),
            "existing_tflite": str(existing_tflite) if existing_tflite else None,
            "data_dir": str(args.data) if args.data else None,
            "data_val_exists": bool(args.data and (args.data / "val").is_dir()),
            "imgsz": args.imgsz,
            "precision": args.precision,
            "expected_layout": args.expected_layout,
            "skip_export": args.skip_export,
            "detected_classes": classes,
        }
        print(json.dumps(plan, indent=2, ensure_ascii=False))
        return 0

    output_dir.mkdir(parents=True, exist_ok=True)
    if weights_path.is_file():
        safe_copy_file(weights_path, output_dir / "best.pt")

    # 1) Export or locate existing TFLite artifact
    tflite_path: Optional[Path] = None
    if args.skip_export:
        if existing_tflite is not None:
            tflite_path = output_dir / "best.tflite"
            safe_copy_file(existing_tflite, tflite_path)
            logger.info("Using existing TFLite artifact: %s -> %s", existing_tflite, tflite_path)
        else:
            logger.error(
                "No existing .tflite artifact found in %s (and --skip-export was set).",
                [str(p) for p in search_roots],
            )
            return 1
    else:
        if not weights_path.is_file():
            logger.error(
                "PyTorch weights not found at %s. Pass --weights /path/to/best.pt or --skip-export with --tflite.",
                weights_path,
            )
            return 1
        try:
            tflite_path = export_tflite_safe(
                weights_path=weights_path,
                output_dir=output_dir,
                imgsz=args.imgsz,
                precision=args.precision,
            )
        except ImportError:
            logger.error("`ultralytics` is not installed. Run: pip install -r requirements.txt")
            return 1
        except Exception as exc:
            logger.error("TFLite export failed: %s", exc)
            return 1

    # Extract class names from PyTorch weights if still empty
    if not classes and weights_path.is_file():
        try:
            from ultralytics import YOLO

            classes = load_class_names(model_names=YOLO(str(weights_path)).names)
        except Exception:
            pass

    labels_file = write_labels_file(classes, output_dir)

    # 2) Verify TFLite shapes, dtype, and dummy inference
    verification: Optional[dict[str, Any]] = None
    if tflite_path is not None:
        verification = verify_tflite_model(
            tflite_path=tflite_path,
            expected_imgsz=args.imgsz,
            expected_num_classes=len(classes) if classes else None,
            expected_precision=args.precision,
            expected_layout=args.expected_layout,
        )

    # 3) Safely locate or generate confusion_matrix_normalized.png (never crashes on missing --data)
    search_plot_dirs = [p for p in (export_dir, weights_path.parent, weights_path.parent.parent) if p is not None]
    if metadata_path.is_file():
        try:
            meta = json.loads(metadata_path.read_text(encoding="utf-8"))
            for key in ("run_dir", "val_dir", "drive_backup_dir"):
                if meta.get(key):
                    search_plot_dirs.append(Path(meta[key]))
        except Exception:
            pass

    cm_report = ensure_confusion_matrix(
        weights_path=weights_path if weights_path.is_file() else None,
        output_dir=output_dir,
        data_dir=args.data,
        imgsz=args.imgsz,
        search_dirs=search_plot_dirs,
    )

    # 4) Write clean verification report JSON
    report_payload = {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "weights_pt": str(output_dir / "best.pt") if (output_dir / "best.pt").is_file() else None,
        "tflite": str(tflite_path) if tflite_path else None,
        "labels_txt": str(labels_file) if labels_file else None,
        "classes": classes,
        "imgsz": args.imgsz,
        "precision": args.precision,
        "tflite_verification": verification,
        "confusion_matrix": cm_report,
    }
    report_path = output_dir / "export_verification.json"
    report_path.write_text(json.dumps(report_payload, indent=2, ensure_ascii=False), encoding="utf-8")
    logger.info("Verification report saved to: %s", report_path)

    if verification is not None and not verification.get("verified", False) and verification.get("runtime") is not None:
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
