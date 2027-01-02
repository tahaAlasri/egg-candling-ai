#!/usr/bin/env python3
"""Run Egg Candling classification inference on an image using PyTorch (.pt) or TFLite (.tflite).

Defaults to `imgsz=320` for YOLO11m-cls models and outputs class probabilities in plain text or JSON.

Usage:
    # PyTorch weights (.pt):
    python scripts/predict.py path/to/egg.jpg --weights weights/best.pt --imgsz 320

    # TFLite weights (.tflite) with sibling training_metadata.json or labels.txt:
    python scripts/predict.py path/to/egg.jpg \
      --weights /content/drive/MyDrive/egg-candling-ai-exports/yolo11m_cls_320_20270101_210605/best.tflite

    # Export directory directly (auto-resolves weights & sibling labels):
    python scripts/predict.py path/to/egg.jpg \
      --weights /content/drive/MyDrive/egg-candling-ai-exports/yolo11m_cls_320_20270101_210605 --json
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path
from typing import Any, Optional, Sequence

import numpy as np
from PIL import Image, ImageOps, UnidentifiedImageError

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)-8s | %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger("predict")

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_WEIGHTS = PROJECT_ROOT / "weights" / "best.pt"
DEFAULT_TFLITE = PROJECT_ROOT / "weights" / "best.tflite"
DEFAULT_IMGSZ = 320


def resolve_weights_path(requested: Optional[Path], prefer_tflite: bool = False) -> Path:
    """Locate `.pt` or `.tflite` weights from a file path, export directory, or default locations."""
    if requested is not None:
        if requested.is_file():
            if requested.suffix.lower() not in {".pt", ".tflite"}:
                raise ValueError(
                    f"Unsupported model file extension '{requested.suffix}' for {requested}. "
                    "Expected a `.pt` or `.tflite` file."
                )
            return requested

        if requested.is_dir():
            search_order = (
                ("best.tflite", "best_float32.tflite", "best_float16.tflite", "best.pt")
                if prefer_tflite
                else ("best.pt", "best.tflite", "best_float32.tflite", "best_float16.tflite")
            )
            for name in search_order:
                candidate = requested / name
                if candidate.is_file():
                    return candidate
            saved_dir = requested / "best_saved_model"
            if saved_dir.is_dir():
                for name in ("best_float32.tflite", "best_float16.tflite"):
                    candidate = saved_dir / name
                    if candidate.is_file():
                        return candidate
            raise FileNotFoundError(
                f"No supported model weights (best.pt / best.tflite / best_float32.tflite) "
                f"found inside directory: {requested}"
            )

        raise FileNotFoundError(
            f"Model weights not found at: {requested}\n"
            "Verify the path (or mount Google Drive if using /content/drive/MyDrive/...)."
        )

    defaults = (DEFAULT_TFLITE, DEFAULT_WEIGHTS) if prefer_tflite else (DEFAULT_WEIGHTS, DEFAULT_TFLITE)
    for default_path in defaults:
        if default_path.is_file():
            return default_path

    runs_dir = PROJECT_ROOT / "runs" / "classify"
    if runs_dir.is_dir():
        candidates = sorted(
            runs_dir.glob("*/weights/best.pt"),
            key=lambda p: p.stat().st_mtime,
            reverse=True,
        )
        if candidates:
            return candidates[0]

    raise FileNotFoundError(
        f"No trained weights found at {DEFAULT_WEIGHTS}, {DEFAULT_TFLITE}, or under {runs_dir}.\n"
        "Pass `--weights /path/to/best.pt` or `--weights /path/to/best.tflite`."
    )


def validate_input_image(image_path: Path) -> None:
    """Verify the target image exists and can be decoded cleanly."""
    if not image_path.is_file():
        raise FileNotFoundError(f"Input image not found: {image_path}")
    try:
        with Image.open(image_path) as img:
            img.verify()
    except (UnidentifiedImageError, OSError) as exc:
        raise ValueError(f"Input file is not a valid image ({image_path}): {exc}") from exc


def load_labels_file(labels_path: Path) -> list[str]:
    """Load ordered class labels from a `.txt`, `.json` (`classes`), or `.yaml` (`names`) file."""
    if not labels_path.is_file():
        raise FileNotFoundError(f"Labels file not found: {labels_path}")

    suffix = labels_path.suffix.lower()
    if suffix == ".json":
        try:
            payload = json.loads(labels_path.read_text(encoding="utf-8"))
        except json.JSONDecodeError as exc:
            raise ValueError(f"Invalid JSON in labels file {labels_path}: {exc}") from exc
        if isinstance(payload, list):
            classes = [str(x).strip() for x in payload if str(x).strip()]
        elif isinstance(payload, dict) and isinstance(payload.get("classes"), list):
            classes = [str(x).strip() for x in payload["classes"] if str(x).strip()]
        else:
            raise ValueError(
                f"JSON labels file {labels_path} must be a list or contain a non-empty 'classes' list."
            )
    elif suffix in {".yaml", ".yml"}:
        try:
            import yaml

            payload = yaml.safe_load(labels_path.read_text(encoding="utf-8")) or {}
        except Exception as exc:
            raise ValueError(f"Failed to parse YAML labels file {labels_path}: {exc}") from exc
        names = payload.get("names") if isinstance(payload, dict) else None
        if isinstance(names, dict):
            classes = [str(names[k]).strip() for k in sorted(names.keys(), key=int)]
        elif isinstance(names, list):
            classes = [str(x).strip() for x in names if str(x).strip()]
        else:
            raise ValueError(f"YAML labels file {labels_path} must define a 'names' mapping or list.")
    else:
        classes = [
            ln.strip()
            for ln in labels_path.read_text(encoding="utf-8").splitlines()
            if ln.strip()
        ]

    if not classes:
        raise ValueError(f"Labels file is empty: {labels_path}")
    return classes


def resolve_tflite_labels(weights_path: Path, requested_labels: Optional[Path] = None) -> list[str]:
    """Resolve class labels for TFLite inference from `--labels` or sibling metadata/labels files."""
    if requested_labels is not None:
        return load_labels_file(requested_labels)

    parent = weights_path.parent
    candidate_dirs = [parent]
    if parent.name.endswith("_saved_model") and parent.parent != parent:
        candidate_dirs.append(parent.parent)

    for directory in candidate_dirs:
        for filename in ("training_metadata.json", "export_verification.json", "labels.txt"):
            candidate = directory / filename
            if candidate.is_file():
                try:
                    return load_labels_file(candidate)
                except ValueError:
                    continue

    raise FileNotFoundError(
        f"No class label file found alongside {weights_path}.\n"
        "Provide `--labels /path/to/labels.txt` (or `training_metadata.json`), "
        "or run `scripts/export_and_verify.py` to generate `labels.txt`."
    )


def preprocess_image_for_tflite(
    image_path: Path,
    input_shape: Sequence[int],
    input_dtype: Any,
    imgsz: int = DEFAULT_IMGSZ,
    quantization: tuple[float, int] = (0.0, 0),
) -> np.ndarray:
    """Preprocess an RGB image into NCHW or NHWC tensor matching Ultralytics classify transforms."""
    shape = [int(d) for d in input_shape]
    if len(shape) != 4:
        raise ValueError(f"Expected 4D TFLite input tensor shape, got {shape}")

    if shape[1] == 3:
        layout = "nchw"
        target_h, target_w = shape[2], shape[3]
    elif shape[3] == 3:
        layout = "nhwc"
        target_h, target_w = shape[1], shape[2]
    else:
        raise ValueError(f"Unable to infer NCHW/NHWC channel axis from TFLite input shape {shape}")

    if target_h <= 0 or target_w <= 0:
        target_h = target_w = imgsz

    with Image.open(image_path) as img:
        img = ImageOps.exif_transpose(img).convert("RGB")
        # Center-crop to square and resize (matches Ultralytics classify_transforms)
        min_side = min(img.width, img.height)
        left = (img.width - min_side) // 2
        top = (img.height - min_side) // 2
        img = img.crop((left, top, left + min_side, top + min_side))
        img = img.resize((target_w, target_h), Image.Resampling.BILINEAR)
        arr = np.asarray(img, dtype=np.float32) / 255.0

    if layout == "nchw":
        arr = np.transpose(arr, (2, 0, 1))
    arr = np.expand_dims(arr, axis=0)

    dtype_name = np.dtype(input_dtype).name
    if dtype_name == "float32":
        return arr.astype(np.float32)
    if dtype_name == "float16":
        return arr.astype(np.float16)
    if dtype_name in {"uint8", "int8"}:
        scale, zero_point = quantization
        if scale and scale > 0:
            quantized = np.round(arr / scale + zero_point)
        else:
            quantized = np.round(arr * 255.0)
        info = np.iinfo(np.dtype(input_dtype))
        return np.clip(quantized, info.min, info.max).astype(input_dtype)

    return arr.astype(input_dtype)


def normalize_probabilities(raw_scores: np.ndarray) -> np.ndarray:
    """Convert model outputs to a 1D probability vector without double-applying softmax."""
    vec = np.asarray(raw_scores, dtype=np.float64).reshape(-1)
    if vec.size == 0:
        raise ValueError("Model returned an empty output tensor.")

    total = float(np.sum(vec))
    if float(np.min(vec)) >= -1e-5 and float(np.max(vec)) <= 1.0 + 1e-5 and abs(total - 1.0) <= 1e-2:
        clipped = np.clip(vec, 0.0, 1.0)
        denom = float(np.sum(clipped))
        return clipped / denom if denom > 0 else clipped

    shifted = vec - float(np.max(vec))
    exps = np.exp(shifted)
    return exps / float(np.sum(exps))


def _load_tflite_interpreter(weights_path: Path):
    for module_name in (
        "ai_edge_litert.interpreter",
        "tensorflow.lite",
        "tflite_runtime.interpreter",
    ):
        try:
            mod = __import__(module_name, fromlist=["Interpreter"])
            interpreter_cls = getattr(mod, "Interpreter")
            interpreter = interpreter_cls(model_path=str(weights_path))
            interpreter.allocate_tensors()
            return interpreter, module_name
        except ImportError:
            continue
    raise ImportError(
        "No TFLite runtime is installed for `.tflite` inference. Install one of:\n"
        "  pip install ai-edge-litert\n"
        "  pip install tensorflow"
    )


def _format_prediction_payload(
    image_path: Path,
    weights_path: Path,
    backend: str,
    imgsz: int,
    labels: Sequence[str],
    probs: Sequence[float],
) -> dict[str, Any]:
    if len(labels) != len(probs):
        raise ValueError(
            f"Class label count ({len(labels)}: {list(labels)}) does not match "
            f"model output size ({len(probs)})."
        )

    all_scores = sorted(
        [
            {"class": str(label), "confidence": round(float(score), 6)}
            for label, score in zip(labels, probs)
        ],
        key=lambda item: item["confidence"],
        reverse=True,
    )
    top1 = all_scores[0]
    return {
        "image": str(image_path),
        "weights": str(weights_path),
        "backend": backend,
        "imgsz": imgsz,
        "predicted_class": top1["class"],
        "confidence": top1["confidence"],
        "confidence_percent": round(top1["confidence"] * 100.0, 2),
        "probabilities": {item["class"]: item["confidence"] for item in all_scores},
        "all_classes": all_scores,
    }


def predict_with_pt(
    image_path: Path,
    weights_path: Path,
    imgsz: int = DEFAULT_IMGSZ,
    device: Optional[str] = None,
) -> dict[str, Any]:
    """Run classification inference using Ultralytics PyTorch `.pt` weights."""
    try:
        from ultralytics import YOLO
    except ImportError as exc:
        raise ImportError(
            "`ultralytics` is not installed. Install dependencies with:\n"
            "  pip install -r requirements.txt"
        ) from exc

    model = YOLO(str(weights_path))
    predict_kwargs: dict[str, Any] = {"imgsz": imgsz, "verbose": False}
    if device is not None:
        predict_kwargs["device"] = device

    results = model.predict(source=str(image_path), **predict_kwargs)
    if not results or results[0].probs is None:
        raise RuntimeError(
            "Model did not return classification probabilities. Ensure weights are a YOLO-cls model."
        )

    result = results[0]
    names = result.names
    prob_list = [float(x) for x in result.probs.data.tolist()]
    labels = [str(names[idx]) for idx in range(len(prob_list))]
    return _format_prediction_payload(
        image_path=image_path,
        weights_path=weights_path,
        backend="pytorch",
        imgsz=imgsz,
        labels=labels,
        probs=prob_list,
    )


def predict_with_tflite(
    image_path: Path,
    weights_path: Path,
    imgsz: int = DEFAULT_IMGSZ,
    labels_path: Optional[Path] = None,
) -> dict[str, Any]:
    """Run classification inference using a `.tflite` model and resolved class labels."""
    labels = resolve_tflite_labels(weights_path=weights_path, requested_labels=labels_path)
    interpreter, runtime_name = _load_tflite_interpreter(weights_path)

    in_details = interpreter.get_input_details()[0]
    out_details = interpreter.get_output_details()[0]

    input_tensor = preprocess_image_for_tflite(
        image_path=image_path,
        input_shape=in_details["shape"],
        input_dtype=in_details["dtype"],
        imgsz=imgsz,
        quantization=tuple(in_details.get("quantization", (0.0, 0))),
    )
    interpreter.set_tensor(in_details["index"], input_tensor)
    interpreter.invoke()
    raw_output = interpreter.get_tensor(out_details["index"])

    # Dequantize if output tensor is quantized integer
    out_dtype = np.dtype(out_details["dtype"]).name
    if out_dtype in {"uint8", "int8"}:
        scale, zero_point = out_details.get("quantization", (0.0, 0))
        if scale and scale > 0:
            raw_output = (raw_output.astype(np.float32) - zero_point) * scale

    probs = normalize_probabilities(raw_output)
    return _format_prediction_payload(
        image_path=image_path,
        weights_path=weights_path,
        backend=f"tflite:{runtime_name}",
        imgsz=imgsz,
        labels=labels,
        probs=probs.tolist(),
    )


def predict_image(
    image_path: Path,
    weights_path: Optional[Path] = None,
    imgsz: int = DEFAULT_IMGSZ,
    labels_path: Optional[Path] = None,
    device: Optional[str] = None,
    prefer_tflite: bool = False,
) -> dict[str, Any]:
    """Validate inputs, resolve weights, and return structured classification probabilities."""
    validate_input_image(image_path)
    resolved_weights = resolve_weights_path(weights_path, prefer_tflite=prefer_tflite)

    if resolved_weights.suffix.lower() == ".tflite":
        return predict_with_tflite(
            image_path=image_path,
            weights_path=resolved_weights,
            imgsz=imgsz,
            labels_path=labels_path,
        )
    return predict_with_pt(
        image_path=image_path,
        weights_path=resolved_weights,
        imgsz=imgsz,
        device=device,
    )


def parse_args(argv: Optional[list[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Predict chicken egg candling class and probabilities using .pt or .tflite weights."
    )
    parser.add_argument(
        "image_pos",
        nargs="?",
        type=Path,
        default=None,
        help="Path to the input egg image.",
    )
    parser.add_argument(
        "--image",
        "-i",
        type=Path,
        default=None,
        help="Path to the input egg image (alternative to positional argument).",
    )
    parser.add_argument(
        "--weights",
        "-w",
        type=Path,
        default=None,
        help=(
            f"Path to `.pt`/`.tflite` weights or export directory "
            f"(default: {DEFAULT_WEIGHTS} or {DEFAULT_TFLITE})."
        ),
    )
    parser.add_argument(
        "--labels",
        "-l",
        type=Path,
        default=None,
        help="Optional labels file (labels.txt, training_metadata.json, or data.yaml) for .tflite inference.",
    )
    parser.add_argument(
        "--imgsz",
        type=int,
        default=DEFAULT_IMGSZ,
        help=f"Inference image size (default: {DEFAULT_IMGSZ}).",
    )
    parser.add_argument(
        "--device",
        type=str,
        default=None,
        help="Compute device for PyTorch inference: None (auto), '0', 'cpu', or 'mps'.",
    )
    parser.add_argument(
        "--prefer-tflite",
        action="store_true",
        help="When --weights is a directory (or omitted), prefer best.tflite over best.pt.",
    )
    parser.add_argument(
        "--json",
        action="store_true",
        help="Print prediction result as formatted JSON.",
    )
    return parser.parse_args(argv)


def main(argv: Optional[list[str]] = None) -> int:
    args = parse_args(argv)
    image_path = args.image or args.image_pos

    if image_path is None:
        logger.error("Please provide an image path, e.g.: python scripts/predict.py sample_egg.jpg")
        return 1

    try:
        payload = predict_image(
            image_path=image_path,
            weights_path=args.weights,
            imgsz=args.imgsz,
            labels_path=args.labels,
            device=args.device,
            prefer_tflite=args.prefer_tflite,
        )
    except Exception as exc:
        logger.error("%s", exc)
        return 1

    if args.json:
        print(json.dumps(payload, indent=2, ensure_ascii=False))
        return 0

    print("\n" + "=" * 54)
    print("Egg Candling Prediction Result")
    print("=" * 54)
    print(f"Image           : {payload['image']}")
    print(f"Model Weights   : {payload['weights']}")
    print(f"Backend / Size  : {payload['backend']} ({payload['imgsz']}x{payload['imgsz']})")
    print(f"Predicted Class : {payload['predicted_class']}")
    print(f"Confidence      : {payload['confidence_percent']:.2f}%")
    print("-" * 54)
    print("All class probabilities:")
    for item in payload["all_classes"]:
        bar_len = int(round(item["confidence"] * 25))
        bar = "#" * bar_len + "-" * (25 - bar_len)
        print(f"  {item['class']:<16} {item['confidence'] * 100:6.2f}%  [{bar}]")
    print("=" * 54 + "\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
