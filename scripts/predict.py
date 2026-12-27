#!/usr/bin/env python3
"""Run Egg Candling classification inference on a single image.

Usage:
    python scripts/predict.py path/to/egg.jpg
    python scripts/predict.py --image path/to/egg.jpg --weights weights/best.pt
    python scripts/predict.py path/to/egg.jpg --json
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path
from typing import Optional

from PIL import Image, UnidentifiedImageError

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)-8s | %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger("predict")

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_WEIGHTS = PROJECT_ROOT / "weights" / "best.pt"


def resolve_weights_path(requested: Optional[Path]) -> Path:
    """Locate trained weights from `--weights`, `weights/best.pt`, or latest run."""
    if requested is not None:
        if requested.is_file():
            return requested
        raise FileNotFoundError(f"Model weights not found at: {requested}")

    if DEFAULT_WEIGHTS.is_file():
        return DEFAULT_WEIGHTS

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
        f"No trained weights found at {DEFAULT_WEIGHTS} or under {runs_dir}.\n"
        "Train the model first (`python scripts/train.py`) or specify `--weights /path/to/best.pt`."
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


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Predict chicken egg candling class and confidence for a single image."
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
        help=f"Path to trained YOLO-cls weights (default: {DEFAULT_WEIGHTS}).",
    )
    parser.add_argument(
        "--imgsz",
        type=int,
        default=224,
        help="Inference image size (default: 224).",
    )
    parser.add_argument(
        "--device",
        type=str,
        default=None,
        help="Compute device: None (auto), '0', 'cpu', or 'mps'.",
    )
    parser.add_argument(
        "--json",
        action="store_true",
        help="Print prediction result as formatted JSON.",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    image_path = args.image or args.image_pos

    if image_path is None:
        logger.error("Please provide an image path, e.g.: python scripts/predict.py sample_egg.jpg")
        return 1

    try:
        validate_input_image(image_path)
        weights_path = resolve_weights_path(args.weights)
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

    model = YOLO(str(weights_path))
    predict_kwargs = {"imgsz": args.imgsz, "verbose": False}
    if args.device is not None:
        predict_kwargs["device"] = args.device

    results = model.predict(source=str(image_path), **predict_kwargs)
    if not results or results[0].probs is None:
        logger.error("Model did not return classification probabilities. Ensure weights are a YOLO-cls model.")
        return 1

    result = results[0]
    probs = result.probs
    names = result.names

    top1_idx = int(probs.top1)
    top1_class = str(names[top1_idx])
    top1_conf = float(probs.top1conf)

    # Build full sorted probability distribution across all classes
    prob_tensor = probs.data.tolist()
    all_scores = sorted(
        [
            {"class": str(names[idx]), "confidence": round(float(score), 6)}
            for idx, score in enumerate(prob_tensor)
        ],
        key=lambda item: item["confidence"],
        reverse=True,
    )

    payload = {
        "image": str(image_path),
        "weights": str(weights_path),
        "predicted_class": top1_class,
        "confidence": round(top1_conf, 6),
        "confidence_percent": round(top1_conf * 100.0, 2),
        "all_classes": all_scores,
    }

    if args.json:
        print(json.dumps(payload, indent=2, ensure_ascii=False))
        return 0

    print("\n" + "=" * 50)
    print("Egg Candling Prediction Result")
    print("=" * 50)
    print(f"Image           : {image_path}")
    print(f"Model Weights   : {weights_path}")
    print(f"Predicted Class : {top1_class}")
    print(f"Confidence      : {top1_conf * 100:.2f}%")
    print("-" * 50)
    print("All class probabilities:")
    for item in all_scores:
        bar_len = int(round(item["confidence"] * 25))
        bar = "#" * bar_len + "-" * (25 - bar_len)
        print(f"  {item['class']:<16} {item['confidence'] * 100:6.2f}%  [{bar}]")
    print("=" * 50 + "\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
