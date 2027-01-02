"""Unit tests for export/verification and inference utilities."""

from __future__ import annotations

import json
import sys
import tempfile
import types
import unittest
from pathlib import Path
from unittest import mock

import numpy as np
from PIL import Image

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from scripts import export_and_verify, predict  # noqa: E402


def _make_fake_tflite_modules(
    in_shape: list[int],
    out_probs: list[float],
    in_dtype: str = "float32",
    out_dtype: str = "float32",
):
    """Build lightweight fake `ai_edge_litert` modules for offline unit tests."""
    out_arr = np.asarray([out_probs], dtype=out_dtype)

    class FakeInterpreter:
        def __init__(self, model_path: str) -> None:
            self.model_path = model_path
            self.last_input = None

        def allocate_tensors(self) -> None:
            pass

        def get_input_details(self):
            return [
                {
                    "index": 0,
                    "shape": np.asarray(in_shape, dtype=np.int32),
                    "dtype": np.dtype(in_dtype).type,
                    "quantization": (0.0, 0),
                }
            ]

        def get_output_details(self):
            return [
                {
                    "index": 1,
                    "shape": np.asarray(list(out_arr.shape), dtype=np.int32),
                    "dtype": np.dtype(out_dtype).type,
                    "quantization": (0.0, 0),
                }
            ]

        def set_tensor(self, idx: int, value: np.ndarray) -> None:
            self.last_input = value

        def invoke(self) -> None:
            pass

        def get_tensor(self, idx: int) -> np.ndarray:
            return out_arr

    mod_pkg = types.ModuleType("ai_edge_litert")
    mod_interp = types.ModuleType("ai_edge_litert.interpreter")
    mod_interp.Interpreter = FakeInterpreter
    return {
        "ai_edge_litert": mod_pkg,
        "ai_edge_litert.interpreter": mod_interp,
    }


class TestExportAndVerify(unittest.TestCase):
    def test_locate_tflite_handles_float32_and_float16_safely(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            saved_dir = root / "best_saved_model"
            saved_dir.mkdir(parents=True)
            fp32 = saved_dir / "best_float32.tflite"
            fp16 = saved_dir / "best_float16.tflite"
            fp32.write_bytes(b"fp32")
            fp16.write_bytes(b"fp16")

            found_32 = export_and_verify.locate_tflite_artifact([root], precision="float32")
            found_16 = export_and_verify.locate_tflite_artifact([root], precision="float16")
            self.assertEqual(found_32, fp32)
            self.assertEqual(found_16, fp16)

    def test_safe_copy_same_path_does_not_raise(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "best.tflite"
            p.write_bytes(b"abc")
            self.assertTrue(export_and_verify.safe_copy_file(p, p))
            self.assertEqual(p.read_bytes(), b"abc")

    def test_verify_tflite_passes_nchw_and_nhwc_and_fails_wrong_size(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tflite_path = Path(tmp) / "best.tflite"
            tflite_path.write_bytes(b"TFL3" + b"\x00" * 64)

            with mock.patch.dict(
                sys.modules,
                _make_fake_tflite_modules([1, 3, 320, 320], [0.8, 0.1, 0.05, 0.05]),
            ):
                rep_nchw = export_and_verify.verify_tflite_model(
                    tflite_path, expected_imgsz=320, expected_num_classes=4, expected_layout="auto"
                )
            self.assertTrue(rep_nchw["verified"])
            self.assertEqual(rep_nchw["detected_layout"], "nchw")

            with mock.patch.dict(
                sys.modules,
                _make_fake_tflite_modules([1, 320, 320, 3], [0.7, 0.2, 0.1]),
            ):
                rep_nhwc = export_and_verify.verify_tflite_model(
                    tflite_path, expected_imgsz=320, expected_num_classes=3, expected_layout="auto"
                )
            self.assertTrue(rep_nhwc["verified"])
            self.assertEqual(rep_nhwc["detected_layout"], "nhwc")

            with mock.patch.dict(
                sys.modules,
                _make_fake_tflite_modules([1, 3, 224, 224], [0.7, 0.2, 0.1]),
            ):
                rep_bad = export_and_verify.verify_tflite_model(
                    tflite_path, expected_imgsz=320, expected_num_classes=3, expected_layout="nchw"
                )
            self.assertFalse(rep_bad["verified"])
            self.assertIn("input shape", rep_bad["error"])

    def test_ensure_confusion_matrix_handles_missing_data_without_runtime_error(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            out_dir = Path(tmp) / "export"
            out_dir.mkdir()
            cm_rep = export_and_verify.ensure_confusion_matrix(
                weights_path=None,
                output_dir=out_dir,
                data_dir=None,
                imgsz=320,
            )
            self.assertFalse(cm_rep["found"])
            self.assertIn("Skipped", cm_rep["note"])

            # Existing plot in a search directory is copied safely
            src_dir = Path(tmp) / "run_dir"
            src_dir.mkdir()
            (src_dir / "confusion_matrix_normalized.png").write_bytes(b"pngdata")
            cm_rep2 = export_and_verify.ensure_confusion_matrix(
                weights_path=None,
                output_dir=out_dir,
                data_dir=None,
                imgsz=320,
                search_dirs=[src_dir],
            )
            self.assertTrue(cm_rep2["found"])
            self.assertTrue((out_dir / "confusion_matrix_normalized.png").is_file())

    def test_dry_run_cli_succeeds(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            export_dir = Path(tmp) / "export"
            export_dir.mkdir()
            (export_dir / "best.pt").write_bytes(b"pt")
            (export_dir / "best_float32.tflite").write_bytes(b"tflite")
            (export_dir / "training_metadata.json").write_text(
                json.dumps({"classes": ["alive", "dead", "infertile", "not_egg"]}),
                encoding="utf-8",
            )
            rc = export_and_verify.main(["--export-dir", str(export_dir), "--dry-run"])
            self.assertEqual(rc, 0)


class TestPredict(unittest.TestCase):
    def test_defaults_imgsz_320(self) -> None:
        args = predict.parse_args(["egg.jpg"])
        self.assertEqual(args.imgsz, 320)

    def test_preprocess_image_nchw_and_nhwc(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            img_path = Path(tmp) / "egg.jpg"
            Image.new("RGB", (400, 300), color=(128, 64, 32)).save(img_path)

            nchw = predict.preprocess_image_for_tflite(img_path, [1, 3, 320, 320], np.float32)
            nhwc = predict.preprocess_image_for_tflite(img_path, [1, 320, 320, 3], np.float32)
            self.assertEqual(nchw.shape, (1, 3, 320, 320))
            self.assertEqual(nhwc.shape, (1, 320, 320, 3))
            self.assertEqual(nchw.dtype, np.float32)
            self.assertGreaterEqual(float(nchw.min()), 0.0)
            self.assertLessEqual(float(nchw.max()), 1.0)

    def test_normalize_probabilities_avoids_double_softmax(self) -> None:
        already_probs = np.array([0.85, 0.10, 0.05], dtype=np.float32)
        out = predict.normalize_probabilities(already_probs)
        self.assertAlmostEqual(float(out[0]), 0.85, places=4)

        logits = np.array([2.0, 0.0, -1.0], dtype=np.float32)
        out_logits = predict.normalize_probabilities(logits)
        self.assertAlmostEqual(float(np.sum(out_logits)), 1.0, places=5)
        self.assertGreater(float(out_logits[0]), float(out_logits[1]))

    def test_missing_model_and_missing_labels_raise_clear_errors(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            img_path = root / "egg.jpg"
            Image.new("RGB", (64, 64), color=(200, 100, 50)).save(img_path)

            with self.assertRaises(FileNotFoundError):
                predict.predict_image(img_path, weights_path=root / "does_not_exist.pt")

            tflite_only = root / "best.tflite"
            tflite_only.write_bytes(b"TFL3")
            with self.assertRaises(FileNotFoundError) as ctx:
                predict.resolve_tflite_labels(tflite_only)
            self.assertIn("labels.txt", str(ctx.exception))

    def test_predict_tflite_end_to_end_from_export_dir(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            export_dir = root / "yolo11m_cls_320_export"
            export_dir.mkdir()
            (export_dir / "best_float32.tflite").write_bytes(b"TFL3")
            (export_dir / "training_metadata.json").write_text(
                json.dumps({"classes": ["alive", "dead", "infertile", "not_egg"]}),
                encoding="utf-8",
            )
            img_path = root / "sample.jpg"
            Image.new("RGB", (360, 360), color=(210, 80, 40)).save(img_path)

            with mock.patch.dict(
                sys.modules,
                _make_fake_tflite_modules([1, 3, 320, 320], [0.05, 0.88, 0.05, 0.02]),
            ):
                payload = predict.predict_image(
                    image_path=img_path,
                    weights_path=export_dir,
                    imgsz=320,
                    prefer_tflite=True,
                )

            self.assertEqual(payload["predicted_class"], "dead")
            self.assertAlmostEqual(payload["confidence"], 0.88, places=4)
            self.assertEqual(payload["imgsz"], 320)
            self.assertEqual(len(payload["all_classes"]), 4)
            self.assertIn("dead", payload["probabilities"])


if __name__ == "__main__":
    unittest.main()
