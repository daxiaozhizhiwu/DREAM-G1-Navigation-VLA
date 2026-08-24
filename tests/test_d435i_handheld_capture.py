from __future__ import annotations

import importlib.util
import sys
import tempfile
import unittest
from pathlib import Path

import cv2
import numpy as np


ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "tools/capture_d435i_handheld_dataset.py"
SPEC = importlib.util.spec_from_file_location("capture_d435i_handheld_dataset", SCRIPT)
assert SPEC is not None and SPEC.loader is not None
MODULE = importlib.util.module_from_spec(SPEC)
sys.modules[SPEC.name] = MODULE
SPEC.loader.exec_module(MODULE)


class D435iHandheldCaptureTest(unittest.TestCase):
    def test_quality_rejects_blur_and_missing_depth(self) -> None:
        color = np.full((120, 160, 3), 127, dtype=np.uint8)
        depth = np.zeros((120, 160), dtype=np.uint16)
        quality = MODULE.evaluate_quality(
            color,
            depth,
            0.001,
            min_depth_m=0.25,
            max_depth_m=5.0,
            min_blur_score=80.0,
            min_valid_depth_ratio=0.15,
            max_clipped_ratio=0.20,
        )
        self.assertFalse(quality.accepted)
        self.assertIn("blur", quality.rejection_reasons)
        self.assertIn("low_depth_coverage", quality.rejection_reasons)

    def test_quality_accepts_sharp_rgbd_frame(self) -> None:
        checker = (np.indices((120, 160)).sum(axis=0) % 2 * 255).astype(np.uint8)
        color = cv2.cvtColor(checker, cv2.COLOR_GRAY2BGR)
        depth = np.full((120, 160), 1500, dtype=np.uint16)
        quality = MODULE.evaluate_quality(
            color,
            depth,
            0.001,
            min_depth_m=0.25,
            max_depth_m=5.0,
            min_blur_score=80.0,
            min_valid_depth_ratio=0.15,
            max_clipped_ratio=1.0,
        )
        self.assertTrue(quality.accepted)
        self.assertAlmostEqual(quality.valid_depth_ratio, 1.0)
        self.assertAlmostEqual(quality.median_depth_m, 1.5, places=5)

    def test_atomic_json_replaces_complete_file(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            output = Path(temporary) / "manifest.json"
            MODULE.atomic_write_json(output, {"captures": [1, 2, 3]})
            self.assertEqual(output.read_text(encoding="utf-8"), '{\n  "captures": [\n    1,\n    2,\n    3\n  ]\n}\n')
            self.assertFalse((output.parent / ".manifest.json.tmp").exists())


if __name__ == "__main__":
    unittest.main()
