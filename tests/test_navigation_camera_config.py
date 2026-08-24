from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import numpy as np


ROOT = Path(__file__).resolve().parents[1]
SPEC = importlib.util.spec_from_file_location(
    "derive_g1_navigation_camera_config",
    ROOT / "tools" / "derive_g1_navigation_camera_config.py",
)
MODULE = importlib.util.module_from_spec(SPEC)
assert SPEC is not None and SPEC.loader is not None
sys.modules[SPEC.name] = MODULE
SPEC.loader.exec_module(MODULE)


def test_navigation_camera_adapter_rotates_calibration_base_by_pi() -> None:
    source = np.asarray(
        [
            [-0.096, -0.766, -0.635, -0.192],
            [0.995, 0.060, -0.078, 0.065],
            [-0.022, -0.640, -0.768, 1.262],
            [0.0, 0.0, 0.0, 1.0],
        ],
        dtype=np.float64,
    )

    result = MODULE.derive_navigation_base_to_camera(source, 180.0)

    np.testing.assert_allclose(result[:2, 3], [0.192, -0.065], atol=1.0e-9)
    np.testing.assert_allclose(result[:2, 2], [0.635, 0.078], atol=1.0e-9)
    np.testing.assert_allclose(result[2], source[2], atol=1.0e-9)
