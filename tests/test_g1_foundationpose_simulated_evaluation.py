from __future__ import annotations

import importlib.util
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation


ROOT = Path(__file__).resolve().parents[1]
SPEC = importlib.util.spec_from_file_location(
    "evaluate_g1_foundationpose_simulated_run",
    ROOT / "tools/evaluate_g1_foundationpose_simulated_run.py",
)
assert SPEC is not None and SPEC.loader is not None
MODULE = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(MODULE)


def test_pose_metrics_keep_raw_rotation_separate_from_symmetric_adds() -> None:
    angles = np.linspace(0.0, 2.0 * np.pi, 64, endpoint=False)
    vertices = np.column_stack(
        [0.029 * np.cos(angles), 0.029 * np.sin(angles), np.zeros_like(angles)]
    )
    actual = np.eye(4)
    predicted = np.eye(4)
    predicted[:3, :3] = Rotation.from_euler("z", 90.0, degrees=True).as_matrix()
    metrics = MODULE.pose_metrics(predicted, actual, vertices)
    assert abs(metrics["rotation_error_deg_raw"] - 90.0) < 1.0e-8
    assert metrics["add_m"] > 0.03
    assert metrics["adds_m_axial_symmetry"] < 1.0e-8


def test_distribution_is_explicit_for_empty_and_measured_values() -> None:
    assert MODULE.distribution([])["median"] is None
    measured = MODULE.distribution([1.0, 2.0, 3.0])
    assert measured["count"] == 3
    assert measured["median"] == 2.0
    assert measured["max"] == 3.0
