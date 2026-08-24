import importlib.util
import math
from pathlib import Path

import numpy as np


MODULE_PATH = (
    Path(__file__).resolve().parents[1] / "tools/g1_world_cloud_scan_bridge.py"
)
SPEC = importlib.util.spec_from_file_location("g1_world_cloud_scan_bridge", MODULE_PATH)
MODULE = importlib.util.module_from_spec(SPEC)
assert SPEC.loader is not None
SPEC.loader.exec_module(MODULE)


def test_world_scan_uses_physical_chest_forward_offset():
    # Raw odom +X points east, while physical chest-forward is west (+pi).
    # A world obstacle one metre west must therefore appear at scan angle 0.
    points = np.asarray([
        [-1.0, 0.0, 0.5],
        [0.0, -2.0, 0.5],
        [-0.5, 0.0, 2.0],  # rejected by height
    ])
    ranges = MODULE.world_points_to_scan(
        points,
        (0.0, 0.0, 0.0),
        yaw_offset=math.pi,
        min_height=0.1,
        max_height=1.6,
        range_min=0.2,
        range_max=8.0,
        bins=720,
    )
    forward_bin = 360
    assert np.isclose(ranges[forward_bin], 1.0)
    assert np.count_nonzero(np.isfinite(ranges)) == 2


def test_world_scan_is_translation_invariant():
    local_points = np.asarray([[1.0, 0.0, 0.5], [0.0, 2.0, 0.5]])
    translated_world = local_points.copy()
    translated_world[:, 0] += 4.0
    translated_world[:, 1] -= 3.0
    ranges = MODULE.world_points_to_scan(
        translated_world,
        (4.0, -3.0, 0.0),
        yaw_offset=0.0,
        min_height=0.1,
        max_height=1.6,
        range_min=0.2,
        range_max=8.0,
        bins=720,
    )
    assert np.isclose(ranges[360], 1.0)
    assert np.isclose(ranges[540], 2.0)

