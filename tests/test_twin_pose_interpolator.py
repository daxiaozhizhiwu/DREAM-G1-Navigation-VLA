from __future__ import annotations

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from dream.twin.pose_interpolator import (
    MultiObjectPoseInterpolator,
    ObjectPoseInterpolator,
)


def pose(x: float, yaw_deg: float = 0.0) -> np.ndarray:
    value = np.eye(4, dtype=np.float64)
    value[:3, :3] = Rotation.from_euler("z", yaw_deg, degrees=True).as_matrix()
    value[0, 3] = x
    return value


def test_interpolates_translation_and_rotation_without_extrapolating() -> None:
    buffer = ObjectPoseInterpolator(maximum_samples=4)
    buffer.add(pose(0.0, 0.0), receive_time_sec=1.0, source_seq=10)
    buffer.add(pose(1.0, 90.0), receive_time_sec=2.0, source_seq=11)

    midpoint = buffer.sample(1.5)
    assert midpoint is not None
    assert midpoint.mode == "interpolated_between_measurements"
    assert midpoint.alpha == pytest.approx(0.5)
    assert midpoint.matrix[0, 3] == pytest.approx(0.5)
    assert Rotation.from_matrix(midpoint.matrix[:3, :3]).as_euler(
        "zyx", degrees=True
    )[0] == pytest.approx(45.0)

    future = buffer.sample(10.0)
    assert future is not None
    assert future.mode == "hold_latest_measurement"
    np.testing.assert_allclose(future.matrix, pose(1.0, 90.0), atol=1.0e-10)


def test_discontinuity_resets_object_history() -> None:
    buffers = MultiObjectPoseInterpolator(maximum_samples=4)
    buffers.add("can_1", pose(0.0), receive_time_sec=1.0, source_seq=1)
    buffers.add("can_1", pose(1.0), receive_time_sec=2.0, source_seq=2)
    buffers.add(
        "can_1",
        pose(8.0),
        receive_time_sec=3.0,
        source_seq=3,
        discontinuity=True,
    )
    result = buffers.sample("can_1", 2.5)
    assert result is not None
    assert result.mode == "hold_latest_measurement"
    assert result.matrix[0, 3] == pytest.approx(8.0)


def test_rejects_backwards_receive_clock() -> None:
    buffer = ObjectPoseInterpolator()
    buffer.add(pose(0.0), receive_time_sec=2.0, source_seq=2)
    with pytest.raises(ValueError, match="receive time moved backwards"):
        buffer.add(pose(1.0), receive_time_sec=1.0, source_seq=3)

