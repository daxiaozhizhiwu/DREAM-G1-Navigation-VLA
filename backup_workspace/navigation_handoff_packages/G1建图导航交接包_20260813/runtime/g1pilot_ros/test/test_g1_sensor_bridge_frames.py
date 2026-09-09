import numpy as np

from g1pilot.navigation.g1_sensor_bridge import rotate_cloud_xy


def test_cloud_axes_are_preserved_when_no_independent_offset_is_needed():
    points = np.asarray([[1.0, 2.0, 0.3], [-2.0, 1.0, 0.4]])
    rotated = rotate_cloud_xy(points, 0.0)
    assert np.allclose(rotated, points)


def test_cloud_rotation_is_independent_and_does_not_change_height():
    points = np.asarray([[1.0, 2.0, 0.3], [-2.0, 1.0, 0.4]])
    rotated = rotate_cloud_xy(points, np.pi)
    assert np.allclose(rotated[:, :2], -points[:, :2], atol=1e-6)
    assert np.allclose(rotated[:, 2], points[:, 2])
