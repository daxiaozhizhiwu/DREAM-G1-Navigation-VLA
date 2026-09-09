import math
import unittest

from g1pilot.navigation.frame_utils import (
    quaternion_orientation_is_set,
    resolve_output_frame,
    rotate_planar_xy,
    transform_planar_pose,
    wrap_angle,
    yaw_from_quaternion,
)


def test_zero_quaternion_marks_position_only_goal():
    assert not quaternion_orientation_is_set(0.0, 0.0, 0.0, 0.0)
    assert quaternion_orientation_is_set(0.0, 0.0, 0.0, 1.0)
    assert not quaternion_orientation_is_set(0.0, 0.0, float("nan"), 1.0)


class FrameUtilsTest(unittest.TestCase):
    def test_transform_planar_pose(self):
        x, y, yaw = transform_planar_pose(
            1.0, 0.0, 0.2, 2.0, 3.0, math.pi / 2.0)
        self.assertAlmostEqual(x, 2.0)
        self.assertAlmostEqual(y, 4.0)
        self.assertAlmostEqual(yaw, math.pi / 2.0 + 0.2)

    def test_yaw_from_quaternion(self):
        yaw = -0.8
        measured = yaw_from_quaternion(
            0.0, 0.0, math.sin(yaw / 2.0), math.cos(yaw / 2.0))
        self.assertAlmostEqual(measured, yaw)

    def test_wrap_angle(self):
        self.assertAlmostEqual(wrap_angle(2.0 * math.pi + 0.4), 0.4)

    def test_empty_output_frame_preserves_map_localization(self):
        self.assertEqual(resolve_output_frame('', 'map'), 'map')

    def test_explicit_output_frame_is_used(self):
        self.assertEqual(resolve_output_frame('odom', 'map'), 'odom')

    def test_pi_body_offset_reverses_planar_axes(self):
        x, y = rotate_planar_xy(1.25, -0.5, math.pi)
        self.assertAlmostEqual(x, -1.25)
        self.assertAlmostEqual(y, 0.5)

    def test_pose_yaw_plus_pi_matches_reversed_forward_axis(self):
        corrected = wrap_angle(math.radians(-7.4) + math.pi)
        self.assertAlmostEqual(corrected, math.radians(172.6))


if __name__ == '__main__':
    unittest.main()
