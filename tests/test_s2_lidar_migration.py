from __future__ import annotations

import importlib.util
import subprocess
import unittest
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]


def load(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


DIAGNOSTICS = load("s2_diagnostics", ROOT / "tools" / "s2_lidar_topic_diagnostics.py")
MAPPER = load("s2_mapper", ROOT / "tools" / "s2_registered_cloud_mapper.py")
RVIZ_BRIDGE = load("s2_rviz_bridge", ROOT / "tools" / "s2_lidar_rviz_bridge.py")
CMD_BRIDGE = load("s2_cmd_bridge", ROOT / "tools" / "s2_nav2_cmd_vel_bridge.py")
ROBOT_MODEL = load("s2_robot_model", ROOT / "tools" / "s2_robot_model.py")


class S2LidarMigrationTest(unittest.TestCase):
    def test_topic_categories(self) -> None:
        self.assertEqual(
            DIAGNOSTICS.classify_topic(["sensor_msgs/msg/PointCloud2"]), "pointcloud"
        )
        self.assertEqual(DIAGNOSTICS.classify_topic(["sensor_msgs/msg/Imu"]), "imu")
        self.assertIsNone(DIAGNOSTICS.classify_topic(["std_msgs/msg/String"]))

    def test_accumulator_marks_free_ray_and_occupied_endpoint(self) -> None:
        grid = MAPPER.OccupancyAccumulator(
            resolution=0.1,
            map_size_m=4.0,
            hit_log_odds=1.0,
            miss_log_odds=0.5,
        )
        rays = grid.integrate((0.0, 0.0), np.asarray([[1.0, 0.0]]), 100)
        values = grid.occupancy_values(occupied_threshold=0.8, free_threshold=-0.3)
        self.assertEqual(rays, 1)
        self.assertEqual(int(np.count_nonzero(values == 100)), 1)
        self.assertGreater(int(np.count_nonzero(values == 0)), 1)

    def test_bresenham_includes_both_ends(self) -> None:
        points = MAPPER.bresenham(1, 2, 1, 5)
        self.assertEqual(points[0], (1, 2))
        self.assertEqual(points[-1], (1, 5))

    def test_pointcloud_xyz_supports_structured_mixed_fields(self) -> None:
        import sys
        import types

        structured = np.asarray(
            [(1.0, 2.0, 3.0), (4.0, 5.0, 6.0)],
            dtype=[("x", "<f4"), ("y", "<f4"), ("z", "<f4")],
        )
        module = types.ModuleType("sensor_msgs_py.point_cloud2")
        module.read_points = lambda *args, **kwargs: structured
        package = types.ModuleType("sensor_msgs_py")
        package.point_cloud2 = module
        previous_package = sys.modules.get("sensor_msgs_py")
        previous_module = sys.modules.get("sensor_msgs_py.point_cloud2")
        sys.modules["sensor_msgs_py"] = package
        sys.modules["sensor_msgs_py.point_cloud2"] = module
        try:
            values = MAPPER.pointcloud_xyz(object())
        finally:
            if previous_package is None:
                sys.modules.pop("sensor_msgs_py", None)
            else:
                sys.modules["sensor_msgs_py"] = previous_package
            if previous_module is None:
                sys.modules.pop("sensor_msgs_py.point_cloud2", None)
            else:
                sys.modules["sensor_msgs_py.point_cloud2"] = previous_module
        np.testing.assert_allclose(values, [[1, 2, 3], [4, 5, 6]])

    def test_vendor_orientation_w_yaw_mode(self) -> None:
        class Value:
            pass

        msg = Value()
        msg.pose = Value()
        msg.pose.pose = Value()
        msg.pose.pose.orientation = Value()
        msg.pose.pose.orientation.x = 0.0
        msg.pose.pose.orientation.y = 0.0
        msg.pose.pose.orientation.z = 0.0
        msg.pose.pose.orientation.w = 0.89
        self.assertAlmostEqual(MAPPER.odometry_yaw(msg, "orientation_w"), 0.89)
        self.assertAlmostEqual(MAPPER.odometry_yaw(msg, "auto"), 0.89)

    def test_auto_yaw_keeps_standard_quaternion_support(self) -> None:
        class Value:
            pass

        msg = Value()
        msg.pose = Value()
        msg.pose.pose = Value()
        msg.pose.pose.orientation = Value()
        yaw = 0.6
        msg.pose.pose.orientation.x = 0.0
        msg.pose.pose.orientation.y = 0.0
        msg.pose.pose.orientation.z = np.sin(yaw * 0.5)
        msg.pose.pose.orientation.w = np.cos(yaw * 0.5)
        self.assertAlmostEqual(MAPPER.odometry_yaw(msg, "auto"), yaw)

    def test_rviz_bridge_yaw_quaternion_is_normalized(self) -> None:
        yaw = -1.2
        z, w = RVIZ_BRIDGE.quaternion_from_yaw(yaw)
        self.assertAlmostEqual(z * z + w * w, 1.0)
        recovered = np.arctan2(2.0 * w * z, 1.0 - 2.0 * z * z)
        self.assertAlmostEqual(recovered, yaw)

    def test_rviz_footprint_matches_nav2_dimensions_and_padding(self) -> None:
        vertices = RVIZ_BRIDGE.footprint_vertices(0.86, 0.66, 0.03)
        np.testing.assert_allclose(
            vertices,
            [(0.46, 0.36), (0.46, -0.36), (-0.46, -0.36), (-0.46, 0.36)],
        )

    def test_supplied_s2_urdf_resolves_all_meshes_for_rviz(self) -> None:
        source = Path(
            "/opt/dream-workspace/S2_3DURDF/S2_3DURDF_gazebo_clean.urdf"
        )
        if not source.is_file():
            self.skipTest(f"S2 URDF is not present: {source}")
        description = ROBOT_MODEL.load_rviz_robot_description(source)
        self.assertIn('<link name="base_link">', description)
        self.assertIn("file:///opt/dream-workspace/S2_3DURDF/meshes/YD_link.STL", description)
        self.assertNotIn("package://fqplanner_gazebo_nav", description)
        self.assertNotIn("<gazebo", description)
        self.assertNotIn("<ros2_control", description)

    def test_launcher_uses_real_s2_topics_and_vendor_yaw(self) -> None:
        script = (ROOT / "tools" / "s2_lidar_mapping.sh").read_text(encoding="utf-8")
        self.assertIn("/driver/lidar/point_cloud/Data", script)
        self.assertIn("/controller/odom", script)
        self.assertIn(
            '--odom-yaw-mode "${S2_ODOM_YAW_MODE:-orientation_w}"', script
        )
        self.assertIn('--map-frame "${S2_MAP_FRAME:-odom}"', script)
        subprocess.run(["bash", "-n", str(ROOT / "tools" / "s2_lidar_mapping.sh")], check=True)

    def test_cloud_points_use_timestamp_matched_pose_transform(self) -> None:
        points = np.asarray([[1.0, 0.0, 0.5], [0.0, 1.0, 0.7]], dtype=np.float32)
        transformed = MAPPER.transform_base_points(
            points, [2.0, 3.0, np.pi / 2.0]
        )
        np.testing.assert_allclose(
            transformed,
            [[2.0, 4.0, 0.5], [1.0, 3.0, 0.7]],
            atol=1.0e-6,
        )

    def test_nav2_command_clamp_rejects_invalid_and_limits_speed(self) -> None:
        self.assertEqual(CMD_BRIDGE.clamp(float("nan"), 0.25), 0.0)
        self.assertEqual(CMD_BRIDGE.clamp(float("inf"), 0.25), 0.0)
        self.assertEqual(CMD_BRIDGE.clamp(0.8, 0.25), 0.25)
        self.assertEqual(CMD_BRIDGE.clamp(-0.8, 0.25), -0.25)
        self.assertEqual(CMD_BRIDGE.clamp(0.12, 0.25), 0.12)

    def test_nav2_launcher_enables_limited_vendor_motion_by_default(self) -> None:
        launcher = (ROOT / "tools" / "s2_nav2_navigation.launch.py").read_text(
            encoding="utf-8"
        )
        wrapper = (ROOT / "tools" / "s2_nav2_navigation.sh").read_text(
            encoding="utf-8"
        )
        params = (ROOT / "configs" / "navigation" / "s2_nav2_params.yaml").read_text(
            encoding="utf-8"
        )
        self.assertIn('DeclareLaunchArgument("enable_motion", default_value="true")', launcher)
        self.assertIn('MOTION="${S2_NAV2_ENABLE_MOTION:-true}"', wrapper)
        self.assertIn('"vendor_websocket"', launcher)
        self.assertIn('default_value="0.12"', launcher)
        self.assertIn('default_value="0.30"', launcher)
        bridge = (ROOT / "tools" / "s2_nav2_cmd_vel_bridge.py").read_text(
            encoding="utf-8"
        )
        self.assertIn('"StopParking"', bridge)
        self.assertIn('"StartParking"', bridge)
        self.assertIn("topic: /s2_lidar_slam/point_cloud", params)
        self.assertIn("map_topic: /s2_lidar_slam/map", params)

    def test_rviz_and_nav2_launch_publish_the_real_robot_model(self) -> None:
        rviz = (ROOT / "configs" / "rviz" / "s2_lidar_mapping.rviz").read_text(
            encoding="utf-8"
        )
        launcher = (ROOT / "tools" / "s2_nav2_navigation.launch.py").read_text(
            encoding="utf-8"
        )
        wrapper = (ROOT / "tools" / "s2_lidar_rviz.sh").read_text(
            encoding="utf-8"
        )
        self.assertIn("rviz_default_plugins/RobotModel", rviz)
        self.assertIn("/s2_lidar_slam/configured_footprint", rviz)
        self.assertIn("robot_state_publisher", launcher)
        self.assertIn("s2_robot_model.launch.py", wrapper)
        subprocess.run(
            ["bash", "-n", str(ROOT / "tools" / "s2_lidar_rviz.sh")],
            check=True,
        )


if __name__ == "__main__":
    unittest.main()
