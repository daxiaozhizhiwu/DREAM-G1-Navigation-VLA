import math
import time

import pytest
import rclpy
from nav_msgs.msg import OccupancyGrid, Odometry
from std_msgs.msg import Bool, String

from g1pilot.operator_console import (
    OperatorNode,
    canvas_to_world,
    occupancy_world_bounds,
    occupied_world_points,
    world_to_canvas,
    zoom_projection_at_pointer,
)


class RecordingPublisher:
    def __init__(self):
        self.messages = []

    def publish(self, message):
        self.messages.append(message)


def test_occupied_cells_are_transformed_to_map_coordinates():
    points = occupied_world_points(
        [0, 100, -1, 100],
        width=2,
        height=2,
        resolution=1.0,
        origin_x=10.0,
        origin_y=20.0,
        origin_yaw=math.pi / 2.0,
    )
    assert points == pytest.approx([(9.5, 21.5), (8.5, 21.5)])


def test_obstacle_display_is_bounded_and_unknown_is_not_an_obstacle():
    points = occupied_world_points(
        [100, -1, 100, 100, 0, 100],
        width=3,
        height=2,
        resolution=0.1,
        origin_x=0.0,
        origin_y=0.0,
        maximum_points=2,
    )
    assert len(points) == 2


def test_rotated_grid_world_bounds_are_axis_aligned():
    bounds = occupancy_world_bounds(
        width=2,
        height=1,
        resolution=1.0,
        origin_x=3.0,
        origin_y=4.0,
        origin_yaw=math.pi / 2.0,
    )
    assert bounds == pytest.approx((2.0, 4.0, 3.0, 6.0))


def test_zoom_projection_keeps_pointed_world_position_fixed():
    new_cx, new_cy, new_scale = zoom_projection_at_pointer(
        (0.0, 0.0, 10.0, 100.0, 100.0),
        pointer_x=75.0,
        pointer_y=25.0,
        factor=2.0,
    )
    assert (new_cx, new_cy, new_scale) == pytest.approx((1.25, 1.25, 20.0))
    pointed_x = new_cx + (75.0 - 50.0) / new_scale
    pointed_y = new_cy - (25.0 - 50.0) / new_scale
    assert (pointed_x, pointed_y) == pytest.approx((2.5, 2.5))


def test_zoom_projection_rejects_non_positive_scale_or_factor():
    with pytest.raises(ValueError):
        zoom_projection_at_pointer(
            (0.0, 0.0, 0.0, 100.0, 100.0),
            pointer_x=50.0,
            pointer_y=50.0,
            factor=2.0,
        )
    with pytest.raises(ValueError):
        zoom_projection_at_pointer(
            (0.0, 0.0, 10.0, 100.0, 100.0),
            pointer_x=50.0,
            pointer_y=50.0,
            factor=0.0,
        )


@pytest.mark.parametrize("scale", [0.5, 1.0, 12.5, 200.0, 1000.0])
@pytest.mark.parametrize(
    "world_point",
    [(-12.25, 8.75), (0.0, 0.0), (3.14159, -2.71828), (100.0, 50.0)],
)
def test_canvas_world_round_trip_is_exact_at_all_zoom_levels(
    scale, world_point
):
    projection = (2.3, -4.7, scale, 1180.0, 760.0)
    canvas_point = world_to_canvas(projection, *world_point)
    restored = canvas_to_world(projection, *canvas_point)
    assert restored == pytest.approx(world_point, abs=1e-12)


def test_goal_completion_keeps_operator_motion_unlocked():
    rclpy.init()
    node = OperatorNode("real")
    try:
        node.estop = False
        node.armed = True
        node._on_goal_reached(Bool(data=True))
        assert node.armed
        assert not node.estop
        assert node.state.goal_reached
    finally:
        node.destroy_node()
        rclpy.shutdown()


def test_navigation_state_is_available_to_operator():
    rclpy.init()
    node = OperatorNode("real")
    try:
        node._on_navigation_state(String(data="FORWARD_SLOW_CAUTION"))
        state, _estop, _armed, _events = node.snapshot()
        assert state.navigation_state == "FORWARD_SLOW_CAUTION"
    finally:
        node.destroy_node()
        rclpy.shutdown()


def test_position_only_goal_event_does_not_claim_yaw_alignment():
    rclpy.init()
    node = OperatorNode("real")
    try:
        text = node._goal_event_text(1.0, 2.0, 90.0, align_yaw=False)
        assert "不做最终 Yaw 调整" in text
        assert "yaw=90.0" not in text
    finally:
        node.destroy_node()
        rclpy.shutdown()


def test_position_only_goal_publishes_zero_quaternion():
    rclpy.init()
    node = OperatorNode("real")
    try:
        node.estop = False
        node.armed = True
        with node.lock:
            node.state.odom_time = time.monotonic()
            node.state.map_time = time.monotonic()
        recorder = RecordingPublisher()
        node.goal_pub = recorder

        ok, _text = node.send_goal(1.0, 2.0, 90.0, align_yaw=False)

        assert ok
        orientation = recorder.messages[-1].pose.orientation
        assert (
            orientation.x,
            orientation.y,
            orientation.z,
            orientation.w,
        ) == (0.0, 0.0, 0.0, 0.0)
    finally:
        node.destroy_node()
        rclpy.shutdown()


def test_operator_can_freeze_edit_save_and_realign_map(tmp_path):
    rclpy.init()
    node = OperatorNode("real")
    try:
        message = OccupancyGrid()
        message.header.frame_id = "map"
        message.info.width = 3
        message.info.height = 3
        message.info.resolution = 1.0
        message.info.origin.orientation.w = 1.0
        message.data = [0, 0, 0, 0, 100, 0, 0, 0, -1]
        node._on_map(message)
        with node.lock:
            node.state.odom = (1.5, 1.5, 0.0)

        assert node.freeze_current_map()[0]
        assert node.begin_map_stroke()[0]
        node.paint_map(1.5, 1.5, 0.2, occupied=False)
        assert node.end_map_stroke()[0]
        assert node._active_map.data[4] == 0

        output = tmp_path / "operator_clean.yaml"
        assert node.save_active_map(output)[0]
        with node.lock:
            node.state.odom = (10.0, -2.0, math.pi / 2.0)
        assert node.load_and_align_map(output)[0]
        assert node.state.map_mode == "aligned"
        assert node._active_map.origin_x == pytest.approx(11.5)
        assert node._active_map.origin_y == pytest.approx(-3.5)
    finally:
        node.destroy_node()
        rclpy.shutdown()


def test_same_console_loads_fixed_map_without_moving_its_origin(tmp_path):
    rclpy.init()
    node = OperatorNode(
        "real",
        active_map_topic="/g1pilot/operator_navigation_map",
        goal_topic="/g1pilot/operator_goal",
        extended_localization=True,
        localization_confidence_topic="/localization/confidence",
    )
    try:
        message = OccupancyGrid()
        message.header.frame_id = "map"
        message.info.width = 3
        message.info.height = 3
        message.info.resolution = 0.5
        message.info.origin.position.x = -4.0
        message.info.origin.position.y = 7.0
        message.info.origin.orientation.z = math.sin(0.2)
        message.info.origin.orientation.w = math.cos(0.2)
        message.data = [0, 0, 0, 0, 100, 0, 0, 0, -1]
        node._on_map(message)
        with node.lock:
            node.state.odom = (100.0, -50.0, math.pi)

        assert node.freeze_current_map()[0]
        saved = tmp_path / "fixed_world.yaml"
        assert node.save_active_map(saved)[0]

        map_recorder = RecordingPublisher()
        mode_recorder = RecordingPublisher()
        id_recorder = RecordingPublisher()
        node.map_pub = map_recorder
        node.localization_mode_pub = mode_recorder
        node.localization_map_id_pub = id_recorder

        ok, text = node.load_fixed_map(saved)

        assert ok, text
        assert node._active_map.origin_x == pytest.approx(-4.0)
        assert node._active_map.origin_y == pytest.approx(7.0)
        assert node._active_map.origin_yaw == pytest.approx(0.4)
        assert node.state.map_mode == "fixed_relocalization"
        assert mode_recorder.messages[-1].data == "fixed_relocalization"
        assert id_recorder.messages[-1].data.startswith("fixed_world-")
        assert map_recorder.messages[-1].info.origin.position.x == pytest.approx(
            -4.0)
    finally:
        node.destroy_node()
        rclpy.shutdown()


def test_extended_console_requires_selected_localization_to_be_valid():
    rclpy.init()
    node = OperatorNode("real", extended_localization=True)
    try:
        with node.lock:
            node.state.odom_time = time.monotonic()
            node.state.map_time = time.monotonic()
            node.state.localization_status_time = time.monotonic()
            node.state.localization_valid = False
            node.state.localization_reason = "等待固定地图重定位"
        ready, reason = node.telemetry_ready()
        assert not ready
        assert reason == "等待固定地图重定位"

        with node.lock:
            node.state.localization_valid = True
        assert node.telemetry_ready() == (True, "READY")
    finally:
        node.destroy_node()
        rclpy.shutdown()


def test_extended_anchor_alignment_uses_session_not_global_pose(tmp_path):
    rclpy.init()
    node = OperatorNode("real", extended_localization=True)
    try:
        message = OccupancyGrid()
        message.header.frame_id = "map"
        message.info.width = 3
        message.info.height = 3
        message.info.resolution = 1.0
        message.info.origin.orientation.w = 1.0
        message.data = [0] * 9
        node._on_map(message)
        with node.lock:
            node.state.odom = (1.0, 1.0, 0.0)
        assert node.freeze_current_map()[0]
        saved = tmp_path / "anchor_source.yaml"
        assert node.save_active_map(saved)[0]

        # The currently selected unified pose may belong to a fixed map, but
        # manual anchor alignment must use this startup's session odometry.
        with node.lock:
            node.state.odom = (100.0, 100.0, 0.0)
        session = Odometry()
        session.pose.pose.position.x = 10.0
        session.pose.pose.position.y = -2.0
        session.pose.pose.orientation.z = math.sin(math.pi / 4.0)
        session.pose.pose.orientation.w = math.cos(math.pi / 4.0)
        node._on_session_odom(session)

        assert node.load_and_align_map(saved)[0]
        assert node._active_map.origin_x == pytest.approx(11.0)
        assert node._active_map.origin_y == pytest.approx(-3.0)
        assert node._active_map.origin_yaw == pytest.approx(math.pi / 2.0)
    finally:
        node.destroy_node()
        rclpy.shutdown()
