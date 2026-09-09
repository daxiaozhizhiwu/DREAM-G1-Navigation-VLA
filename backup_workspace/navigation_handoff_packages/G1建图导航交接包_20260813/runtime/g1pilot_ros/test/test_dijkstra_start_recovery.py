import math
from types import SimpleNamespace

import pytest
from nav_msgs.msg import OccupancyGrid
from rclpy.clock import Clock

from g1pilot.navigation.dijkstra_planner import (
    DijkstraPlanner,
    _astar_grid_heuristic,
    _clearance_field_cells,
    _nearest_inflation_exit,
    _oriented_grid_to_world,
    _trim_polyline_prefix,
    _world_to_oriented_grid,
)


class RecordingPublisher:
    def __init__(self):
        self.messages = []

    def publish(self, message):
        self.messages.append(message)


def make_map(stamp_second=1, occupied_index=None):
    message = OccupancyGrid()
    message.header.frame_id = "map"
    message.header.stamp.sec = stamp_second
    message.info.resolution = 0.10
    message.info.width = 4
    message.info.height = 3
    message.info.origin.orientation.w = 1.0
    message.data = [0] * 12
    if occupied_index is not None:
        message.data[occupied_index] = 100
    return message


def make_map_receiver():
    planner = object.__new__(DijkstraPlanner)
    planner.map = None
    planner.map_frame = "map"
    planner.res = planner.ox = planner.oy = planner.origin_yaw = 0.0
    planner.w = planner.h = 0
    planner.occ = []
    planner.occ_inf = []
    planner.map_dirty = False
    planner.pub_inflated = RecordingPublisher()
    planner.get_parameter = lambda name: SimpleNamespace(
        value={
            "inflation_radius_m": 0.0,
            "occ_threshold": 50,
            "allow_unknown": False,
        }[name]
    )
    return planner


def test_identical_republished_map_does_not_dirty_active_route():
    planner = make_map_receiver()
    planner.cb_map(make_map(stamp_second=1))
    assert planner.map_dirty
    assert len(planner.pub_inflated.messages) == 1

    planner.map_dirty = False
    planner.cb_map(make_map(stamp_second=2))

    assert not planner.map_dirty
    assert len(planner.pub_inflated.messages) == 1


def test_changed_map_still_requests_replan():
    planner = make_map_receiver()
    planner.cb_map(make_map(stamp_second=1))
    planner.map_dirty = False

    planner.cb_map(make_map(stamp_second=2, occupied_index=5))

    assert planner.map_dirty
    assert len(planner.pub_inflated.messages) == 2


def test_polyline_prefix_trim_preserves_metric_boundary():
    trimmed = _trim_polyline_prefix(
        [(0.0, 0.0), (1.0, 0.0), (1.0, 1.0)], 1.25
    )
    assert trimmed == pytest.approx([(1.0, 0.25), (1.0, 1.0)])


def make_active_route_checker():
    planner = object.__new__(DijkstraPlanner)
    planner.active_path = [(0.05, 0.25), (1.0, 0.25), (2.5, 0.25)]
    planner.px, planner.py = 0.05, 0.25
    planner.update_pose_in_map = lambda: True
    planner.res = 0.10
    planner.ox = planner.oy = planner.origin_yaw = 0.0
    planner.w, planner.h = 30, 5
    planner.occ_inf = [0] * (planner.w * planner.h)
    values = {
        "map_replan_near_robot_ignore_distance_m": 0.45,
        "allow_unknown": False,
        "occ_threshold": 50,
    }
    planner.get_parameter = lambda name: SimpleNamespace(value=values[name])
    return planner


def test_live_map_noise_at_robot_does_not_discard_clear_remaining_route():
    planner = make_active_route_checker()
    planner.occ_inf[2 * planner.w] = 100
    assert planner.remaining_active_path_is_clear()


def test_obstacle_farther_along_active_route_still_requires_replan():
    planner = make_active_route_checker()
    planner.occ_inf[2 * planner.w + 10] = 100
    assert not planner.remaining_active_path_is_clear()


def test_periodic_map_update_keeps_clear_valid_path():
    planner = make_active_route_checker()
    planner.goal = (2.5, 0.25, None, "map")
    planner.have_pose = True
    planner.map_dirty = True
    planner.path_valid = True
    calls = []
    planner.plan_to_goal = lambda: calls.append("replan")
    planner.periodic_replan()
    assert not planner.map_dirty
    assert calls == []


def test_position_only_path_preserves_zero_final_quaternion():
    planner = object.__new__(DijkstraPlanner)
    planner.path_valid = False
    planner.pyaw = 0.3
    planner.pub_path = RecordingPublisher()
    planner.get_clock = lambda: Clock()

    planner.publish_path([(0.0, 0.0), (1.0, 0.0)], "map", goal_yaw=None)

    final = planner.pub_path.messages[-1].poses[-1].pose.orientation
    assert (final.x, final.y, final.z, final.w) == (0.0, 0.0, 0.0, 0.0)


def test_oriented_map_grid_world_round_trip():
    world = _oriented_grid_to_world(
        2, 1, 10.0, 20.0, math.pi / 2.0, 0.5
    )
    assert world == pytest.approx((9.25, 21.25))
    assert _world_to_oriented_grid(
        *world, 10.0, 20.0, math.pi / 2.0, 0.5
    ) == (2, 1)


def test_inflation_exit_crosses_margin_but_not_raw_obstacle():
    width = height = 9
    raw = [0] * (width * height)
    inflated = [0] * (width * height)
    raw[4 * width + 4] = 100
    for y in range(2, 7):
        for x in range(2, 7):
            inflated[y * width + x] = 100

    path = _nearest_inflation_exit(
        raw, inflated, width, height, (4, 6), 4, 50, False
    )

    assert path is not None
    assert path[0] == (4, 6)
    assert path[-1] == (4, 7)
    assert all(raw[y * width + x] < 50 for x, y in path)


def test_inflation_exit_rejects_raw_occupied_start():
    raw = [0] * 25
    inflated = [0] * 25
    raw[12] = inflated[12] = 100

    assert _nearest_inflation_exit(
        raw, inflated, 5, 5, (2, 2), 3, 50, False
    ) is None


def test_inflation_exit_honors_bounded_search():
    raw = [0] * 81
    inflated = [100] * 81
    inflated[4 * 9 + 8] = 0

    assert _nearest_inflation_exit(
        raw, inflated, 9, 9, (4, 4), 3, 50, False
    ) is None


def make_clearance_planner(weight=6.0):
    planner = object.__new__(DijkstraPlanner)
    planner.w, planner.h = 15, 9
    planner.res = 0.10
    planner.ox = planner.oy = planner.origin_yaw = 0.0
    planner.occ = [0] * (planner.w * planner.h)
    for x in range(planner.w):
        planner.occ[x] = 100
        planner.occ[(planner.h - 1) * planner.w + x] = 100
    planner.occ_inf = list(planner.occ)
    planner.clearance_cells = _clearance_field_cells(
        planner.occ, planner.w, planner.h, 50, False
    )
    values = {
        "allow_unknown": False,
        "allow_diagonal": True,
        "occ_threshold": 50,
        "turn_cost_gain": 0.0,
        "clearance_cost_radius_m": 0.50,
        "clearance_cost_weight": weight,
        "shortcut_min_clearance_m": 0.25,
    }
    planner.get_parameter = lambda name: SimpleNamespace(value=values[name])
    return planner


def test_clearance_cost_moves_long_route_away_from_wall():
    planner = make_clearance_planner(weight=6.0)
    route = planner.dijkstra((1, 1, 0.0), (13, 1))

    assert route is not None
    assert max(y for _x, y in route[2:-2]) >= 3
    assert max(
        planner.cell_clearance_m(x, y) for x, y in route[2:-2]
    ) >= 0.30


def test_astar_heuristic_matches_manhattan_and_octile_lower_bounds():
    assert _astar_grid_heuristic(0, 0, 3, 4, False) == pytest.approx(7.0)
    assert _astar_grid_heuristic(0, 0, 3, 4, True) == pytest.approx(
        3.0 * math.sqrt(2.0) + 1.0
    )


def test_runtime_search_is_astar_and_keeps_compatibility_alias():
    planner = make_clearance_planner(weight=0.0)

    astar_route = planner.astar((1, 4, 0.0), (13, 4))
    astar_stats = dict(planner.last_search_stats)
    alias_route = planner.dijkstra((1, 4, 0.0), (13, 4))

    assert astar_route == alias_route
    assert astar_route[0] == (1, 4)
    assert astar_route[-1] == (13, 4)
    assert astar_stats["algorithm"] == "astar"
    assert astar_stats["expanded_states"] > 0
    assert astar_stats["discovered_states"] >= astar_stats["expanded_states"]
    assert astar_stats["path_cost"] == pytest.approx(12.0)


def test_shortcut_clearance_rejects_wall_grazing_line():
    planner = make_clearance_planner(weight=6.0)

    assert planner.grid_line_clear((1, 1), (13, 1), 0.0)
    assert not planner.grid_line_clear((1, 1), (13, 1), 0.25)
