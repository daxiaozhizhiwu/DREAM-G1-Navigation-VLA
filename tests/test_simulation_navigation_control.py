from __future__ import annotations

import sys
import unittest
from pathlib import Path

import numpy as np


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))

from simulation_navigation_control import (  # noqa: E402
    NavigationProgressMonitor,
    SensorRouteDeviationError,
    navigation_arrival_decision,
    navigation_arrival_policy,
    select_initial_traversable_cell,
    sensor_route_step_target,
    should_preempt_navigation_command,
)


def command(priority: int, obs_id: int, target: str = "") -> dict:
    return {
        "ok": True,
        "priority": priority,
        "obs_id": obs_id,
        "goal_xyt": [1.0, 2.0, 0.0],
        "target_object": {"object_id": target} if target else {},
    }


class SimulationNavigationControlTest(unittest.TestCase):
    def test_sensor_route_step_follows_corner_instead_of_goal_shortcut(self) -> None:
        command_payload = {
            "navigation_route_xy": [
                [0.0, 0.0],
                [0.2, 0.0],
                [0.2, 0.2],
                [0.4, 0.2],
            ],
            "navigation_route_source": "sensor_occupancy_astar",
            "navigation_route_ground_truth_used": False,
        }

        target, audit = sensor_route_step_target(
            command_payload,
            robot_xy=[0.0, 0.0],
            final_goal_xy=[0.4, 0.2],
            step_m=0.25,
        )

        np.testing.assert_allclose(target, [0.2, 0.05], atol=1.0e-6)
        self.assertTrue(audit["route_available"])
        self.assertTrue(audit["route_intermediate"])
        self.assertFalse(audit["route_ground_truth_used"])

    def test_sensor_route_rejects_large_executor_deviation(self) -> None:
        with self.assertRaisesRegex(ValueError, "deviated too far"):
            sensor_route_step_target(
                {
                    "navigation_route_xy": [[0.0, 0.0], [1.0, 0.0]],
                    "navigation_route_ground_truth_used": False,
                },
                robot_xy=[0.0, 1.0],
                final_goal_xy=[1.0, 0.0],
                step_m=0.2,
            )

    def test_sensor_route_deviation_exposes_safe_rejoin_projection(self) -> None:
        with self.assertRaises(SensorRouteDeviationError) as raised:
            sensor_route_step_target(
                {
                    "navigation_route_xy": [
                        [0.0, 0.0],
                        [1.0, 0.0],
                        [1.0, 1.0],
                    ],
                    "navigation_route_ground_truth_used": False,
                },
                robot_xy=[0.5, 0.8],
                final_goal_xy=[1.0, 1.0],
                step_m=0.2,
                max_route_deviation_m=0.4,
            )

        np.testing.assert_allclose(
            raised.exception.rejoin_goal_xy,
            [1.0, 0.8],
            atol=1.0e-6,
        )
        self.assertAlmostEqual(0.5, raised.exception.distance_m)
        self.assertAlmostEqual(1.8, raised.exception.route_progress_m)
        self.assertAlmostEqual(2.0, raised.exception.route_length_m)

    def test_sensor_route_lateral_correction_respects_euclidean_step(self) -> None:
        target, audit = sensor_route_step_target(
            {
                "navigation_route_xy": [[0.0, 0.0], [1.0, 0.0]],
                "navigation_route_ground_truth_used": False,
            },
            robot_xy=[0.0, 0.2],
            final_goal_xy=[1.0, 0.0],
            step_m=0.3,
        )

        self.assertLessEqual(
            float(np.linalg.norm(target - np.asarray([0.0, 0.2]))),
            0.3 + 1.0e-6,
        )
        self.assertAlmostEqual(
            float(np.sqrt(0.3**2 - 0.2**2)),
            audit["route_longitudinal_step_budget_m"],
        )

    def test_inspection_does_not_reach_at_fourteen_centimetres(self) -> None:
        policy = navigation_arrival_policy(
            frontier_arrival_distance_m=0.20,
            inspection_arrival_distance_m=0.10,
        )
        robot_xy = [0.14, 0.0]
        executed_goal_xy = [0.0, 0.0]

        inspection = navigation_arrival_decision(
            {"mode": "inspect_support_object"},
            robot_xy=robot_xy,
            executed_goal_xy=executed_goal_xy,
            policy=policy,
        )
        frontier = navigation_arrival_decision(
            {"mode": "frontier_exploration"},
            robot_xy=robot_xy,
            executed_goal_xy=executed_goal_xy,
            policy=policy,
        )

        self.assertFalse(inspection["reached"])
        self.assertEqual(
            "inspection_arrival_distance_m",
            inspection["arrival_distance_threshold_source"],
        )
        self.assertAlmostEqual(0.10, inspection["arrival_distance_threshold_m"])
        self.assertTrue(frontier["reached"])
        self.assertEqual(
            "frontier_arrival_distance_m",
            frontier["arrival_distance_threshold_source"],
        )
        self.assertAlmostEqual(0.20, frontier["arrival_distance_threshold_m"])

    def test_inspection_reaches_only_inside_its_strict_radius(self) -> None:
        policy = navigation_arrival_policy(
            frontier_arrival_distance_m=0.20,
            inspection_arrival_distance_m=0.10,
        )
        decision = navigation_arrival_decision(
            {"mode": "inspect_support_object"},
            robot_xy=[0.099, 0.0],
            executed_goal_xy=[0.0, 0.0],
            policy=policy,
        )

        self.assertTrue(decision["reached"])
        self.assertEqual("strict_inspection_capture", decision["arrival_policy"])

    @staticmethod
    def actual_pose_projection_decision(*, passed: bool) -> dict:
        return {
            "accepted": passed,
            "reason": (
                "executor_projected_fixture_view_valid"
                if passed
                else "projected_fixture_area_insufficient"
            ),
            "executed_goal_yaw_rad": 1.25 if passed else None,
            "projected_fixture_view_contract": {
                "schema_version": "dream/executed_fixture_view_contract/v1",
                "passed": passed,
                "reason": (
                    "projected_fixture_view_valid"
                    if passed
                    else "projected_fixture_area_insufficient"
                ),
                "ground_truth_used": False,
            },
        }

    def test_inspection_does_not_capture_when_actual_pose_contract_fails(self) -> None:
        policy = navigation_arrival_policy(
            frontier_arrival_distance_m=0.20,
            inspection_arrival_distance_m=0.10,
        )
        decision = navigation_arrival_decision(
            {
                "mode": "inspect_support_object",
                "executor_projection_validation_context": {},
            },
            robot_xy=[0.141, 0.0],
            executed_goal_xy=[0.0, 0.0],
            policy=policy,
            actual_pose_projection_decision=self.actual_pose_projection_decision(
                passed=False
            ),
        )

        self.assertFalse(decision["reached"])
        self.assertTrue(decision["distance_gate_passed"])
        self.assertFalse(decision["actual_pose_fixture_view_contract_passed"])
        self.assertEqual(
            "actual_pose_fixture_view_contract",
            decision["arrival_gate_source"],
        )

    def test_inspection_captures_when_actual_pose_contract_passes(self) -> None:
        policy = navigation_arrival_policy(
            frontier_arrival_distance_m=0.20,
            inspection_arrival_distance_m=0.10,
        )
        decision = navigation_arrival_decision(
            {
                "mode": "inspect_support_object",
                "executor_projection_validation_context": {},
            },
            robot_xy=[0.141, 0.0],
            executed_goal_xy=[0.0, 0.0],
            policy=policy,
            actual_pose_projection_decision=self.actual_pose_projection_decision(
                passed=True
            ),
        )

        self.assertTrue(decision["reached"])
        self.assertEqual(
            "inspection_contract_outer_distance_m",
            decision["arrival_distance_threshold_source"],
        )
        self.assertAlmostEqual(0.20, decision["arrival_distance_threshold_m"])
        self.assertAlmostEqual(
            1.25, decision["actual_pose_executed_goal_yaw_rad"]
        )

    def test_inspection_without_context_keeps_strict_distance_fallback(self) -> None:
        policy = navigation_arrival_policy(
            frontier_arrival_distance_m=0.20,
            inspection_arrival_distance_m=0.10,
        )
        decision = navigation_arrival_decision(
            {"mode": "inspect_support_object"},
            robot_xy=[0.141, 0.0],
            executed_goal_xy=[0.0, 0.0],
            policy=policy,
            actual_pose_projection_decision=self.actual_pose_projection_decision(
                passed=True
            ),
        )

        self.assertFalse(decision["reached"])
        self.assertEqual(
            "inspection_arrival_distance_m",
            decision["arrival_distance_threshold_source"],
        )
        self.assertEqual(
            "strict_inspection_distance_fallback_no_projection_context",
            decision["arrival_gate_source"],
        )
        self.assertIsNone(decision["actual_pose_fixture_view_contract"])

    def test_frontier_arrival_ignores_fixture_contract_gate(self) -> None:
        policy = navigation_arrival_policy(
            frontier_arrival_distance_m=0.20,
            inspection_arrival_distance_m=0.10,
        )
        decision = navigation_arrival_decision(
            {
                "mode": "frontier_exploration",
                "executor_projection_validation_context": {},
            },
            robot_xy=[0.141, 0.0],
            executed_goal_xy=[0.0, 0.0],
            policy=policy,
            actual_pose_projection_decision=self.actual_pose_projection_decision(
                passed=False
            ),
        )

        self.assertTrue(decision["reached"])
        self.assertEqual("frontier_distance", decision["arrival_gate_source"])

    def test_inspection_radius_must_be_stricter_than_frontier(self) -> None:
        for inspection_distance in (0.20, 0.25):
            with self.subTest(inspection_distance=inspection_distance):
                with self.assertRaisesRegex(
                    ValueError, "must be strictly smaller"
                ):
                    navigation_arrival_policy(
                        frontier_arrival_distance_m=0.20,
                        inspection_arrival_distance_m=inspection_distance,
                    )

    def test_fixture_preempts_frontier(self) -> None:
        self.assertTrue(
            should_preempt_navigation_command(command(10, 20), command(100, 21, "shelf_1"))
        )

    def test_frontier_does_not_replace_fixture(self) -> None:
        self.assertFalse(
            should_preempt_navigation_command(command(100, 21, "shelf_1"), command(10, 22))
        )

    def test_new_fixture_can_replace_completed_fixture_command(self) -> None:
        self.assertTrue(
            should_preempt_navigation_command(
                command(100, 21, "shelf_1"), command(100, 40, "nightstand_1")
            )
        )

    def test_frontier_updates_do_not_churn_active_frontier(self) -> None:
        self.assertFalse(should_preempt_navigation_command(command(10, 20), command(10, 21)))

    def test_same_fixture_alternate_viewpoint_preempts_stalled_goal(self) -> None:
        active = command(100, 21, "shelf_1")
        active["goal_id"] = "shelf_1::attempt_1"
        incoming = command(100, 31, "shelf_1")
        incoming["goal_id"] = "shelf_1::attempt_2"
        incoming["goal_xyt"] = [1.0, 2.6, 0.0]
        self.assertTrue(should_preempt_navigation_command(active, incoming))

    def test_same_fixture_refreshes_sensor_route_without_goal_change(self) -> None:
        active = command(100, 21, "shelf_1")
        incoming = command(100, 22, "shelf_1")
        incoming.update(
            {
                "navigation_route_xy": [[1.0, 2.0], [1.0, 2.2]],
                "navigation_route_ground_truth_used": False,
            }
        )
        self.assertTrue(should_preempt_navigation_command(active, incoming))

    def test_progress_monitor_rejects_two_point_oscillation(self) -> None:
        monitor = NavigationProgressMonitor(window_frames=6)
        result = {}
        for index in range(6):
            result = monitor.update(
                command_key="frontier:1",
                robot_xy=[0.0 if index % 2 == 0 else 0.20, 0.0],
                remaining_path_distance_m=2.0,
            )
        self.assertTrue(result["failed"], result)
        self.assertTrue(result["oscillating"], result)

    def test_progress_monitor_allows_path_progress(self) -> None:
        monitor = NavigationProgressMonitor(window_frames=6)
        result = {}
        for index in range(6):
            result = monitor.update(
                command_key="frontier:2",
                robot_xy=[0.15 * index, 0.0],
                remaining_path_distance_m=2.0 - 0.15 * index,
            )
        self.assertFalse(result["failed"], result)

    def test_progress_monitor_copies_mutable_pose_views(self) -> None:
        monitor = NavigationProgressMonitor(window_frames=5)
        pose = np.zeros(3, dtype=np.float32)
        result = {}
        for index in range(5):
            pose[0] = 0.20 * index
            result = monitor.update(
                command_key="frontier:mutable",
                robot_xy=pose[:2],
                remaining_path_distance_m=2.0 - 0.20 * index,
            )
        self.assertFalse(result["failed"], result)
        self.assertGreater(result["net_displacement_m"], 0.7)

    def test_initial_pose_uses_largest_component_and_clearance(self) -> None:
        free = np.zeros((30, 40), dtype=np.uint8)
        free[2:8, 2:8] = 1
        free[10:28, 12:38] = 1
        cell, metadata = select_initial_traversable_cell(
            free, seed=7, min_clearance_cells=3
        )
        self.assertTrue(10 <= int(cell[0]) < 28)
        self.assertTrue(12 <= int(cell[1]) < 38)
        self.assertEqual(18 * 26, metadata["selected_component_cells"])
        self.assertGreaterEqual(metadata["selected_clearance_cells"], 3.0)

    def test_progress_monitor_resets_for_new_goal(self) -> None:
        monitor = NavigationProgressMonitor(window_frames=4)
        for _ in range(4):
            result = monitor.update(
                command_key="frontier:old",
                robot_xy=[0.0, 0.0],
                remaining_path_distance_m=1.0,
            )
        self.assertTrue(result["failed"])
        result = monitor.update(
            command_key="frontier:new",
            robot_xy=[0.0, 0.0],
            remaining_path_distance_m=2.0,
        )
        self.assertFalse(result["failed"])
        self.assertEqual(1, result["window_samples"])

    def test_cycle_history_is_isolated_before_old_goal_window_completes(self) -> None:
        monitor = NavigationProgressMonitor(window_frames=4)
        for index in range(3):
            monitor.update(
                command_key="fixture:old",
                robot_xy=[0.0 if index % 2 == 0 else 0.20, 0.0],
                remaining_path_distance_m=None,
            )

        result = monitor.update(
            command_key="frontier:new",
            robot_xy=[0.0, 0.0],
            remaining_path_distance_m=None,
        )

        self.assertFalse(result["failed"], result)
        self.assertEqual(1, result["window_samples"])


if __name__ == "__main__":
    unittest.main()
