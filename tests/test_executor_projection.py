from __future__ import annotations

import json
import tempfile
import unittest
from copy import deepcopy
from pathlib import Path

import numpy as np

from dream.navigation.executor_projection import (
    decide_executor_projection,
    projection_context_metadata,
    resolve_route_projection_execution,
    write_projection_context,
)
from dream.navigation.viewpoint import CameraModel


ROOT = Path(__file__).resolve().parents[1]
HOTEL_SAVED_RUN = (
    ROOT
    / "simulated experiments"
    / "hotel_suite_large"
    / "hotel_full_semantic_closed_seed007_20260723_122448"
)
HOTEL_SAVED_FRAMES = HOTEL_SAVED_RUN / "01_capture" / "frames.json"


def test_camera() -> CameraModel:
    intrinsics = np.asarray(
        [[320.0, 0.0, 320.0], [0.0, 320.0, 180.0], [0.0, 0.0, 1.0]]
    )
    t_base_camera = np.eye(4, dtype=np.float64)
    t_base_camera[:3, :3] = np.asarray(
        [[0.0, 0.0, 1.0], [-1.0, 0.0, 0.0], [0.0, -1.0, 0.0]]
    )
    t_base_camera[:3, 3] = [0.0, 0.0, 1.2]
    return CameraModel(
        640,
        360,
        intrinsics,
        t_base_camera,
        image_margin_ratio=0.05,
    )


def nightstand_command(context: dict) -> dict:
    return {
        "mode": "inspect_support_object",
        "goal_id": "nightstand_3:viewpoint:1",
        "issued_obs_id": 139,
        "goal_xyt": [1.0, -1.0, 0.0],
        "object_xy": [2.0, 0.0],
        "object_bbox_min_xy": [1.6, -0.35],
        "object_bbox_max_xy": [2.4, 0.35],
        "target_object": {
            "object_id": "nightstand_3",
            "class_name": "nightstand",
            "center": [2.0, 0.0, 0.3],
            "bbox_min": [1.6, -0.35, 0.0],
            "bbox_max": [2.4, 0.35, 0.6],
            "support_surface_z": 0.5,
        },
        "executor_projection_validation_context": context,
    }


class ExecutorProjectionTest(unittest.TestCase):
    def context(
        self,
        root: Path,
        *,
        visibility_obstacles: np.ndarray | None = None,
    ) -> dict:
        obstacles = np.zeros((100, 100), dtype=bool)
        explored = np.ones_like(obstacles)
        visibility = (
            np.zeros_like(obstacles)
            if visibility_obstacles is None
            else visibility_obstacles
        )
        camera = test_camera()
        path = write_projection_context(
            root / "context.npz",
            obstacles=obstacles,
            explored=explored,
            visibility_obstacles=visibility,
            grid_origin=np.asarray([50.0, 50.0]),
            camera=camera,
        )
        return projection_context_metadata(
            path=path,
            command_goal_id="nightstand_3:viewpoint:1",
            target_object_id="nightstand_3",
            issued_obs_id=139,
            grid_resolution_m=0.10,
            camera=camera,
            min_standoff_m=0.60,
            max_standoff_m=2.00,
            required_surface_coverage=0.80,
            min_projected_support_area_ratio=0.02,
            support_focus_classes=["bed", "nightstand"],
            support_focus_height_offsets_m={"nightstand": 0.08},
            planning_map_source="sensor_lidar_occupancy",
            projected_area_threshold_resolution={
                "resolved_ratio": 0.02,
                "source": "global_default",
                "source_key": "min_projected_support_area_ratio",
                "target_class": "nightstand",
                "global_default_ratio": 0.02,
            },
        )

    def test_large_projection_is_accepted_when_executed_view_contract_passes(
        self,
    ) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            context = self.context(Path(temporary))
            decision = decide_executor_projection(
                nightstand_command(context),
                requested_goal_xy=[1.0, -1.0],
                executed_goal_xy=[0.0, 0.0],
                max_executor_snap_m=0.30,
            )

        self.assertTrue(decision["accepted"], decision)
        self.assertTrue(decision["distance_limit_exceeded"])
        self.assertTrue(
            decision["distance_limit_overridden_by_fixture_contract"]
        )
        contract = decision["projected_fixture_view_contract"]
        self.assertEqual("projected_fixture_view_valid", contract["reason"])
        self.assertTrue(contract["observed_free"])
        self.assertTrue(contract["standoff_valid"])
        self.assertTrue(contract["line_of_sight_valid"])
        self.assertTrue(contract["camera_contract_valid"])
        self.assertEqual("nightstand_3:viewpoint:1", contract["goal_id"])
        self.assertEqual(139, contract["issued_obs_id"])
        self.assertEqual(
            "global_default",
            contract["projected_area_threshold_resolution"]["source"],
        )
        self.assertAlmostEqual(0.0, decision["executed_goal_yaw_rad"], places=6)

    def test_small_projection_is_rejected_when_executed_line_of_sight_is_blocked(
        self,
    ) -> None:
        visibility = np.zeros((100, 100), dtype=bool)
        # World x=1.0 wall spanning every ray to the nightstand footprint.
        visibility[60, 44:57] = True
        with tempfile.TemporaryDirectory() as temporary:
            context = self.context(
                Path(temporary), visibility_obstacles=visibility
            )
            decision = decide_executor_projection(
                nightstand_command(context),
                requested_goal_xy=[0.10, 0.0],
                executed_goal_xy=[0.0, 0.0],
                max_executor_snap_m=0.30,
            )

        self.assertFalse(decision["accepted"])
        self.assertFalse(decision["distance_limit_exceeded"])
        self.assertEqual(
            "projected_goal_fixture_line_of_sight_blocked",
            decision["reason"],
        )

    def test_stale_attempt_context_fails_closed(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            context = self.context(Path(temporary))
            context["issued_obs_id"] = 120
            decision = decide_executor_projection(
                nightstand_command(context),
                requested_goal_xy=[0.10, 0.0],
                executed_goal_xy=[0.0, 0.0],
                max_executor_snap_m=0.30,
            )

        self.assertFalse(decision["accepted"])
        self.assertEqual(
            "projection_context_attempt_identity_mismatch",
            decision["reason"],
        )

    def test_projected_area_resolution_must_match_executor_scalar(
        self,
    ) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            context = self.context(Path(temporary))
            context["projected_area_threshold_resolution"][
                "resolved_ratio"
            ] = 0.03
            decision = decide_executor_projection(
                nightstand_command(context),
                requested_goal_xy=[0.10, 0.0],
                executed_goal_xy=[0.0, 0.0],
                max_executor_snap_m=0.30,
            )

        self.assertFalse(decision["accepted"])
        self.assertEqual(
            "projection_context_projected_area_threshold_mismatch",
            decision["reason"],
        )

    @unittest.skipUnless(
        HOTEL_SAVED_FRAMES.is_file(),
        "hotel saved-run replay assets are unavailable",
    )
    def test_hotel_saved_run_class_threshold_has_one_positive_and_two_negative_replays(
        self,
    ) -> None:
        frames_payload = json.loads(
            HOTEL_SAVED_FRAMES.read_text(encoding="utf-8")
        )
        frames = frames_payload["frames"]
        cases = (
            (
                183,
                True,
                "executor_projected_fixture_view_valid",
            ),
            (
                130,
                False,
                "projected_goal_fixture_area_insufficient",
            ),
            (
                210,
                False,
                "projected_goal_fixture_line_of_sight_blocked",
            ),
        )
        for frame_index, expected_accepted, expected_reason in cases:
            with self.subTest(frame_index=frame_index):
                frame = frames[frame_index]
                command = deepcopy(frame["navigation_command"])
                execution = frame["navigation_execution"]
                context = command[
                    "executor_projection_validation_context"
                ]
                context_name = Path(context["context_path"]).name
                context["context_path"] = str(
                    HOTEL_SAVED_RUN
                    / "02_mapping"
                    / "executor_projection_context"
                    / context_name
                )
                context["min_projected_support_area_ratio"] = 0.06
                context["projected_area_threshold_resolution"] = {
                    "resolved_ratio": 0.06,
                    "source": "class_override",
                    "source_key": (
                        "class_min_projected_support_area_ratio[nightstand]"
                    ),
                    "target_class": "nightstand",
                    "global_default_ratio": 0.08,
                }
                decision = decide_executor_projection(
                    command,
                    requested_goal_xy=execution["requested_goal_xy"],
                    executed_goal_xy=execution["executed_goal_xy"],
                    max_executor_snap_m=execution[
                        "max_executor_projection_m"
                    ],
                )

                self.assertEqual(
                    expected_accepted,
                    decision["accepted"],
                    decision,
                )
                self.assertEqual(expected_reason, decision["reason"])
                contract = decision[
                    "projected_fixture_view_contract"
                ]
                self.assertEqual(
                    0.06,
                    contract["min_projected_support_area_ratio"],
                )
                self.assertEqual(
                    "class_override",
                    contract[
                        "projected_area_threshold_resolution"
                    ]["source"],
                )

    def test_legacy_frontier_still_uses_projection_distance_limit(self) -> None:
        accepted = decide_executor_projection(
            {"mode": "frontier_exploration"},
            requested_goal_xy=[0.0, 0.0],
            executed_goal_xy=[0.20, 0.0],
            max_executor_snap_m=0.30,
        )
        rejected = decide_executor_projection(
            {"mode": "frontier_exploration"},
            requested_goal_xy=[0.0, 0.0],
            executed_goal_xy=[0.31, 0.0],
            max_executor_snap_m=0.30,
        )

        self.assertTrue(accepted["accepted"])
        self.assertFalse(rejected["accepted"])
        self.assertEqual(
            "executor_projection_exceeds_limit", rejected["reason"]
        )

    def test_valid_intermediate_route_step_defers_distant_final_projection(
        self,
    ) -> None:
        decision = resolve_route_projection_execution(
            final_goal_projection={
                "accepted": False,
                "reason": "executor_projection_exceeds_limit",
                "goal_snap_distance_m": 0.30,
            },
            route_step_projection={
                "accepted": True,
                "reason": "executor_projection_within_limit",
            },
            route_execution={
                "route_available": True,
                "route_intermediate": True,
            },
        )

        self.assertFalse(decision["failed"])
        self.assertTrue(decision["final_goal_projection_deferred"])

    def test_final_route_step_still_enforces_final_projection(self) -> None:
        decision = resolve_route_projection_execution(
            final_goal_projection={
                "accepted": False,
                "reason": "executor_projection_exceeds_limit",
                "goal_snap_distance_m": 0.30,
            },
            route_step_projection={
                "accepted": True,
                "reason": "executor_projection_within_limit",
            },
            route_execution={
                "route_available": True,
                "route_intermediate": False,
            },
        )

        self.assertTrue(decision["failed"])
        self.assertFalse(decision["final_goal_projection_deferred"])
        self.assertEqual(
            "executor_projection_exceeds_limit",
            decision["reason"],
        )

    def test_intermediate_route_rejects_unbounded_terminal_disagreement(
        self,
    ) -> None:
        decision = resolve_route_projection_execution(
            final_goal_projection={
                "accepted": False,
                "reason": "executor_projection_exceeds_limit",
                "goal_snap_distance_m": 6.69,
            },
            route_step_projection={
                "accepted": True,
                "reason": "executor_projection_within_limit",
            },
            route_execution={
                "route_available": True,
                "route_intermediate": True,
            },
            max_deferred_final_projection_m=2.50,
        )

        self.assertTrue(decision["failed"])
        self.assertFalse(decision["final_goal_projection_deferred"])
        self.assertFalse(
            decision["bounded_final_projection_disagreement"]
        )
        self.assertEqual(
            "final_goal_projection_too_far_for_route_deferral",
            decision["reason"],
        )


if __name__ == "__main__":
    unittest.main()
