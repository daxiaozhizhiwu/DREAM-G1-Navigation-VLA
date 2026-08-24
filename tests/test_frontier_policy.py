from __future__ import annotations

import math
import unittest
from unittest.mock import patch

import numpy as np

from dream.navigation.frontier_policy import (
    FrontierPolicyConfig,
    _inspection_contract_failure_diagnostics,
    recommend_frontier_goal,
    recommend_inspection_goal,
    shortest_sensor_grid_route,
)
from dream.navigation.viewpoint import (
    CameraModel,
    fixture_inspection_samples,
    project_surface,
    project_surface_for_inspection,
    projected_surface_framing_audit,
)


class FrontierPolicyTest(unittest.TestCase):
    def test_sensor_route_avoids_counter_barrier_and_cannot_cut_corner(self) -> None:
        navigable = np.ones((9, 9), dtype=bool)
        navigable[1:8, 4] = False

        route = shortest_sensor_grid_route(
            navigable,
            start=(4, 1),
            goal=(4, 7),
        )

        self.assertTrue(np.all(navigable[route[:, 0], route[:, 1]]))
        self.assertTrue(np.any(route[:, 0] == 0) or np.any(route[:, 0] == 8))
        for first, second in zip(route[:-1], route[1:]):
            delta = second - first
            if np.all(np.abs(delta) == 1):
                self.assertTrue(navigable[second[0], first[1]])
                self.assertTrue(navigable[first[0], second[1]])

    def _run_margin_robustness_plan(
        self,
        *,
        robust_x: float | None,
    ) -> dict:
        explored = np.zeros((50, 50), dtype=bool)
        explored[20:33, 20] = True
        obstacles = np.zeros_like(explored)
        camera = CameraModel(
            640,
            360,
            np.eye(3, dtype=np.float64),
            np.eye(4, dtype=np.float64),
            image_margin_ratio=0.08,
        )

        def fake_projection(_surface, pose_xyt, _camera, _fixture, **_kwargs):
            is_robust = robust_x is not None and abs(pose_xyt[0] - robust_x) < 0.02
            normalized_slack = 0.03 if is_robust else 0.001
            framing = {
                "predicted_projected_support_area_ratio": 0.20,
                "predicted_bbox_within_required_image_margin": True,
                "predicted_bbox_margin_clearance_px": [
                    normalized_slack * camera.width,
                    normalized_slack * camera.height,
                    normalized_slack * camera.width,
                    normalized_slack * camera.height,
                ],
            }
            return (
                np.ones(1, dtype=bool),
                np.zeros((1, 2), dtype=np.float64),
                1.0,
                framing,
            )

        with patch(
            "dream.navigation.frontier_policy.project_surface_for_inspection",
            side_effect=fake_projection,
        ):
            return recommend_inspection_goal(
                obstacles=obstacles,
                explored=explored,
                grid_origin=np.asarray([20.0, 20.0]),
                grid_resolution_m=0.10,
                robot_xyt=[0.0, 0.0, 0.0],
                object_xy=[2.0, 0.0],
                preferred_standoff_m=0.80,
                min_standoff_m=0.75,
                max_standoff_m=1.00,
                fixture={
                    "object_id": "shelf_1",
                    "class_name": "shelf",
                    "bbox_min": [1.9, -0.1, 0.0],
                    "bbox_max": [2.1, 0.1, 1.0],
                },
                camera=camera,
                required_surface_coverage=0.80,
                min_projected_support_area_ratio=0.08,
            )

    def test_inspection_goal_prefers_margin_robust_alternative(self) -> None:
        result = self._run_margin_robustness_plan(robust_x=1.10)

        self.assertTrue(result["ok"], result)
        self.assertAlmostEqual(1.10, result["goal_xyt"][0], places=5)
        self.assertAlmostEqual(0.03, result["normalized_margin_slack"], places=6)
        self.assertEqual(0.0, result["robustness_penalty"])
        self.assertEqual(0.02, result["margin_robustness_target_ratio"])
        candidates = result["candidate_viewpoints"]
        fragile = min(
            candidates,
            key=lambda item: abs(item["goal_xyt"][0] - 1.20),
        )
        self.assertLess(fragile["base_score"], result["base_score"])
        self.assertGreater(fragile["robustness_penalty"], 0.0)
        self.assertLess(result["score"], fragile["score"])
        self.assertTrue(
            all(
                item["normalized_margin_slack"] is not None
                and "robustness_penalty" in item
                and "base_score" in item
                for item in candidates
            )
        )

    def test_inspection_goal_keeps_tight_valid_view_without_alternative(self) -> None:
        result = self._run_margin_robustness_plan(robust_x=None)

        self.assertTrue(result["ok"], result)
        self.assertAlmostEqual(1.20, result["goal_xyt"][0], places=5)
        self.assertAlmostEqual(0.001, result["normalized_margin_slack"], places=6)
        self.assertGreater(result["robustness_penalty"], 0.0)
        self.assertTrue(result["image_margin_valid"])

    def test_hotel_final_nightstand_support_focus_restores_camera_contract(self) -> None:
        """Lock the exact final-nightstand failure that blocked the hotel run."""

        fixture = {
            "object_id": "nightstand_2",
            "class_name": "nightstand",
            "center": [-1.948703, -1.425355, 0.192912],
            "bbox_min": [-2.300391, -1.762192, -0.003847],
            "bbox_max": [-1.606055, -0.981790, 0.500476],
            "support_surface_z": 0.4382131300866604,
        }
        intrinsics = np.asarray(
            [
                [518.21856689, 0.0, 320.0],
                [0.0, 518.21856689, 180.0],
                [0.0, 0.0, 1.0],
            ],
            dtype=np.float64,
        )
        t_base_camera = np.asarray(
            [
                [0.0, -0.309017, 0.95105654, 0.38],
                [-1.0, 0.0, 0.0, 0.0],
                [0.0, -0.95105654, -0.309017, 1.54999995],
                [0.0, 0.0, 0.0, 1.0],
            ],
            dtype=np.float64,
        )
        camera = CameraModel(
            640,
            360,
            intrinsics,
            t_base_camera,
            image_margin_ratio=0.08,
        )
        pose = (
            -0.95,
            -1.40,
            math.atan2(
                fixture["center"][1] + 1.40,
                fixture["center"][0] + 0.95,
            ),
        )
        surface, _surface_name = fixture_inspection_samples(fixture)

        _fixed_visible, fixed_projected, fixed_coverage = project_surface(
            surface, pose, camera
        )
        fixed_area = projected_surface_framing_audit(
            fixed_projected, camera
        )["predicted_projected_support_area_ratio"]
        _visible, _projected, focused_coverage, framing = (
            project_surface_for_inspection(surface, pose, camera, fixture)
        )

        self.assertEqual(0.0, fixed_coverage)
        self.assertEqual(0.0, fixed_area)
        self.assertFalse(fixed_coverage >= 0.90 and fixed_area >= 0.08)
        self.assertTrue(framing["applied"])
        self.assertEqual(0.08, framing["support_focus_height_offset_m"])
        self.assertAlmostEqual(0.9256198, focused_coverage, places=6)
        self.assertAlmostEqual(
            0.4295,
            framing["predicted_projected_support_area_ratio"],
            delta=0.002,
        )
        np.testing.assert_allclose(
            framing["predicted_projected_bbox_xyxy"],
            [144.0, 83.0, 512.0, 351.0],
            atol=2.0,
        )
        self.assertTrue(
            focused_coverage >= 0.90
            and framing["predicted_projected_support_area_ratio"] >= 0.08
        )
        self.assertIsNotNone(framing["predicted_bbox_margin_clearance_px"])
        self.assertFalse(
            framing["predicted_bbox_within_required_image_margin"]
        )

    def test_nightstand_planner_reports_shared_focus_and_bbox_margin_audit(self) -> None:
        explored = np.ones((100, 100), dtype=bool)
        obstacles = np.zeros_like(explored)
        intrinsics = np.asarray(
            [[320.0, 0.0, 320.0], [0.0, 320.0, 180.0], [0.0, 0.0, 1.0]]
        )
        t_base_camera = np.eye(4, dtype=np.float64)
        t_base_camera[:3, :3] = np.asarray(
            [[0.0, 0.0, 1.0], [-1.0, 0.0, 0.0], [0.0, -1.0, 0.0]]
        )
        t_base_camera[:3, 3] = [0.0, 0.0, 1.2]
        result = recommend_inspection_goal(
            obstacles=obstacles,
            explored=explored,
            grid_origin=np.asarray([50.0, 50.0]),
            grid_resolution_m=0.10,
            robot_xyt=[0.0, 0.0, 0.0],
            object_xy=[2.0, 0.0],
            object_bbox_min_xy=[1.6, -0.35],
            object_bbox_max_xy=[2.4, 0.35],
            preferred_standoff_m=0.90,
            min_standoff_m=0.60,
            max_standoff_m=1.30,
            fixture={
                "object_id": "nightstand_1",
                "class_name": "nightstand",
                "bbox_min": [1.6, -0.35, 0.0],
                "bbox_max": [2.4, 0.35, 0.6],
                "support_surface_z": 0.5,
            },
            camera=CameraModel(
                640, 360, intrinsics, t_base_camera, image_margin_ratio=0.05
            ),
            required_surface_coverage=0.80,
            min_projected_support_area_ratio=0.02,
        )

        self.assertTrue(result["ok"], result)
        framing = result["camera_framing"]
        self.assertTrue(framing["applied"])
        self.assertEqual("inspection_support_look_at", framing["orientation_source"])
        self.assertEqual(0.08, framing["support_focus_height_offset_m"])
        self.assertIsNotNone(framing["predicted_projected_bbox_xyxy"])
        self.assertEqual(4, len(framing["predicted_bbox_margin_clearance_px"]))
        self.assertTrue(result["image_margin_valid"])
        self.assertTrue(
            framing["predicted_bbox_within_required_image_margin"]
        )
        self.assertTrue(
            all(
                item["camera_framing"]["applied"]
                and item["image_margin_valid"]
                for item in result["candidate_viewpoints"]
            )
        )

    def test_planner_reports_margin_as_contract_failure_not_coverage_success(self) -> None:
        result = _inspection_contract_failure_diagnostics(
            line_of_sight_valid=np.asarray([True]),
            camera_coverage=np.asarray([0.9834711]),
            camera_projected_area=np.asarray([0.36]),
            camera_margin_valid=np.asarray([False]),
            actual_standoff_m=np.asarray([0.90]),
            required_surface_coverage=0.90,
            min_projected_support_area_ratio=0.08,
        )

        self.assertEqual(
            "no_reachable_camera_view_with_required_image_margin",
            result["reason"],
        )
        self.assertFalse(result["best_image_margin_valid"])
        self.assertEqual(
            0, result["candidate_filter_counts"]["image_margin_valid_count"]
        )

    def test_hotel_nightstand_failure_diagnostic_excludes_occluded_best_view(self) -> None:
        # The first values reproduce the misleading hotel nightstand audit:
        # coverage and area both pass, but the candidate is wall-occluded.
        # The two visible candidates each miss one camera threshold.
        result = _inspection_contract_failure_diagnostics(
            line_of_sight_valid=np.asarray([False, True, True]),
            camera_coverage=np.asarray([0.90909094, 0.91, 0.80]),
            camera_projected_area=np.asarray([0.12113328, 0.05, 0.12]),
            actual_standoff_m=np.asarray([0.72, 0.81, 0.93]),
            required_surface_coverage=0.90,
            min_projected_support_area_ratio=0.08,
        )

        self.assertEqual(
            "no_reachable_camera_view_with_required_projected_area",
            result["reason"],
        )
        self.assertEqual(1, result["best_candidate_index"])
        self.assertAlmostEqual(0.81, result["best_actual_standoff_m"], places=6)
        self.assertTrue(result["best_line_of_sight_valid"])
        self.assertTrue(result["best_coverage_valid"])
        self.assertFalse(result["best_projected_area_valid"])
        self.assertFalse(result["best_contract_valid"])
        counts = result["candidate_filter_counts"]
        self.assertEqual(3, counts["standoff_candidate_count"])
        self.assertEqual(2, counts["line_of_sight_valid_count"])
        self.assertEqual(2, counts["coverage_valid_count"])
        self.assertEqual(2, counts["projected_area_valid_count"])
        self.assertEqual(1, counts["line_of_sight_and_coverage_valid_count"])
        self.assertEqual(
            1, counts["line_of_sight_and_projected_area_valid_count"]
        )
        self.assertEqual(1, counts["camera_contract_valid_count"])
        self.assertEqual(0, counts["contract_valid_count"])
        self.assertEqual(
            1,
            counts[
                "camera_contract_valid_but_line_of_sight_invalid_count"
            ],
        )
        self.assertEqual(
            2,
            counts["line_of_sight_valid_but_camera_contract_invalid_count"],
        )

    def test_goal_is_reachable_and_faces_unknown_frontier(self) -> None:
        explored = np.zeros((30, 30), dtype=bool)
        explored[8:22, 8:22] = True
        obstacles = np.zeros_like(explored)
        obstacles[8:22, 8] = True
        result = recommend_frontier_goal(
            obstacles=obstacles,
            explored=explored,
            grid_origin=np.asarray([15.0, 15.0]),
            grid_resolution_m=0.10,
            robot_xyt=[0.0, 0.0, 0.0],
            config=FrontierPolicyConfig(min_component_cells=2, max_distance_m=5.0),
        )

        self.assertTrue(result["ok"], result)
        goal_row, goal_col = result["goal_grid"]
        self.assertTrue(explored[goal_row, goal_col])
        self.assertFalse(obstacles[goal_row, goal_col])
        self.assertGreater(result["frontier_cells"], 0)
        self.assertTrue(result["frontier_candidates"])
        self.assertIn("geometry_score", result["frontier_candidates"][0])

    def test_graph_guidance_changes_preselection_and_reports_terms(self) -> None:
        explored = np.zeros((40, 40), dtype=bool)
        explored[8:32, 8:32] = True
        obstacles = np.zeros_like(explored)
        common = dict(
            obstacles=obstacles,
            explored=explored,
            grid_origin=np.asarray([20.0, 20.0]),
            grid_resolution_m=0.10,
            robot_xyt=[0.0, 0.0, 0.0],
        )
        legacy = recommend_frontier_goal(
            **common,
            config=FrontierPolicyConfig(
                min_component_cells=2,
                max_distance_m=8.0,
            ),
        )
        target_grid = [32, 20]
        self.assertNotIn(
            target_grid,
            [
                item["frontier_grid"]
                for item in legacy["frontier_candidates"]
            ],
        )

        guided = recommend_frontier_goal(
            **common,
            graph_uncertainty_anchors=[
                {
                    "anchor_id": "uncertain_table_3",
                    "center_xy": [1.2, 0.0],
                    "uncertainty": 1.0,
                    "uncertainty_breakdown": {"class": 0.7},
                    "ground_truth_used": False,
                }
            ],
            config=FrontierPolicyConfig(
                min_component_cells=2,
                max_distance_m=8.0,
                selection_policy="full",
                graph_guidance_weight=1.0,
                graph_influence_radius_m=0.12,
            ),
        )

        self.assertTrue(guided["ok"], guided)
        self.assertEqual(target_grid, guided["frontier_grid"])
        self.assertTrue(guided["graph_guidance_active"])
        self.assertEqual(1, guided["anchor_count"])
        self.assertEqual(
            target_grid,
            guided["guided_argmax_frontier_grid"],
        )
        self.assertEqual(
            "all_valid_frontier_cells_before_component_top16",
            guided["argmax_scope"],
        )
        self.assertEqual(
            "uncertain_table_3",
            guided["dominant_anchor"]["anchor_id"],
        )
        self.assertFalse(
            guided["dominant_anchor"]["ground_truth_used"]
        )
        self.assertAlmostEqual(
            1.0,
            guided["graph_uncertainty_score"],
            places=6,
        )
        selected = next(
            item
            for item in guided["frontier_candidates"]
            if item["frontier_grid"] == target_grid
        )
        self.assertEqual(1, selected["anchor_count"])
        self.assertTrue(selected["graph_guidance_active"])
        self.assertAlmostEqual(
            selected["selection_score"],
            selected["selection_terms"]["policy_score"],
            places=7,
        )
        self.assertIn(
            "normalized_geometry_score",
            selected["selection_terms"],
        )

    def test_disabled_or_anchorless_guidance_preserves_legacy_result(self) -> None:
        explored = np.zeros((40, 40), dtype=bool)
        explored[8:32, 8:32] = True
        obstacles = np.zeros_like(explored)
        common = dict(
            obstacles=obstacles,
            explored=explored,
            grid_origin=np.asarray([20.0, 20.0]),
            grid_resolution_m=0.10,
            robot_xyt=[0.0, 0.0, 0.0],
        )
        base_config = dict(min_component_cells=2, max_distance_m=8.0)
        legacy = recommend_frontier_goal(
            **common,
            config=FrontierPolicyConfig(**base_config),
        )
        zero_weight = recommend_frontier_goal(
            **common,
            graph_uncertainty_anchors=[
                {
                    "center_xy": [1.2, 0.0],
                    "total_uncertainty": 1.0,
                }
            ],
            config=FrontierPolicyConfig(
                **base_config,
                graph_guidance_weight=0.0,
                # An inactive radius must not perturb legacy behavior.
                graph_influence_radius_m=0.0,
            ),
        )
        no_anchors = recommend_frontier_goal(
            **common,
            config=FrontierPolicyConfig(
                **base_config,
                graph_guidance_weight=0.75,
                graph_influence_radius_m=0.0,
            ),
        )

        for result in (zero_weight, no_anchors):
            self.assertEqual(legacy["frontier_grid"], result["frontier_grid"])
            self.assertEqual(legacy["goal_grid"], result["goal_grid"])
            self.assertEqual(legacy["score"], result["score"])
            self.assertEqual(
                [
                    (
                        item["frontier_grid"],
                        item["selection_score"],
                    )
                    for item in legacy["frontier_candidates"]
                ],
                [
                    (
                        item["frontier_grid"],
                        item["selection_score"],
                    )
                    for item in result["frontier_candidates"]
                ],
            )
            self.assertFalse(result["graph_guidance_active"])
            self.assertEqual(0.0, result["graph_uncertainty_score"])

        self.assertEqual(1, zero_weight["anchor_count"])
        self.assertEqual(0, no_anchors["anchor_count"])

    def test_non_dream_policy_ignores_graph_before_component_top16(self) -> None:
        explored = np.zeros((40, 40), dtype=bool)
        explored[8:32, 8:32] = True
        obstacles = np.zeros_like(explored)
        common = dict(
            obstacles=obstacles,
            explored=explored,
            grid_origin=np.asarray([20.0, 20.0]),
            grid_resolution_m=0.10,
            robot_xyt=[0.0, 0.0, 0.0],
        )
        config = FrontierPolicyConfig(
            min_component_cells=2,
            max_distance_m=8.0,
            selection_policy="nearest",
            graph_guidance_weight=1.0,
            graph_influence_radius_m=0.12,
        )
        without_anchor = recommend_frontier_goal(
            **common,
            config=config,
        )
        with_anchor = recommend_frontier_goal(
            **common,
            graph_uncertainty_anchors=[
                {
                    "anchor_id": "ignored",
                    "center_xy": [1.2, 0.0],
                    "uncertainty": 1.0,
                }
            ],
            config=config,
        )

        self.assertEqual(
            without_anchor["frontier_grid"],
            with_anchor["frontier_grid"],
        )
        self.assertEqual(
            [
                item["frontier_grid"]
                for item in without_anchor["frontier_candidates"]
            ],
            [
                item["frontier_grid"]
                for item in with_anchor["frontier_candidates"]
            ],
        )
        self.assertFalse(with_anchor["graph_guidance_active"])
        self.assertTrue(
            all(
                item["graph_uncertainty_score"] == 0.0
                for item in with_anchor["frontier_candidates"]
            )
        )

    def test_unknown_robot_neighborhood_returns_failure(self) -> None:
        result = recommend_frontier_goal(
            obstacles=np.zeros((10, 10), dtype=bool),
            explored=np.zeros((10, 10), dtype=bool),
            grid_origin=np.asarray([5.0, 5.0]),
            grid_resolution_m=0.10,
            robot_xyt=[0.0, 0.0, 0.0],
        )

        self.assertFalse(result["ok"])
        self.assertEqual("no_navigable_cell_near_robot", result["reason"])

    def test_vlfm_selects_highest_language_value_from_same_frontiers(self) -> None:
        explored = np.zeros((40, 40), dtype=bool)
        explored[8:32, 8:32] = True
        obstacles = np.zeros_like(explored)
        common = dict(
            obstacles=obstacles,
            explored=explored,
            grid_origin=np.asarray([20.0, 20.0]),
            grid_resolution_m=0.10,
            robot_xyt=[0.0, 0.0, 0.0],
        )
        initial = recommend_frontier_goal(
            **common,
            config=FrontierPolicyConfig(min_component_cells=2, max_distance_m=8.0),
        )
        candidates = initial["frontier_candidates"]
        self.assertGreaterEqual(len(candidates), 2)
        selected = tuple(candidates[-1]["frontier_grid"])
        values = {tuple(item["frontier_grid"]): 0.1 for item in candidates}
        values[selected] = 0.95
        vlfm = recommend_frontier_goal(
            **common,
            candidate_language_values=values,
            config=FrontierPolicyConfig(
                min_component_cells=2,
                max_distance_m=8.0,
                selection_policy="vlfm",
            ),
        )
        self.assertEqual("vlfm_language_frontier", vlfm["policy"])
        self.assertEqual(list(selected), vlfm["frontier_grid"])

    def test_failed_frontier_goal_is_excluded_and_replanned(self) -> None:
        explored = np.zeros((50, 50), dtype=bool)
        explored[10:40, 10:40] = True
        obstacles = np.zeros_like(explored)
        first = recommend_frontier_goal(
            obstacles=obstacles,
            explored=explored,
            grid_origin=np.asarray([25.0, 25.0]),
            grid_resolution_m=0.10,
            robot_xyt=[0.0, 0.0, 0.0],
            config=FrontierPolicyConfig(min_component_cells=2, max_distance_m=8.0),
        )
        second = recommend_frontier_goal(
            obstacles=obstacles,
            explored=explored,
            grid_origin=np.asarray([25.0, 25.0]),
            grid_resolution_m=0.10,
            robot_xyt=[0.0, 0.0, 0.0],
            excluded_goal_xy=[first["goal_xyt"][:2]],
            goal_exclusion_radius_m=0.75,
            config=FrontierPolicyConfig(min_component_cells=2, max_distance_m=8.0),
        )
        self.assertTrue(first["ok"] and second["ok"], (first, second))
        self.assertGreater(
            np.linalg.norm(
                np.asarray(first["goal_xyt"][:2]) - np.asarray(second["goal_xyt"][:2])
            ),
            0.75,
        )

    def test_inspection_goal_respects_reachable_standoff_band(self) -> None:
        explored = np.zeros((40, 40), dtype=bool)
        explored[5:35, 5:35] = True
        obstacles = np.zeros_like(explored)
        result = recommend_inspection_goal(
            obstacles=obstacles,
            explored=explored,
            grid_origin=np.asarray([20.0, 20.0]),
            grid_resolution_m=0.10,
            robot_xyt=[0.0, 0.0, 0.0],
            object_xy=[1.0, 0.0],
            preferred_standoff_m=0.80,
            min_standoff_m=0.60,
            max_standoff_m=1.00,
        )

        self.assertTrue(result["ok"], result)
        self.assertGreaterEqual(result["actual_standoff_m"], 0.60)
        self.assertLessEqual(result["actual_standoff_m"], 1.00)

    def test_inspection_standoff_uses_large_fixture_footprint(self) -> None:
        explored = np.ones((80, 80), dtype=bool)
        obstacles = np.zeros_like(explored)
        result = recommend_inspection_goal(
            obstacles=obstacles,
            explored=explored,
            grid_origin=np.asarray([40.0, 40.0]),
            grid_resolution_m=0.10,
            robot_xyt=[-2.0, 0.0, 0.0],
            object_xy=[0.0, 0.0],
            object_bbox_min_xy=[-1.0, -0.4],
            object_bbox_max_xy=[1.0, 0.4],
            preferred_standoff_m=0.80,
            min_standoff_m=0.70,
            max_standoff_m=0.90,
        )

        self.assertTrue(result["ok"], result)
        self.assertEqual("fixture_bbox_footprint", result["standoff_reference"])
        self.assertAlmostEqual(result["actual_standoff_m"], 0.80, delta=0.11)

    def test_failed_inspection_viewpoint_is_excluded_on_retry(self) -> None:
        explored = np.ones((80, 80), dtype=bool)
        obstacles = np.zeros_like(explored)
        first = recommend_inspection_goal(
            obstacles=obstacles,
            explored=explored,
            grid_origin=np.asarray([40.0, 40.0]),
            grid_resolution_m=0.10,
            robot_xyt=[-2.0, 0.0, 0.0],
            object_xy=[0.0, 0.0],
            preferred_standoff_m=0.80,
        )
        second = recommend_inspection_goal(
            obstacles=obstacles,
            explored=explored,
            grid_origin=np.asarray([40.0, 40.0]),
            grid_resolution_m=0.10,
            robot_xyt=[-2.0, 0.0, 0.0],
            object_xy=[0.0, 0.0],
            preferred_standoff_m=0.80,
            excluded_goal_xy=[first["goal_xyt"][:2]],
            goal_exclusion_radius_m=0.45,
        )
        self.assertTrue(first["ok"] and second["ok"])
        self.assertGreater(
            np.linalg.norm(np.asarray(first["goal_xyt"][:2]) - np.asarray(second["goal_xyt"][:2])),
            0.45,
        )

    def test_inspection_goal_rejects_viewpoints_occluded_by_wall(self) -> None:
        explored = np.ones((100, 100), dtype=bool)
        obstacles = np.zeros_like(explored)
        # A finite wall can be navigated around, but viewpoints on its left
        # must not be accepted as views of the fixture on its right.
        obstacles[50, 35:66] = True
        result = recommend_inspection_goal(
            obstacles=obstacles,
            visibility_obstacles=obstacles,
            explored=explored,
            grid_origin=np.asarray([50.0, 50.0]),
            grid_resolution_m=0.10,
            robot_xyt=[-2.0, 0.0, 0.0],
            object_xy=[1.5, 0.0],
            object_bbox_min_xy=[1.3, -0.3],
            object_bbox_max_xy=[1.7, 0.3],
            preferred_standoff_m=0.8,
            min_standoff_m=0.6,
            max_standoff_m=1.0,
        )

        self.assertTrue(result["ok"], result)
        self.assertTrue(result["line_of_sight_checked"])
        # The chosen view is on the fixture side of x=0 wall, rather than the
        # closer but visually blocked side reached first from the robot.
        self.assertGreater(result["goal_xyt"][0], 0.0)

    def test_inspection_goal_reports_when_every_view_is_occluded(self) -> None:
        explored = np.ones((80, 80), dtype=bool)
        obstacles = np.zeros_like(explored)
        # Treat the fixture as surrounded by a separate occupied enclosure.
        obstacles[55:66, 55] = True
        obstacles[55:66, 65] = True
        obstacles[55, 55:66] = True
        obstacles[65, 55:66] = True
        result = recommend_inspection_goal(
            obstacles=np.zeros_like(obstacles),
            visibility_obstacles=obstacles,
            explored=explored,
            grid_origin=np.asarray([40.0, 40.0]),
            grid_resolution_m=0.10,
            robot_xyt=[0.0, 0.0, 0.0],
            object_xy=[2.0, 2.0],
            object_bbox_min_xy=[1.8, 1.8],
            object_bbox_max_xy=[2.2, 2.2],
            preferred_standoff_m=0.8,
            min_standoff_m=0.6,
            max_standoff_m=1.0,
        )

        self.assertFalse(result["ok"])
        self.assertEqual(
            "no_reachable_fixture_view_with_line_of_sight", result["reason"]
        )

    def test_inspection_goal_requires_fixture_surface_in_camera_view(self) -> None:
        explored = np.ones((100, 100), dtype=bool)
        obstacles = np.zeros_like(explored)
        intrinsics = np.asarray([[320.0, 0.0, 320.0], [0.0, 320.0, 180.0], [0.0, 0.0, 1.0]])
        t_base_camera = np.eye(4, dtype=np.float64)
        t_base_camera[:3, :3] = np.asarray(
            [[0.0, 0.0, 1.0], [-1.0, 0.0, 0.0], [0.0, -1.0, 0.0]]
        )
        t_base_camera[:3, 3] = [0.0, 0.0, 1.2]
        result = recommend_inspection_goal(
            obstacles=obstacles,
            explored=explored,
            grid_origin=np.asarray([50.0, 50.0]),
            grid_resolution_m=0.10,
            robot_xyt=[0.0, 0.0, 0.0],
            object_xy=[2.0, 0.0],
            object_bbox_min_xy=[1.5, -0.4],
            object_bbox_max_xy=[2.5, 0.4],
            preferred_standoff_m=1.0,
            min_standoff_m=0.7,
            max_standoff_m=1.5,
            fixture={
                "object_id": "table_1",
                "class_name": "table",
                "bbox_min": [1.5, -0.4, 0.0],
                "bbox_max": [2.5, 0.4, 0.8],
            },
            camera=CameraModel(640, 360, intrinsics, t_base_camera, image_margin_ratio=0.05),
            required_surface_coverage=0.80,
            min_projected_support_area_ratio=0.02,
        )
        self.assertTrue(result["ok"], result)
        self.assertTrue(result["camera_coverage_checked"])
        self.assertGreaterEqual(result["predicted_surface_coverage"], 0.80)
        self.assertGreaterEqual(result["predicted_projected_support_area_ratio"], 0.02)
        self.assertTrue(all(np.isfinite(item["score"]) for item in result["candidate_viewpoints"]))

    def test_inspection_goal_rejects_view_that_is_too_small_in_image(self) -> None:
        explored = np.ones((100, 100), dtype=bool)
        obstacles = np.zeros_like(explored)
        intrinsics = np.asarray(
            [[320.0, 0.0, 320.0], [0.0, 320.0, 180.0], [0.0, 0.0, 1.0]]
        )
        t_base_camera = np.eye(4, dtype=np.float64)
        t_base_camera[:3, :3] = np.asarray(
            [[0.0, 0.0, 1.0], [-1.0, 0.0, 0.0], [0.0, -1.0, 0.0]]
        )
        t_base_camera[:3, 3] = [0.0, 0.0, 1.2]
        result = recommend_inspection_goal(
            obstacles=obstacles,
            explored=explored,
            grid_origin=np.asarray([50.0, 50.0]),
            grid_resolution_m=0.10,
            robot_xyt=[0.0, 0.0, 0.0],
            object_xy=[2.0, 0.0],
            object_bbox_min_xy=[1.5, -0.4],
            object_bbox_max_xy=[2.5, 0.4],
            preferred_standoff_m=1.0,
            min_standoff_m=0.7,
            max_standoff_m=1.5,
            fixture={
                "object_id": "table_1",
                "class_name": "table",
                "bbox_min": [1.5, -0.4, 0.0],
                "bbox_max": [2.5, 0.4, 0.8],
            },
            camera=CameraModel(
                640, 360, intrinsics, t_base_camera, image_margin_ratio=0.05
            ),
            required_surface_coverage=0.80,
            min_projected_support_area_ratio=0.95,
        )
        self.assertFalse(result["ok"])
        self.assertEqual(
            "no_reachable_camera_view_with_required_projected_area", result["reason"]
        )
        self.assertLess(result["best_projected_support_area_ratio"], 0.95)
        self.assertTrue(result["best_line_of_sight_valid"])
        self.assertTrue(result["best_coverage_valid"])
        self.assertFalse(result["best_projected_area_valid"])
        self.assertEqual(
            result["best_actual_standoff_m"],
            result["best_candidate"]["actual_standoff_m"],
        )
        self.assertEqual(
            0, result["candidate_filter_counts"]["contract_valid_count"]
        )


if __name__ == "__main__":
    unittest.main()
