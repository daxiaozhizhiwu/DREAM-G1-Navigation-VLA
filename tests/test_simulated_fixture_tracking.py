from __future__ import annotations

import sys
import json
import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))

from live_simulated_dream_mapping import (  # noqa: E402
    GracefulStopRequested,
    STOP_SIGNAL,
    already_visited_fixture,
    associate_fixture_tracks,
    build_frontier_graph_uncertainty_anchors,
    build_rerun_relation_graph_snapshot,
    build_rerun_relation_hierarchy_layout,
    canonicalize_fixture_lifecycle_state,
    canonicalize_online_fine_feedback,
    confirmed_fixture_tracks,
    current_known_inspection_fixture_ids,
    defer_transient_fixture_planning_retry,
    durable_fixture_lifecycle_ids,
    filter_cross_class_fixture_conflicts,
    fixture_bbox_association_evidence,
    frontier_guidance_decision_record,
    fixture_inspection_planning_variants,
    fixture_target_uncertainty_breakdown,
    fuse_rgbd_vertical_obstacles_into_lidar_grid,
    load_algorithmic_inspection_captures,
    load_online_fine_completed_parent_ids,
    load_online_fine_parent_feedback,
    load_online_fine_tracks,
    latest_inspection_capture_contract,
    make_rerun_navigation_queue_markdown,
    merge_display_fine_tracks,
    next_fixture_viewpoint_attempt_index,
    online_fixture_graph,
    parse_mutually_exclusive_fixture_pairs,
    pending_fixture_inspection_candidates,
    persistent_fixture_track_ids,
    plan_fixture_planning_exhaustion_failure,
    plan_online_fine_failure_transitions,
    register_fixture_inspection_failure,
    rank_pending_fixture_targets,
    render_rerun_relation_hierarchy,
    resolve_fixture_inspection_classes,
    semantic_fixture_candidates,
    semantic_map_visualization_layers,
    strong_same_class_containment_evidence,
    suppress_late_enclosing_fixture_candidates,
    wait_for_frame_marker,
)


class _FakeSemanticMemory:
    def __init__(
        self,
        points: np.ndarray,
        source_obs_ids: np.ndarray | None = None,
    ) -> None:
        self._points = torch.as_tensor(points, dtype=torch.float32)
        if source_obs_ids is not None:
            self._obs_counts = torch.as_tensor(source_obs_ids, dtype=torch.int32)

    def get_pointcloud(self):
        return self._points, None, None, None


class _FakeVoxelMap:
    def __init__(
        self,
        points: np.ndarray,
        scores: dict[str, np.ndarray],
        source_obs_ids: np.ndarray | None = None,
    ) -> None:
        self.semantic_memory = _FakeSemanticMemory(points, source_obs_ids)
        self._scores = scores

    def find_alignment_over_model(self, class_name: str):
        return torch.as_tensor(self._scores[class_name], dtype=torch.float32)


class SimulatedFixtureTrackingTest(unittest.TestCase):
    def tearDown(self) -> None:
        STOP_SIGNAL.update({"requested": False, "name": None})

    def test_graph_conditioned_fixture_ranking_differs_from_geometry_only(
        self,
    ) -> None:
        near_stable = {
            "object_id": "near_stable",
            "class_name": "bed",
            "center": [1.0, 0.0, 0.5],
            "existence_probability": 0.98,
            "class_probabilities": {"bed": 0.98, "table": 0.02},
            "mean_score_margin": 0.08,
            "parent_probabilities": {"floor_0": 1.0},
            "position_std_m": [0.01, 0.01, 0.0],
            "seen_checks": 6,
            "last_seen_frame": 100,
        }
        far_uncertain = {
            "object_id": "far_uncertain",
            "class_name": "table",
            "center": [4.0, 0.0, 0.5],
            "existence_probability": 0.52,
            "class_probabilities": {"table": 0.52, "desk": 0.48},
            "mean_score_margin": 0.002,
            "parent_probabilities": {"floor_0": 0.55, "room_1": 0.45},
            "position_std_m": [0.40, 0.35, 0.05],
            "seen_checks": 1,
            "last_seen_frame": 20,
        }
        candidates = [near_stable, far_uncertain]

        pbd_ranked = rank_pending_fixture_targets(
            candidates,
            robot_xy=[0.0, 0.0],
            current_frame=100,
            policy="dream",
        )
        geometry_ranked = rank_pending_fixture_targets(
            candidates,
            robot_xy=[0.0, 0.0],
            current_frame=100,
            policy="geometry_only",
        )
        uncertainty_ranked = rank_pending_fixture_targets(
            candidates,
            robot_xy=[0.0, 0.0],
            current_frame=100,
            policy="uncertainty_only",
        )

        self.assertEqual("far_uncertain", pbd_ranked[0]["object_id"])
        self.assertEqual("near_stable", geometry_ranked[0]["object_id"])
        self.assertEqual("far_uncertain", uncertainty_ranked[0]["object_id"])
        self.assertNotIn("fixture_target_ranking", near_stable)
        self.assertNotIn("fixture_target_ranking", far_uncertain)
        self.assertGreater(
            pbd_ranked[0]["fixture_target_ranking"]["uncertainty"][
                "total_uncertainty"
            ],
            pbd_ranked[1]["fixture_target_ranking"]["uncertainty"][
                "total_uncertainty"
            ],
        )
        self.assertEqual(
            0.0,
            geometry_ranked[0]["fixture_target_ranking"]["uncertainty_weight"],
        )
        self.assertEqual(
            1.0,
            uncertainty_ranked[0]["fixture_target_ranking"][
                "uncertainty_weight"
            ],
        )
        self.assertEqual(
            0.0,
            uncertainty_ranked[0]["fixture_target_ranking"][
                "distance_weight"
            ],
        )

    def test_fixture_ranking_is_independent_of_ground_truth_fields(self) -> None:
        candidate = {
            "object_id": "fixture_1",
            "class_name": "table",
            "center": [2.0, 1.0, 0.5],
            "existence_probability": 0.75,
            "class_probabilities": {"table": 0.70, "desk": 0.30},
            "mean_score_margin": 0.01,
            "parent_probabilities": {"floor_0": 1.0},
            "position_std_m": [0.10, 0.05, 0.01],
            "seen_checks": 3,
            "last_seen_frame": 80,
        }
        poisoned = {
            **candidate,
            "ground_truth_class": "bed",
            "ground_truth_object_id": "simulator/private/42",
            "gt_match_distance_m": 0.0,
        }

        plain = fixture_target_uncertainty_breakdown(
            candidate,
            current_frame=100,
        )
        with_gt_fields = fixture_target_uncertainty_breakdown(
            poisoned,
            current_frame=100,
        )
        plain_ranked = rank_pending_fixture_targets(
            [candidate],
            robot_xy=[0.0, 0.0],
            current_frame=100,
            policy="dream",
        )
        poisoned_ranked = rank_pending_fixture_targets(
            [poisoned],
            robot_xy=[0.0, 0.0],
            current_frame=100,
            policy="dream",
        )

        self.assertEqual(plain, with_gt_fields)
        self.assertEqual(
            plain_ranked[0]["fixture_target_ranking"],
            poisoned_ranked[0]["fixture_target_ranking"],
        )
        self.assertFalse(plain["ground_truth_used"])
        self.assertTrue(
            all("ground_truth" not in field for field in plain["input_fields"])
        )

    def test_frontier_graph_anchors_are_independent_of_ground_truth_fields(
        self,
    ) -> None:
        online_track = {
            "object_id": "table_1",
            "class_name": "table",
            "center": [2.0, 1.0, 0.5],
            "memory_state": "hypothesis",
            "existence_probability": 0.55,
            "class_probabilities": {"table": 0.55, "desk": 0.45},
            "mean_score_margin": 0.003,
            "parent_probabilities": {"floor_0": 0.60, "room_1": 0.40},
            "position_std_m": [0.20, 0.10, 0.02],
            "seen_checks": 2,
            "last_seen_frame": 80,
        }
        poisoned_track = {
            **online_track,
            "ground_truth_class": "bed",
            "ground_truth_object_id": "simulator/private/42",
            "gt_match_distance_m": 0.0,
            "simulator_object_handle": "/World/private/42",
        }

        plain = build_frontier_graph_uncertainty_anchors(
            [online_track],
            current_frame=100,
        )
        poisoned = build_frontier_graph_uncertainty_anchors(
            [poisoned_track],
            current_frame=100,
        )

        self.assertEqual(plain, poisoned)
        self.assertEqual(1, len(plain))
        self.assertEqual("table_1", plain[0]["anchor_id"])
        self.assertEqual([2.0, 1.0], plain[0]["center_xy"])
        self.assertFalse(plain[0]["ground_truth_used"])
        self.assertTrue(
            all(
                "ground_truth" not in field
                and "simulator" not in field
                and not field.startswith("gt_")
                for field in plain[0]["source_fields"]
            )
        )

    def test_frontier_graph_anchors_exclude_resolved_lifecycle_states(
        self,
    ) -> None:
        def track(object_id: str, **overrides):
            value = {
                "object_id": object_id,
                "class_name": "table",
                "center": [1.0, 2.0, 0.5],
                "memory_state": "hypothesis",
                "existence_probability": 0.55,
                "class_probabilities": {"table": 0.55, "desk": 0.45},
                "mean_score_margin": 0.003,
                "parent_probabilities": {"floor_0": 1.0},
                "position_std_m": [0.10, 0.10, 0.01],
                "seen_checks": 2,
                "last_seen_frame": 80,
            }
            value.update(overrides)
            return value

        tracks = [
            track("eligible"),
            track("removed", memory_state="removed"),
            track("semantic_rejected", semantic_state="rejected"),
            track("visited"),
            track("completed"),
            track("rejected"),
            track("in_progress"),
            track("active"),
            track("missing_center", center=None),
            track("nonfinite_center", center=[np.nan, 0.0, 0.5]),
        ]

        anchors = build_frontier_graph_uncertainty_anchors(
            tracks,
            current_frame=100,
            visited_fixture_ids={"visited"},
            completed_fixture_ids={"completed"},
            rejected_fixture_ids={"rejected"},
            in_progress_fixture_ids={"in_progress"},
            active_fixture_id="active",
        )

        self.assertEqual(["eligible"], [item["anchor_id"] for item in anchors])

    def test_frontier_guidance_decision_audits_graph_changed_argmax(
        self,
    ) -> None:
        anchors = [
            {
                "anchor_id": "table_1",
                "center_xy": [3.0, 1.0],
                "uncertainty": 0.8,
                "ground_truth_used": False,
            }
        ]
        result = {
            "goal_id": "frontier:40:1.000:2.000",
            "policy": "dream_occupancy_frontier",
            "frontier_grid": [10, 20],
            "graph_guidance_active": True,
            "graph_uncertainty_score": 0.75,
            "geometry_argmax_frontier_grid": [4, 5],
            "guided_argmax_frontier_grid": [10, 20],
            "frontier_candidates": [
                {
                    "frontier_grid": [10, 20],
                    "frontier_point_xy": [1.0, 2.0],
                    "geometry_score": 0.50,
                    "graph_uncertainty_score": 0.75,
                    "selection_score": 0.61,
                    "selection_terms": {
                        "graph_guidance_weight": 0.35
                    },
                    "dominant_anchor": {
                        "anchor_id": "table_1",
                        "ground_truth_used": False,
                    },
                },
                {
                    "frontier_grid": [4, 5],
                    "frontier_point_xy": [0.4, 0.5],
                    "geometry_score": 0.90,
                    "graph_uncertainty_score": 0.0,
                    "selection_score": 0.58,
                },
            ],
        }

        record = frontier_guidance_decision_record(
            result,
            frame_count=40,
            obs_id=39,
            anchors=anchors,
            graph_guidance_weight=0.35,
            graph_influence_radius_m=2.5,
            geometry_counterfactual={
                "ok": True,
                "frontier_grid": [4, 5],
                "goal_grid": [3, 4],
                "goal_xyt": [0.3, 0.4, 0.0],
            },
        )

        self.assertTrue(record["graph_guidance_active"])
        self.assertEqual(0.75, record["graph_uncertainty_score"])
        self.assertEqual([4, 5], record["geometry_argmax"]["frontier_grid"])
        self.assertEqual([10, 20], record["guided_argmax"]["frontier_grid"])
        self.assertTrue(record["ranking_argmax_changed_by_graph"])
        self.assertTrue(record["selection_changed_by_graph"])
        self.assertFalse(record["issued_as_navigation_command"])
        self.assertFalse(record["executed_selection_changed_by_graph"])
        self.assertFalse(record["ground_truth_used"])
        self.assertEqual(
            0.75,
            record["candidates"][0]["graph_uncertainty_score"],
        )

    def test_late_enclosing_blob_does_not_create_a_third_fixture(self) -> None:
        tracks = [
            {
                "object_id": "bed_1",
                "class_name": "bed",
                "center": [-1.7, -2.3, 0.5],
                "bbox_min": [-2.3, -3.2, 0.1],
                "bbox_max": [-0.9, -1.4, 0.9],
                "seen_checks": 4,
                "first_seen_frame": 160,
            },
            {
                "object_id": "bed_2",
                "class_name": "bed",
                "center": [-1.7, -0.4, 0.5],
                "bbox_min": [-2.3, -1.3, 0.1],
                "bbox_max": [-1.0, 0.5, 0.9],
                "seen_checks": 3,
                "first_seen_frame": 220,
            },
        ]
        giant = {
            "class_name": "bed",
            "center": [-1.1, -1.4, 0.5],
            "bbox_min": [-2.4, -3.4, 0.1],
            "bbox_max": [0.7, 0.7, 0.9],
        }
        audit: list[dict] = []

        kept = suppress_late_enclosing_fixture_candidates(
            [giant],
            tracks,
            frame_count=420,
            audit=audit,
        )

        self.assertEqual([], kept)
        self.assertEqual(1, len(audit))
        self.assertEqual(
            ["bed_1", "bed_2"],
            [
                item["object_id"]
                for item in audit[0]["contained_tracks"][:2]
            ],
        )
        self.assertFalse(audit[0]["ground_truth_used"])

    def test_single_older_overlap_does_not_suppress_legitimate_fixture(self) -> None:
        tracks = [
            {
                "object_id": "table_1",
                "class_name": "table",
                "center": [0.0, 0.0, 0.5],
                "bbox_min": [-0.5, -0.5, 0.1],
                "bbox_max": [0.5, 0.5, 0.9],
                "seen_checks": 4,
            }
        ]
        candidate = {
            "class_name": "table",
            "center": [0.6, 0.0, 0.5],
            "bbox_min": [-0.6, -0.6, 0.1],
            "bbox_max": [1.8, 0.6, 0.9],
        }
        self.assertEqual(
            [candidate],
            suppress_late_enclosing_fixture_candidates(
                [candidate],
                tracks,
                frame_count=100,
            ),
        )

    def test_rgbd_vertical_obstacle_blocks_lidar_underpass(self) -> None:
        lidar_obstacles = np.zeros((20, 20), dtype=bool)
        lidar_explored = np.ones((20, 20), dtype=bool)
        rgbd_obstacles = np.zeros((10, 10), dtype=bool)
        rgbd_obstacles[5, 5] = True

        fused, explored, projected, report = (
            fuse_rgbd_vertical_obstacles_into_lidar_grid(
                lidar_obstacles=lidar_obstacles,
                lidar_explored=lidar_explored,
                lidar_grid_origin=np.asarray([10.0, 10.0]),
                lidar_resolution_m=0.05,
                rgbd_obstacles=rgbd_obstacles,
                # SparseVoxelMap uses an XYZ origin although this projection
                # consumes only its planar XY coordinates.
                rgbd_grid_origin=np.asarray([5.0, 5.0, 5.0]),
                rgbd_resolution_m=0.10,
            )
        )

        self.assertTrue(fused[10, 10])
        self.assertTrue(explored[10, 10])
        self.assertGreaterEqual(np.count_nonzero(projected), 9)
        self.assertGreater(report["rgbd_added_obstacle_cells"], 0)
        self.assertFalse(report["ground_truth_used"])

    def test_ids_survive_candidate_order_change(self) -> None:
        tracks: list[dict] = []
        first = [
            {"class_name": "shelf", "center": [0.0, 0.0, 0.5], "confidence": 0.8},
            {"class_name": "shelf", "center": [1.0, 0.0, 0.5], "confidence": 0.7},
        ]
        associate_fixture_tracks(first, tracks, 0.6, frame_count=20)
        self.assertEqual(["shelf_1", "shelf_2"], [item["object_id"] for item in tracks])

        second = [
            {"class_name": "shelf", "center": [1.04, 0.0, 0.5], "confidence": 0.9},
            {"class_name": "shelf", "center": [0.03, 0.0, 0.5], "confidence": 0.6},
        ]
        associated = associate_fixture_tracks(second, tracks, 0.6, frame_count=40)
        self.assertEqual("shelf_2", associated[0]["object_id"])
        self.assertEqual("shelf_1", associated[1]["object_id"])
        self.assertEqual(2, len(tracks))
        self.assertTrue(all(item["seen_checks"] == 2 for item in tracks))

    def test_inspection_planning_uses_robust_history_after_fused_bbox_expands(
        self,
    ) -> None:
        candidate = {
            "object_id": "bed_2",
            "class_name": "bed",
            "center": [-1.55, -1.95, 0.50],
            "bbox_min": [-2.30, -3.32, 0.09],
            "bbox_max": [0.00, -0.39, 1.20],
            "last_seen_frame": 420,
            "position_history": [
                {
                    "frame": frame,
                    "center": center,
                    "bbox_min": bbox_min,
                    "bbox_max": bbox_max,
                }
                for frame, center, bbox_min, bbox_max in [
                    (
                        60,
                        [-1.54, -2.11, 0.47],
                        [-2.30, -3.03, 0.20],
                        [-0.50, -1.23, 1.14],
                    ),
                    (
                        100,
                        [-1.88, -2.38, 0.50],
                        [-2.30, -3.32, 0.20],
                        [-1.14, -1.23, 1.14],
                    ),
                    (
                        200,
                        [-1.75, -2.52, 0.58],
                        [-2.30, -3.32, 0.27],
                        [-0.83, -1.48, 1.22],
                    ),
                    (
                        280,
                        [-1.01, -2.07, 0.46],
                        [-2.30, -3.32, 0.11],
                        [-0.12, -1.33, 1.14],
                    ),
                    (
                        380,
                        [-1.88, -2.06, 0.50],
                        [-2.30, -3.32, 0.11],
                        [-0.89, -1.53, 1.15],
                    ),
                    (
                        420,
                        [-1.59, -1.94, 0.50],
                        [-2.30, -3.32, 0.09],
                        [0.00, -0.39, 1.20],
                    ),
                ]
            ],
        }

        variants = fixture_inspection_planning_variants(candidate)

        self.assertGreaterEqual(len(variants), 2)
        self.assertEqual(
            "current_fused_fixture_bbox",
            variants[0]["inspection_planning_footprint"]["source"],
        )
        robust = variants[1]
        self.assertEqual(
            "robust_position_history_bbox",
            robust["inspection_planning_footprint"]["source"],
        )
        current_extent = np.asarray(candidate["bbox_max"])[:2] - np.asarray(
            candidate["bbox_min"]
        )[:2]
        robust_extent = np.asarray(robust["bbox_max"])[:2] - np.asarray(
            robust["bbox_min"]
        )[:2]
        self.assertLess(float(np.prod(robust_extent)), float(np.prod(current_extent)))
        self.assertEqual(candidate["bbox_min"], robust["world_model_bbox_min"])
        self.assertEqual(candidate["bbox_max"], robust["world_model_bbox_max"])
        self.assertFalse(
            robust["inspection_planning_footprint"]["ground_truth_used"]
        )

    def test_transient_unreachable_fixture_planning_is_rate_limited(self) -> None:
        deferred_until: dict[str, int] = {}
        candidate = {"object_id": "bed_1", "class_name": "bed"}
        audit = defer_transient_fixture_planning_retry(
            frame_count=383,
            candidate=candidate,
            recommendation={
                "ok": False,
                "reason": "no_reachable_camera_view_with_required_coverage",
            },
            deferred_until_frame=deferred_until,
            retry_interval_frames=20,
        )

        self.assertEqual(403, deferred_until["bed_1"])
        self.assertEqual(403, audit["deferred_until_frame"])
        self.assertTrue(audit["semantic_target_retained"])
        self.assertFalse(audit["failure_budget_consumed"])
        self.assertFalse(audit["ground_truth_used"])
        self.assertIsNone(
            defer_transient_fixture_planning_retry(
                frame_count=384,
                candidate=candidate,
                recommendation={"ok": True},
                deferred_until_frame=deferred_until,
                retry_interval_frames=20,
            )
        )
        self.assertEqual(403, deferred_until["bed_1"])

    def test_repeated_fixture_source_evidence_does_not_confirm_or_refresh(self) -> None:
        tracks: list[dict] = []
        first = {
            "class_name": "shelf",
            "center": [0.0, 0.0, 0.5],
            "confidence": 0.8,
            "source_obs_ids": [4, 10],
            "latest_source_obs_id": 10,
        }
        associate_fixture_tracks([first], tracks, 0.6, frame_count=20)

        repeated = {
            **first,
            "center": [0.2, 0.0, 0.5],
            "confidence": 0.9,
        }
        associate_fixture_tracks([repeated], tracks, 0.6, frame_count=40)
        self.assertEqual(1, tracks[0]["seen_checks"])
        self.assertEqual(20, tracks[0]["last_seen_frame"])
        self.assertEqual([0.0, 0.0, 0.5], tracks[0]["center"])

        fresh = {
            **repeated,
            "source_obs_ids": [4, 10, 37],
            "latest_source_obs_id": 37,
        }
        associate_fixture_tracks([fresh], tracks, 0.6, frame_count=60)
        self.assertEqual(2, tracks[0]["seen_checks"])
        self.assertEqual(60, tracks[0]["last_seen_frame"])
        self.assertEqual(37, tracks[0]["latest_source_obs_id"])
        self.assertEqual([4, 10, 37], tracks[0]["source_obs_ids"])

    def test_revisit_global_merge_deduplicates_late_table_track(self) -> None:
        tracks: list[dict] = []
        aliases: dict[str, str] = {}
        audit: list[dict] = []
        first = {
            "class_name": "table",
            "center": [0.0, 0.0, 0.45],
            "bbox_min": [-0.6, -0.5, 0.0],
            "bbox_max": [0.6, 0.5, 0.9],
            "confidence": 0.8,
            "num_points": 120,
            "source_obs_ids": [10, 20],
            "latest_source_obs_id": 20,
        }
        associate_fixture_tracks(
            [first],
            tracks,
            0.2,
            frame_count=20,
            aliases=aliases,
            alias_audit=audit,
            revisit_merge_classes={"table"},
        )
        late_duplicate = {
            **first,
            "center": [0.45, 0.0, 0.45],
            "bbox_min": [-0.15, -0.5, 0.0],
            "bbox_max": [1.05, 0.5, 0.9],
            "source_obs_ids": [20, 30],
            "latest_source_obs_id": 30,
        }
        associate_fixture_tracks(
            [late_duplicate],
            tracks,
            0.1,
            frame_count=100,
            aliases=aliases,
            alias_audit=audit,
            revisit_merge_classes={"table"},
            revisit_merge_max_history_distance_m=0.5,
        )

        self.assertEqual(1, len(tracks))
        self.assertEqual("table_1", tracks[0]["object_id"])
        self.assertEqual("table_1", aliases["table_2"])
        revisit = [
            item
            for item in audit
            if item.get("policy", "").startswith("revisit_global_merge")
        ]
        self.assertEqual(1, len(revisit))
        self.assertGreaterEqual(revisit[0]["iou_3d"], 0.25)
        self.assertEqual([10, 20, 30], tracks[0]["source_obs_ids"])

    def test_same_check_source_fragments_increment_seen_checks_once(self) -> None:
        tracks: list[dict] = []
        initial = {
            "class_name": "shelf",
            "center": [0.0, 0.0, 0.5],
            "bbox_min": [-1.0, -1.0, 0.0],
            "bbox_max": [1.0, 1.0, 1.0],
            "confidence": 0.8,
            "num_points": 100,
            "source_obs_ids": [10],
            "latest_source_obs_id": 10,
        }
        associate_fixture_tracks([initial], tracks, 0.6, frame_count=20)

        observations = [
            {
                **initial,
                "source_obs_ids": [10, 30],
                "latest_source_obs_id": 30,
            },
            {
                **initial,
                "center": [0.05, 0.05, 0.5],
                "bbox_min": [-0.2, -0.2, 0.1],
                "bbox_max": [0.2, 0.2, 0.9],
                "num_points": 20,
                "source_obs_ids": [31],
                "latest_source_obs_id": 31,
            },
        ]
        associate_fixture_tracks(observations, tracks, 0.6, frame_count=40)

        self.assertEqual(2, tracks[0]["seen_checks"])
        self.assertEqual(40, tracks[0]["last_seen_frame"])
        self.assertEqual(2, tracks[0]["same_frame_fragment_count"])
        self.assertEqual(31, tracks[0]["latest_source_obs_id"])
        self.assertEqual([10, 30, 31], tracks[0]["source_obs_ids"])

    def test_split_prior_prevents_adjacent_fixtures_remerging_into_broad_track(self) -> None:
        tracks: list[dict] = []
        broad_initial = {
            "class_name": "table",
            "center": [0.0, 0.0, 0.45],
            "bbox_min": [-0.6, -2.0, 0.0],
            "bbox_max": [0.6, 2.0, 0.85],
            "confidence": 0.8,
            "num_points": 300,
            "source_obs_ids": [10],
            "latest_source_obs_id": 10,
        }
        associate_fixture_tracks(
            [broad_initial],
            tracks,
            0.8,
            frame_count=20,
            single_candidate_per_track_classes={"table"},
        )

        split_observations = [
            {
                **broad_initial,
                "center": [0.0, -1.0, 0.45],
                "bbox_min": [-0.6, -1.6, 0.0],
                "bbox_max": [0.6, -0.4, 0.85],
                "num_points": 160,
                "source_obs_ids": [10, 30],
                "latest_source_obs_id": 30,
            },
            {
                **broad_initial,
                "center": [0.0, 1.0, 0.45],
                "bbox_min": [-0.6, 0.4, 0.0],
                "bbox_max": [0.6, 1.6, 0.85],
                "num_points": 160,
                "source_obs_ids": [10, 31],
                "latest_source_obs_id": 31,
            },
        ]
        associated = associate_fixture_tracks(
            split_observations,
            tracks,
            0.8,
            frame_count=40,
            single_candidate_per_track_classes={"table"},
        )

        self.assertEqual(2, len(tracks))
        self.assertEqual({"table_1", "table_2"}, {x["object_id"] for x in associated})
        self.assertTrue(all(x.get("same_frame_fragment_count", 1) == 1 for x in tracks))

    def test_historical_overlap_cannot_bridge_distant_neighbor_fixture(self) -> None:
        tracks: list[dict] = []
        first_bed = {
            "class_name": "bed",
            "center": [-2.055, -0.223, 0.529],
            "bbox_min": [-2.303, -1.070, 0.039],
            "bbox_max": [-0.676, 0.832, 1.500],
            "confidence": 0.14,
            "num_points": 240,
            "source_obs_ids": [10, 20, 30],
            "latest_source_obs_id": 30,
        }
        associate_fixture_tracks(
            [first_bed],
            tracks,
            0.8,
            frame_count=30,
            single_candidate_per_track_classes={"bed"},
        )

        # This is the real hotel failure shape: a neighboring bed observation
        # overlaps the tail of the previous bbox, but its center is 1.96 m away.
        neighboring_bed = {
            **first_bed,
            "center": [-0.095, -0.295, 0.343],
            "bbox_min": [-1.562, -1.079, -0.004],
            "bbox_max": [0.378, 0.533, 0.606],
            "source_obs_ids": [88, 89, 90, 97],
            "latest_source_obs_id": 97,
        }
        associated = associate_fixture_tracks(
            [neighboring_bed],
            tracks,
            0.8,
            frame_count=100,
            single_candidate_per_track_classes={"bed"},
        )

        self.assertEqual(2, len(tracks))
        self.assertEqual("bed_2", associated[0]["object_id"])
        original = next(item for item in tracks if item["object_id"] == "bed_1")
        self.assertEqual(30, original["last_seen_frame"])
        self.assertEqual(
            [[-2.055, -0.223, 0.529]],
            [
                [round(value, 3) for value in item["center"]]
                for item in original["position_history"]
            ],
        )

    def test_capture_contract_is_bound_to_goal_and_source_frame(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            index = Path(temporary) / "index.json"
            index.write_text(
                json.dumps(
                    {
                        "captures": [
                            {
                                "capture_id": "old",
                                "source_frame": 8,
                                "target_object_id": "bed_1",
                                "navigation_command": {"goal_id": "bed_1:viewpoint:1"},
                                "support_view_contract": {"passed": True},
                            },
                            {
                                "capture_id": "wrong_goal",
                                "source_frame": 24,
                                "target_object_id": "bed_1",
                                "navigation_command": {"goal_id": "bed_1:viewpoint:1"},
                                "support_view_contract": {"passed": True},
                            },
                            {
                                "capture_id": "current",
                                "source_frame": 31,
                                "target_object_id": "bed_1",
                                "navigation_command": {"goal_id": "bed_1:viewpoint:2"},
                                "support_view_contract": {"passed": True},
                            },
                        ]
                    }
                ),
                encoding="utf-8",
            )
            contract = latest_inspection_capture_contract(
                index,
                "bed_1",
                goal_id="bed_1:viewpoint:2",
                minimum_source_frame=20,
            )
            self.assertEqual("current", contract["capture_id"])
            self.assertEqual(31, contract["source_frame"])
            self.assertIsNone(
                latest_inspection_capture_contract(
                    index,
                    "bed_1",
                    goal_id="bed_1:viewpoint:3",
                    minimum_source_frame=20,
                )
            )

    def test_online_fine_feedback_and_capture_loaders_reject_ground_truth(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            handoff = root / "online_fine_tracks_latest.json"
            handoff.write_text(
                json.dumps(
                    {
                        "completed_parent_ids": ["bed_1"],
                        "failed_parent_ids": ["shelf_5"],
                        "failed_parent_evidence": [
                            {
                                "target_id": "shelf_5",
                                "capture_id": "capture_shelf",
                                "status": "failed",
                            }
                        ],
                        "in_progress_parent_ids": ["table_1"],
                        "ground_truth_used": False,
                    }
                ),
                encoding="utf-8",
            )
            feedback = load_online_fine_parent_feedback(handoff)
            self.assertEqual({"bed_1"}, feedback["completed_parent_ids"])
            self.assertEqual({"shelf_5"}, feedback["failed_parent_ids"])
            self.assertEqual({"table_1"}, feedback["in_progress_parent_ids"])
            self.assertEqual("capture_shelf", feedback["failed_parent_evidence"][0]["capture_id"])

            capture_index = root / "index.json"
            capture_index.write_text(
                json.dumps(
                    {
                        "ground_truth_used": False,
                        "captures": [
                            {
                                "capture_id": "capture_shelf",
                                "ground_truth_used": False,
                            },
                            {
                                "capture_id": "gt_capture",
                                "ground_truth_used": True,
                            },
                        ],
                    }
                ),
                encoding="utf-8",
            )
            self.assertEqual(
                ["capture_shelf"],
                [
                    item["capture_id"]
                    for item in load_algorithmic_inspection_captures(capture_index)
                ],
            )

            handoff.write_text(
                json.dumps({"ground_truth_used": True}), encoding="utf-8"
            )
            capture_index.write_text(
                json.dumps({"ground_truth_used": True, "captures": []}),
                encoding="utf-8",
            )
            self.assertEqual(set(), load_online_fine_parent_feedback(handoff)["completed_parent_ids"])
            self.assertEqual([], load_algorithmic_inspection_captures(capture_index))

    def test_online_fine_terminal_failure_reopens_once_and_completed_wins(self) -> None:
        visited = [
            {
                "object_id": "shelf_5",
                "class_name": "shelf",
                "center": [-3.2, 3.4, 0.8],
            },
            {
                "object_id": "bed_2",
                "class_name": "bed",
                "center": [1.0, 1.0, 0.5],
            },
        ]
        capture = {
            "capture_id": "capture_000353_shelf_5",
            "source_frame": 353,
            "target_object_id": "shelf_5",
            "target_object": dict(visited[0]),
            "navigation_command": {
                "goal_id": "shelf_5:viewpoint:2",
                "goal_xyt": [-2.6, 4.55, -2.07],
            },
            "support_view_contract": {"passed": True},
            "ground_truth_used": False,
        }
        failures = [
            {
                "target_id": "shelf_5",
                "capture_id": "capture_old_shelf_5",
                "source_frame": 300,
                "goal_id": "shelf_5:viewpoint:1",
                "status": "failed",
            },
            {
                "target_id": "shelf_5",
                "capture_id": "capture_000353_shelf_5",
                "source_frame": 353,
                "goal_id": "shelf_5:viewpoint:2",
                "status": "failed",
                "error": "support-anchor contract failed",
            },
            {
                "target_id": "bed_2",
                "capture_id": "capture_bed_retry",
                "source_frame": 360,
                "goal_id": "bed_2:viewpoint:2",
                "status": "failed",
            },
            {
                "target_id": "table_1",
                "capture_id": "capture_table_old",
                "source_frame": 340,
                "goal_id": "table_1:viewpoint:1",
                "status": "failed",
            },
        ]
        transition = plan_online_fine_failure_transitions(
            completed_parent_ids={"bed_2"},
            failed_parent_ids={"shelf_5", "bed_2", "table_1"},
            failed_parent_evidence=failures,
            in_progress_parent_ids={"table_1"},
            visited_fixtures=visited,
            inspection_captures=[capture],
            consumed_failure_ids=set(),
        )

        self.assertEqual(1, len(transition["actions"]))
        action = transition["actions"][0]
        self.assertEqual("capture_000353_shelf_5", action["capture_id"])
        np.testing.assert_allclose([-2.6, 4.55], action["goal_xy"], atol=1e-6)
        self.assertEqual(
            ["bed_2"],
            [item["object_id"] for item in transition["visited_fixtures"]],
        )
        self.assertEqual(
            {"bed_2", "table_1"}, transition["retry_blocked_parent_ids"]
        )
        self.assertNotIn(
            "table_1",
            [item["object_id"] for item in transition["visited_fixtures"]],
        )

        failed_viewpoints: dict[str, list[list[float]]] = {}
        failure_totals: dict[str, int] = {}
        failure_records: list[dict] = []
        deferred_until: dict[str, int] = {}
        cooldown_watermarks: dict[str, int] = {}
        abandoned: set[str] = set()
        registered = register_fixture_inspection_failure(
            frame_count=400,
            target_object_id=action["target_id"],
            active_goal=action["active_goal"],
            goal_xy=action["goal_xy"],
            reason=action["reason"],
            goal_distance_m=0.0,
            failed_viewpoints=failed_viewpoints,
            failure_totals=failure_totals,
            failure_records=failure_records,
            deferred_until_frame=deferred_until,
            cooldown_failure_watermarks=cooldown_watermarks,
            abandoned_fixture_ids=abandoned,
            max_viewpoint_attempts=2,
            max_total_failures=3,
            retry_cooldown_frames=40,
            capture_contract=action["capture_contract"],
        )
        np.testing.assert_allclose(
            [[-2.6, 4.55]], failed_viewpoints["shelf_5"], atol=1e-6
        )
        self.assertEqual("shelf_5:viewpoint:2", registered["goal_id"])
        self.assertFalse(registered["capture_contract"]["ground_truth_used"])

        consumed = set(transition["newly_consumed_failure_ids"])
        repeated = plan_online_fine_failure_transitions(
            completed_parent_ids={"bed_2"},
            failed_parent_ids={"shelf_5", "bed_2", "table_1"},
            failed_parent_evidence=failures,
            in_progress_parent_ids={"table_1"},
            visited_fixtures=transition["visited_fixtures"],
            inspection_captures=[capture],
            consumed_failure_ids=consumed,
        )
        self.assertEqual([], repeated["actions"])
        self.assertNotIn("shelf_5", repeated["retry_blocked_parent_ids"])

        candidates = [
            {"object_id": "shelf_5", "class_name": "shelf", "center": [-3.2, 3.4, 0.8]},
            {"object_id": "bed_2", "class_name": "bed", "center": [1.0, 1.0, 0.5]},
            {"object_id": "table_1", "class_name": "table", "center": [2.0, 1.0, 0.7]},
        ]
        pending = pending_fixture_inspection_candidates(
            candidates,
            ["shelf", "bed", "table"],
            transition["visited_fixtures"],
            association_distance_m=0.5,
            current_frame=401,
            externally_blocked_fixture_ids=repeated["retry_blocked_parent_ids"],
        )
        self.assertEqual(["shelf_5"], [item["object_id"] for item in pending])

    def test_online_fine_failure_waits_for_exact_committed_capture(self) -> None:
        failure = {
            "target_id": "shelf_5",
            "capture_id": "capture_000353_shelf_5",
            "source_frame": 353,
            "goal_id": "shelf_5:viewpoint:2",
            "status": "failed",
        }
        visited = [
            {"object_id": "shelf_5", "class_name": "shelf", "center": [0.0, 0.0, 0.5]}
        ]
        transition = plan_online_fine_failure_transitions(
            completed_parent_ids=set(),
            failed_parent_ids={"shelf_5"},
            failed_parent_evidence=[failure],
            in_progress_parent_ids=set(),
            visited_fixtures=visited,
            inspection_captures=[],
            consumed_failure_ids=set(),
        )
        self.assertEqual([], transition["actions"])
        self.assertEqual([], transition["newly_consumed_failure_ids"])
        self.assertEqual({"shelf_5"}, transition["retry_blocked_parent_ids"])
        self.assertEqual(visited, transition["visited_fixtures"])

    def test_online_fine_in_progress_stays_pending_until_completed(self) -> None:
        target = {
            "object_id": "table_1",
            "class_name": "table",
            "center": [2.0, 1.0, 0.7],
        }
        pending_capture = {
            "table_1": {
                "target_object": target,
                "capture_id": "capture_table_1",
                "goal_id": "table_1:viewpoint:1",
                "ground_truth_used": False,
            }
        }
        in_progress = plan_online_fine_failure_transitions(
            completed_parent_ids=set(),
            failed_parent_ids=set(),
            failed_parent_evidence=[],
            in_progress_parent_ids={"table_1"},
            visited_fixtures=[],
            inspection_captures=[],
            consumed_failure_ids=set(),
            pending_captured_fixtures=pending_capture,
        )
        self.assertEqual([], in_progress["visited_fixtures"])
        self.assertEqual(pending_capture, in_progress["pending_captured_fixtures"])
        self.assertEqual({"table_1"}, in_progress["retry_blocked_parent_ids"])
        self.assertEqual([], in_progress["actions"])

        completed = plan_online_fine_failure_transitions(
            completed_parent_ids={"table_1"},
            failed_parent_ids={"table_1"},
            failed_parent_evidence=[
                {
                    "target_id": "table_1",
                    "capture_id": "older_failed_capture",
                    "source_frame": 10,
                    "status": "failed",
                }
            ],
            in_progress_parent_ids=set(),
            visited_fixtures=in_progress["visited_fixtures"],
            inspection_captures=[],
            consumed_failure_ids=set(),
            pending_captured_fixtures=in_progress[
                "pending_captured_fixtures"
            ],
        )
        self.assertEqual(["table_1"], [item["object_id"] for item in completed["visited_fixtures"]])
        self.assertEqual({}, completed["pending_captured_fixtures"])
        self.assertEqual(1, len(completed["completed_visits"]))
        self.assertEqual([], completed["actions"])
        self.assertEqual({"table_1"}, completed["retry_blocked_parent_ids"])

    def test_online_fine_failed_pending_capture_reopens_without_legacy_visited(self) -> None:
        target = {
            "object_id": "shelf_5",
            "class_name": "shelf",
            "center": [-3.2, 3.4, 0.8],
        }
        capture = {
            "capture_id": "capture_shelf_5",
            "source_frame": 50,
            "target_object_id": "shelf_5",
            "target_object": target,
            "navigation_command": {
                "goal_id": "shelf_5:viewpoint:1",
                "goal_xyt": [-2.6, 4.55, -2.07],
            },
            "support_view_contract": {"passed": True},
            "ground_truth_used": False,
        }
        transition = plan_online_fine_failure_transitions(
            completed_parent_ids=set(),
            failed_parent_ids={"shelf_5"},
            failed_parent_evidence=[
                {
                    "target_id": "shelf_5",
                    "capture_id": "capture_shelf_5",
                    "source_frame": 50,
                    "goal_id": "shelf_5:viewpoint:1",
                    "status": "failed",
                }
            ],
            in_progress_parent_ids=set(),
            visited_fixtures=[],
            inspection_captures=[capture],
            consumed_failure_ids=set(),
            pending_captured_fixtures={
                "shelf_5": {
                    "target_object": target,
                    "capture_id": "capture_shelf_5",
                }
            },
        )
        self.assertEqual(1, len(transition["actions"]))
        self.assertEqual({}, transition["pending_captured_fixtures"])
        self.assertEqual([], transition["visited_fixtures"])
        self.assertNotIn("shelf_5", transition["retry_blocked_parent_ids"])

    def test_contract_failures_share_retry_and_abandon_accounting(self) -> None:
        failed_viewpoints: dict[str, list[list[float]]] = {}
        failure_totals: dict[str, int] = {}
        failure_records: list[dict] = []
        deferred_until: dict[str, int] = {}
        cooldown_watermarks: dict[str, int] = {}
        abandoned: set[str] = set()
        active_goal = {
            "goal_id": "bed_1:viewpoint:1",
            "goal_xyt": [1.0, 2.0, 0.0],
        }

        first_round = ([1.0, 2.0], [1.5, 2.0], [2.0, 2.0])
        for frame_count, goal_xy in zip((10, 11, 12), first_round):
            register_fixture_inspection_failure(
                frame_count=frame_count,
                target_object_id="bed_1",
                active_goal=active_goal,
                goal_xy=goal_xy,
                reason="inspection_support_view_contract_failed",
                goal_distance_m=0.2,
                failed_viewpoints=failed_viewpoints,
                failure_totals=failure_totals,
                failure_records=failure_records,
                deferred_until_frame=deferred_until,
                cooldown_failure_watermarks=cooldown_watermarks,
                abandoned_fixture_ids=abandoned,
                max_viewpoint_attempts=3,
                max_total_failures=6,
                retry_cooldown_frames=40,
                capture_contract={"passed": False, "reason": "support_not_visible"},
            )

        self.assertEqual(3, failure_totals["bed_1"])
        self.assertEqual(52, deferred_until["bed_1"])
        self.assertNotIn("bed_1", abandoned)
        self.assertEqual([1, 2, 3], [item["attempt"] for item in failure_records])
        self.assertEqual(
            [1, 2, 3], [item["total_failures"] for item in failure_records]
        )
        self.assertEqual(3, cooldown_watermarks["bed_1"])
        self.assertFalse(failure_records[-1]["capture_contract"]["passed"])

        # Cooldown expiry only makes the target schedulable again.  Every failed
        # camera position remains excluded for all later retry rounds.
        deferred_until.pop("bed_1")
        self.assertEqual(
            [list(value) for value in first_round],
            failed_viewpoints["bed_1"],
        )
        self.assertEqual(
            4,
            next_fixture_viewpoint_attempt_index(failure_totals, "bed_1"),
        )
        second_round = ([0.5, 2.0], [1.0, 2.5], [1.5, 2.5])
        for frame_count, goal_xy in zip((53, 54, 55), second_round):
            register_fixture_inspection_failure(
                frame_count=frame_count,
                target_object_id="bed_1",
                active_goal=active_goal,
                goal_xy=goal_xy,
                reason="inspection_support_view_contract_failed",
                goal_distance_m=0.2,
                failed_viewpoints=failed_viewpoints,
                failure_totals=failure_totals,
                failure_records=failure_records,
                deferred_until_frame=deferred_until,
                cooldown_failure_watermarks=cooldown_watermarks,
                abandoned_fixture_ids=abandoned,
                max_viewpoint_attempts=3,
                max_total_failures=6,
                retry_cooldown_frames=40,
                capture_contract={"passed": False, "reason": "support_not_visible"},
            )

        self.assertEqual(6, failure_totals["bed_1"])
        self.assertIn("bed_1", abandoned)
        self.assertNotIn("bed_1", deferred_until)
        self.assertEqual(6, len(failed_viewpoints["bed_1"]))
        self.assertEqual([1, 2, 3], [item["attempt"] for item in failure_records[-3:]])
        self.assertEqual([4, 5, 6], [item["total_failures"] for item in failure_records[-3:]])

    def test_last_retry_slot_closes_explicit_camera_planning_exhaustion(
        self,
    ) -> None:
        candidate = {
            "object_id": "shelf_3",
            "class_name": "shelf",
            "center": [-1.9, 2.3, 0.8],
            "bbox_min": [-2.3, 2.2, 0.1],
            "bbox_max": [-1.35, 2.6, 1.5],
            "seen_checks": 9,
            "last_seen_frame": 80,
            "source_obs_ids": [12, 45, 80],
            "latest_source_obs_id": 80,
        }
        recommendation = {
            "ok": False,
            "reason": "no_reachable_camera_view_with_required_image_margin",
            "camera_coverage_checked": True,
            "line_of_sight_checked": True,
            "best_candidate_xyt": [-0.5, 3.0, -2.2],
            "best_candidate": {
                "goal_xyt": [-0.5, 3.0, -2.2],
                "line_of_sight_valid": True,
                "camera_contract_valid": False,
                "contract_valid": False,
                "image_margin_valid": False,
            },
            "candidate_filter_counts": {
                "line_of_sight_valid_count": 507,
                "camera_contract_valid_count": 33,
                "contract_valid_count": 0,
            },
            "projected_area_threshold_resolution": {
                "resolved_ratio": 0.08,
                "source": "default",
            },
        }
        failure_records = [
            {
                "frame": frame,
                "target_object_id": "shelf_3",
                "reason": reason,
                "total_failures": index,
            }
            for index, (frame, reason) in enumerate(
                (
                    (10, "projected_goal_fixture_image_margin_invalid"),
                    (11, "online_fine_inspection_failed"),
                    (12, "inspection_support_view_contract_failed"),
                    (60, "projected_goal_fixture_image_margin_invalid"),
                    (61, "projected_goal_fixture_image_margin_invalid"),
                ),
                start=1,
            )
        ]
        failure_totals = {"shelf_3": 5}
        failed_viewpoints = {
            "shelf_3": [
                [-0.4, 3.0],
                [-0.3, 2.9],
                [-0.3, 1.6],
                [-0.2, 1.5],
                [-0.1, 1.5],
            ]
        }
        deferred_until: dict[str, int] = {}
        cooldown_watermarks = {"shelf_3": 3}
        abandoned: set[str] = set()

        action = plan_fixture_planning_exhaustion_failure(
            frame_count=90,
            candidate=candidate,
            candidate_is_authoritative=True,
            recommendation=recommendation,
            failure_totals=failure_totals,
            failure_records=failure_records,
            deferred_until_frame=deferred_until,
            cooldown_failure_watermarks=cooldown_watermarks,
            abandoned_fixture_ids=abandoned,
            active_fixture_goal=None,
            max_total_failures=6,
            max_candidate_age_frames=60,
            min_candidate_confirmations=2,
        )

        self.assertIsNotNone(action)
        assert action is not None
        self.assertEqual("uninspectable_geometry", action["reason"])
        self.assertEqual([-0.5, 3.0], action["goal_xy"])
        evidence = action["planning_exhaustion_evidence"]
        self.assertTrue(evidence["outcome_contract"]["retains_coarse_fixture"])
        self.assertFalse(
            evidence["outcome_contract"]["semantic_false_rejection"]
        )
        self.assertFalse(evidence["outcome_contract"]["inspection_success"])
        self.assertEqual(
            recommendation,
            evidence["original_recommendation"],
        )

        record = register_fixture_inspection_failure(
            frame_count=90,
            target_object_id=action["target_object_id"],
            active_goal=action["active_goal"],
            goal_xy=action["goal_xy"],
            reason=action["reason"],
            goal_distance_m=1.0,
            failed_viewpoints=failed_viewpoints,
            failure_totals=failure_totals,
            failure_records=failure_records,
            deferred_until_frame=deferred_until,
            cooldown_failure_watermarks=cooldown_watermarks,
            abandoned_fixture_ids=abandoned,
            max_viewpoint_attempts=3,
            max_total_failures=6,
            retry_cooldown_frames=40,
            planning_exhaustion_evidence=evidence,
        )

        self.assertEqual(6, failure_totals["shelf_3"])
        self.assertIn("shelf_3", abandoned)
        self.assertTrue(record["abandoned"])
        self.assertEqual(6, len(failed_viewpoints["shelf_3"]))
        self.assertEqual(
            "terminal_uninspectable_geometry",
            record["planning_exhaustion_evidence"]["decision"],
        )
        # Abandonment closes only the fine-inspection queue.  The current
        # authoritative coarse fixture remains a known world-model node.
        self.assertEqual(
            {"shelf_3"},
            current_known_inspection_fixture_ids(
                [candidate],
                ["shelf"],
                lifecycle_ids=abandoned,
            ),
        )

        repeated = plan_fixture_planning_exhaustion_failure(
            frame_count=90,
            candidate=candidate,
            candidate_is_authoritative=True,
            recommendation=recommendation,
            failure_totals=failure_totals,
            failure_records=failure_records,
            deferred_until_frame=deferred_until,
            cooldown_failure_watermarks=cooldown_watermarks,
            abandoned_fixture_ids=abandoned,
            active_fixture_goal=None,
            max_total_failures=6,
            max_candidate_age_frames=60,
            min_candidate_confirmations=2,
        )
        self.assertIsNone(repeated)
        self.assertEqual(6, failure_totals["shelf_3"])

    def test_planning_no_view_does_not_consume_an_unexercised_budget(self) -> None:
        recommendation = {
            "ok": False,
            "reason": "no_reachable_camera_view_with_required_projected_area",
            "camera_coverage_checked": True,
            "line_of_sight_checked": True,
            "best_candidate_xyt": [1.0, 2.0, 0.0],
            "best_candidate": {"contract_valid": False},
            "candidate_filter_counts": {
                "line_of_sight_valid_count": 20,
                "contract_valid_count": 0,
            },
        }
        common = {
            "frame_count": 100,
            "candidate": {
                "object_id": "stand_1",
                "class_name": "stand",
                "seen_checks": 4,
                "last_seen_frame": 100,
                "source_obs_ids": [100],
            },
            "candidate_is_authoritative": True,
            "recommendation": recommendation,
            "failure_records": [],
            "deferred_until_frame": {},
            "cooldown_failure_watermarks": {},
            "abandoned_fixture_ids": set(),
            "active_fixture_goal": None,
            "max_total_failures": 6,
            "max_candidate_age_frames": 60,
            "min_candidate_confirmations": 2,
        }

        self.assertIsNone(
            plan_fixture_planning_exhaustion_failure(
                **common,
                failure_totals={},
            )
        )

        # Five ledger entries alone are not enough: the candidate must carry
        # fresh source evidence observed after the latest real failure.
        stale_records = [
            {
                "frame": frame,
                "target_object_id": "stand_1",
                "reason": "inspection_support_view_contract_failed",
            }
            for frame in (10, 20, 30, 40, 110)
        ]
        stale = dict(common)
        stale.update(
            {
                "failure_records": stale_records,
                "failure_totals": {"stand_1": 5},
                "cooldown_failure_watermarks": {"stand_1": 3},
            }
        )
        self.assertIsNone(plan_fixture_planning_exhaustion_failure(**stale))

    def test_failure_ledger_preserves_exact_executor_contract_evidence(
        self,
    ) -> None:
        failure_records: list[dict] = []
        executor_evidence = {
            "active_attempt_identity": {
                "target_object_id": "nightstand_3",
                "goal_id": "nightstand_3:viewpoint:1",
                "issued_obs_id": 182,
            },
            "execution_attempt_identity": {
                "target_object_id": "nightstand_3",
                "goal_id": "nightstand_3:viewpoint:1",
                "issued_obs_id": 182,
            },
            "executor_projection_decision_reason": (
                "projected_goal_fixture_area_insufficient"
            ),
            "projected_fixture_view_contract": {
                "passed": False,
                "reason": "projected_goal_fixture_area_insufficient",
                "predicted_projected_support_area_ratio": 0.066467,
                "min_projected_support_area_ratio": 0.08,
            },
            "ground_truth_used": False,
        }
        record = register_fixture_inspection_failure(
            frame_count=183,
            target_object_id="nightstand_3",
            active_goal={
                "goal_id": "nightstand_3:viewpoint:1",
                "goal_xyt": [-0.85, -3.65, 0.0],
            },
            goal_xy=[-0.85, -3.65],
            reason="projected_goal_fixture_area_insufficient",
            goal_distance_m=1.15,
            failed_viewpoints={},
            failure_totals={},
            failure_records=failure_records,
            deferred_until_frame={},
            cooldown_failure_watermarks={},
            abandoned_fixture_ids=set(),
            max_viewpoint_attempts=3,
            max_total_failures=6,
            retry_cooldown_frames=40,
            executor_goal_snap_distance_m=1.151,
            executor_execution_evidence=executor_evidence,
        )

        executor_evidence["projected_fixture_view_contract"][
            "reason"
        ] = "mutated_after_registration"
        self.assertEqual(
            "projected_goal_fixture_area_insufficient",
            record["reason"],
        )
        self.assertEqual(
            182,
            record["executor_execution_evidence"][
                "execution_attempt_identity"
            ]["issued_obs_id"],
        )
        self.assertEqual(
            "projected_goal_fixture_area_insufficient",
            record["executor_execution_evidence"][
                "projected_fixture_view_contract"
            ]["reason"],
        )

    def test_transient_shelf_is_not_retained_without_lifecycle_state(self) -> None:
        bed = {"object_id": "bed_1", "class_name": "bed"}
        transient_shelf = {
            "object_id": "shelf_1",
            "class_name": "shelf",
        }
        initial = current_known_inspection_fixture_ids(
            [bed, transient_shelf],
            ["bed", "shelf"],
        )
        self.assertEqual({"bed_1", "shelf_1"}, initial)

        # Mirrors the hotel run: shelf_1 ages out after its low-confidence
        # observations and only pure planning failures exist.  Planning attempts
        # are not lifecycle state and therefore cannot pin it.
        after_expiry = current_known_inspection_fixture_ids(
            [bed],
            ["bed", "shelf"],
            lifecycle_ids={"bed_1"},
        )
        self.assertEqual({"bed_1"}, after_expiry)
        self.assertNotIn("shelf_1", after_expiry)

    def test_pre_capture_geometry_failure_does_not_pin_aged_out_fixture(self) -> None:
        stand = {
            "object_id": "stand_1",
            "class_name": "stand",
            "center": [1.0, 2.0, 1.28],
            "bbox_min": [0.79, 1.999, 1.059],
            "bbox_max": [1.21, 2.001, 1.498],
            "confidence": 0.12,
            "num_points": 40,
            "seen_checks": 3,
            "last_seen_frame": 260,
        }
        failed_viewpoints: dict[str, list[list[float]]] = {}
        failure_totals: dict[str, int] = {}
        failure_records: list[dict] = []
        deferred_until: dict[str, int] = {}
        cooldown_watermarks: dict[str, int] = {}
        abandoned: set[str] = set()
        register_fixture_inspection_failure(
            frame_count=244,
            target_object_id="stand_1",
            active_goal={
                "goal_id": "stand_1:viewpoint:1",
                "goal_xyt": [0.0, 2.0, 0.0],
            },
            goal_xy=[0.0, 2.0],
            reason="projected_goal_fixture_area_insufficient",
            goal_distance_m=0.2,
            failed_viewpoints=failed_viewpoints,
            failure_totals=failure_totals,
            failure_records=failure_records,
            deferred_until_frame=deferred_until,
            cooldown_failure_watermarks=cooldown_watermarks,
            abandoned_fixture_ids=abandoned,
            max_viewpoint_attempts=3,
            max_total_failures=9,
            retry_cooldown_frames=60,
        )

        self.assertEqual({"stand_1": 1}, failure_totals)
        self.assertEqual({}, deferred_until)
        durable_ids = durable_fixture_lifecycle_ids(
            deferred_until_frame=deferred_until,
            abandoned_fixture_ids=abandoned,
        )
        self.assertEqual(set(), durable_ids)
        persistent_ids = persistent_fixture_track_ids(
            [],
            additional_ids=durable_ids,
        )
        self.assertEqual(set(), persistent_ids)
        self.assertEqual(
            [],
            confirmed_fixture_tracks(
                [stand],
                frame_count=340,
                min_confirmations=2,
                max_missed_checks=3,
                check_every=20,
                persistent_track_ids=persistent_ids,
            ),
        )
        self.assertEqual(
            set(),
            current_known_inspection_fixture_ids(
                [],
                ["stand"],
                lifecycle_ids=durable_ids,
            ),
        )

        # A genuinely durable transition still wins if it overlaps a prior
        # pre-capture failure.
        self.assertEqual(
            {"stand_1"},
            durable_fixture_lifecycle_ids(
                abandoned_fixture_ids={"stand_1"},
                pending_capture_ids={"stand_1"},
            ),
        )
        self.assertEqual(
            set(),
            durable_fixture_lifecycle_ids(
                abandoned_fixture_ids={"stand_1"},
            ),
        )

    def test_explicit_inspection_lifecycle_pins_an_aged_out_target(self) -> None:
        lifecycle_ids = {
            "visited_1",
            "captured_1",
            "completed_1",
            "failed_1",
            "deferred_1",
            "active_1",
            "abandoned_1",
            "rejected_1",
            "online_in_progress_1",
        }
        known = current_known_inspection_fixture_ids(
            [],
            ["bed"],
            lifecycle_ids=lifecycle_ids,
        )
        self.assertEqual(lifecycle_ids, known)

    def test_hotel_nightstand_failures_remain_excluded_after_cooldown(self) -> None:
        first_round = (
            [-0.8500000238418579, -3.6500000953674316],
            [-0.6500000357627869, -4.200000286102295],
            [-0.30000001192092896, -3.6000001430511475],
        )
        failed_viewpoints: dict[str, list[list[float]]] = {}
        failure_totals: dict[str, int] = {}
        failure_records: list[dict] = []
        deferred_until: dict[str, int] = {}
        cooldown_watermarks: dict[str, int] = {}
        abandoned: set[str] = set()
        active_goal = {
            "goal_id": "nightstand_3:viewpoint:1",
            "goal_xyt": [*first_round[0], -3.0733],
        }

        for frame_count, goal_xy in zip((184, 185, 186), first_round):
            register_fixture_inspection_failure(
                frame_count=frame_count,
                target_object_id="nightstand_3",
                active_goal=active_goal,
                goal_xy=goal_xy,
                reason="executor_projection_exceeds_limit",
                goal_distance_m=1.0,
                failed_viewpoints=failed_viewpoints,
                failure_totals=failure_totals,
                failure_records=failure_records,
                deferred_until_frame=deferred_until,
                cooldown_failure_watermarks=cooldown_watermarks,
                abandoned_fixture_ids=abandoned,
                max_viewpoint_attempts=3,
                max_total_failures=9,
                retry_cooldown_frames=60,
            )

        self.assertEqual(246, deferred_until["nightstand_3"])
        self.assertEqual(3, cooldown_watermarks["nightstand_3"])
        deferred_until.pop("nightstand_3")
        np.testing.assert_allclose(
            first_round,
            failed_viewpoints["nightstand_3"],
            atol=1e-7,
        )
        self.assertEqual(
            4,
            next_fixture_viewpoint_attempt_index(
                failure_totals,
                "nightstand_3",
            ),
        )

        second_round = (
            [-1.45, -3.65],
            [-0.65, -4.80],
            [0.30, -3.60],
        )
        for frame_count, goal_xy in zip((250, 251, 254), second_round):
            register_fixture_inspection_failure(
                frame_count=frame_count,
                target_object_id="nightstand_3",
                active_goal=active_goal,
                goal_xy=goal_xy,
                reason="executor_projection_exceeds_limit",
                goal_distance_m=1.0,
                failed_viewpoints=failed_viewpoints,
                failure_totals=failure_totals,
                failure_records=failure_records,
                deferred_until_frame=deferred_until,
                cooldown_failure_watermarks=cooldown_watermarks,
                abandoned_fixture_ids=abandoned,
                max_viewpoint_attempts=3,
                max_total_failures=9,
                retry_cooldown_frames=60,
            )

        self.assertEqual([1, 2, 3], [
            item["attempt"] for item in failure_records[-3:]
        ])
        self.assertEqual(314, deferred_until["nightstand_3"])
        self.assertEqual(6, cooldown_watermarks["nightstand_3"])
        self.assertEqual(6, len(failed_viewpoints["nightstand_3"]))
        np.testing.assert_allclose(
            first_round,
            failed_viewpoints["nightstand_3"][:3],
            atol=1e-7,
        )

    def test_hotel_adjacent_beds_absorb_late_fragments_without_duplicate_targets(self) -> None:
        def observation(
            center: list[float],
            bbox_min: list[float],
            bbox_max: list[float],
            num_points: int,
        ) -> dict:
            return {
                "class_name": "bed",
                "center": center,
                "bbox_min": bbox_min,
                "bbox_max": bbox_max,
                "confidence": 0.12,
                "mean_similarity": 0.106,
                "mean_score_margin": 0.03,
                "num_points": num_points,
                "support_surface_z": 0.50,
            }

        observations_by_frame = {
            10: [
                observation(
                    [-1.6481, -0.5265, 0.6002],
                    [-2.3021, -1.0224, 0.1054],
                    [-0.1804, 0.9013, 1.3503],
                    175,
                ),
                observation(
                    [-1.5512, -1.8511, 0.4799],
                    [-2.3014, -2.9599, 0.2520],
                    [-0.0777, -1.2237, 1.3016],
                    153,
                ),
            ],
            20: [
                observation(
                    [-1.4469, -1.4902, 0.4536],
                    [-2.3022, -1.8933, 0.1956],
                    [-0.1708, -0.3457, 1.4035],
                    194,
                )
            ],
            30: [
                observation(
                    [-1.9550, -0.4897, 0.5881],
                    [-2.3031, -1.3323, 0.2599],
                    [-0.8218, 0.5673, 1.5493],
                    230,
                ),
                observation(
                    [-0.6483, -1.9146, 0.4036],
                    [-1.1247, -2.3792, -0.0032],
                    [0.0319, -1.7170, 0.5006],
                    118,
                ),
                observation(
                    [-2.0402, -2.5348, 0.5625],
                    [-2.3034, -3.6094, -0.0037],
                    [-1.1597, -1.3557, 1.5970],
                    198,
                ),
            ],
        }

        tracks: list[dict] = []
        aliases: dict[str, str] = {}
        alias_audit: list[dict] = []
        max_unvisited_targets = 0
        for frame, observations in observations_by_frame.items():
            associate_fixture_tracks(
                observations,
                tracks,
                0.8,
                frame_count=frame,
                aliases=aliases,
                alias_audit=alias_audit,
            )
            confirmed = confirmed_fixture_tracks(
                tracks,
                frame_count=frame,
                min_confirmations=1,
                max_missed_checks=3,
                check_every=10,
            )
            pending = [
                track
                for track in confirmed
                if not already_visited_fixture(track, [], 0.8)
            ]
            max_unvisited_targets = max(max_unvisited_targets, len(pending))

        self.assertEqual(["bed_1", "bed_2"], [track["object_id"] for track in tracks])
        self.assertEqual({}, aliases)
        self.assertEqual([], alias_audit)
        self.assertEqual(2, max_unvisited_targets)
        self.assertEqual([2, 3], [track["seen_checks"] for track in tracks])
        self.assertEqual(2, tracks[1]["same_frame_fragment_count"])
        self.assertGreater(
            float(np.linalg.norm(np.asarray(tracks[0]["center"][:2]) - np.asarray(tracks[1]["center"][:2]))),
            1.0,
        )

        visited_second_bed = [dict(tracks[1])]
        pending_after_visit = [
            track
            for track in tracks
            if not already_visited_fixture(track, visited_second_bed, 0.8)
        ]
        self.assertEqual(["bed_1"], [track["object_id"] for track in pending_after_visit])
        self.assertFalse(already_visited_fixture(tracks[0], visited_second_bed, 0.8))

        late_second_bed_fragment = dict(observations_by_frame[30][1])
        late_second_bed_fragment["object_id"] = "bed_99"
        self.assertTrue(
            already_visited_fixture(late_second_bed_fragment, visited_second_bed, 0.8)
        )

    def test_large_bridge_does_not_mark_adjacent_bed_as_visited(self) -> None:
        visited_second_bed = {
            "object_id": "bed_2",
            "class_name": "bed",
            "center": [-2.01, -0.39, 0.68],
            "bbox_min": [-2.30, -1.28, 0.25],
            "bbox_max": [-1.34, 0.57, 1.54],
        }
        first_bed_with_semantic_bridge = {
            "object_id": "bed_1",
            "class_name": "bed",
            "center": [-1.22, -1.92, 0.44],
            "bbox_min": [-2.30, -3.26, -0.01],
            "bbox_max": [0.65, 0.36, 1.18],
        }

        evidence = fixture_bbox_association_evidence(
            first_bed_with_semantic_bridge,
            visited_second_bed,
            expansion_margin_m=0.20,
        )
        self.assertGreater(evidence["track_coverage_expanded"], 0.99)
        self.assertLess(evidence["candidate_coverage_expanded"], 0.30)
        self.assertFalse(
            already_visited_fixture(
                first_bed_with_semantic_bridge,
                [visited_second_bed],
                association_distance_m=0.8,
            )
        )
        containment = strong_same_class_containment_evidence(
            first_bed_with_semantic_bridge,
            visited_second_bed,
        )
        self.assertFalse(containment["passed"])
        self.assertFalse(containment["checks"]["inner_coverage_xy"])
        self.assertFalse(containment["checks"]["inner_coverage_xyz"])

        # A genuinely repeated partial observation is still suppressed.
        repeated_fragment = {
            **first_bed_with_semantic_bridge,
            "object_id": "bed_fragment",
            "center": [-1.90, -0.42, 0.60],
            "bbox_min": [-2.25, -1.10, 0.30],
            "bbox_max": [-1.45, 0.45, 1.20],
        }
        self.assertTrue(
            already_visited_fixture(
                repeated_fragment,
                [visited_second_bed],
                association_distance_m=0.8,
            )
        )

    def test_hotel_desk_temporal_strong_containment_creates_safe_alias(self) -> None:
        def desk(
            center: list[float],
            bbox_min: list[float],
            bbox_max: list[float],
            num_points: int,
            support_z: float,
        ) -> dict:
            return {
                "class_name": "desk",
                "center": center,
                "bbox_min": bbox_min,
                "bbox_max": bbox_max,
                "confidence": 0.145,
                "mean_similarity": 0.12,
                "mean_score_margin": 0.04,
                "num_points": num_points,
                "support_surface_z": support_z,
            }

        frames = {
            80: [
                desk(
                    [0.195757, -4.618669, 0.339140],
                    [-0.471484, -5.423933, -0.002224],
                    [0.487134, -4.075185, 1.428422],
                    147,
                    0.671024,
                ),
                desk(
                    [-1.221294, -4.596570, 0.452089],
                    [-1.899219, -5.092214, -0.002107],
                    [-0.716113, -4.333241, 0.674609],
                    84,
                    0.674047,
                ),
            ],
            100: [
                desk(
                    [-0.550, -4.713, 0.421],
                    [-1.632565, -5.425319, -0.002853],
                    [0.376172, -4.021217, 1.271450],
                    190,
                    0.672,
                )
            ],
            120: [
                desk(
                    [-1.168, -4.838, 0.468],
                    [-1.632565, -5.425319, -0.002224],
                    [-0.558398, -4.331871, 1.271450],
                    92,
                    0.674354,
                )
            ],
            140: [
                desk(
                    [-0.554, -4.816, 0.421],
                    [-2.284910, -5.427208, -0.003847],
                    [0.374341, -4.047121, 1.343767],
                    458,
                    0.672690,
                )
            ],
        }
        tracks: list[dict] = []
        aliases: dict[str, str] = {}
        audit: list[dict] = []
        for frame in (80, 100, 120):
            associate_fixture_tracks(
                frames[frame],
                tracks,
                0.6,
                frame_count=frame,
                aliases=aliases,
                alias_audit=audit,
            )
        self.assertEqual(["desk_1", "desk_2"], [x["object_id"] for x in tracks])
        self.assertEqual({}, aliases)

        evidence = strong_same_class_containment_evidence(
            frames[140][0],
            next(track for track in tracks if track["object_id"] == "desk_2"),
        )
        self.assertTrue(evidence["passed"])
        self.assertGreaterEqual(evidence["inner_coverage_xyz"], 0.95)
        self.assertLessEqual(evidence["normalized_center_distance"], 0.55)

        associate_fixture_tracks(
            frames[140],
            tracks,
            0.6,
            frame_count=140,
            aliases=aliases,
            alias_audit=audit,
        )
        self.assertEqual(["desk_1"], [x["object_id"] for x in tracks])
        self.assertEqual({"desk_2": "desk_1"}, aliases)
        self.assertEqual("desk_2", audit[0]["duplicate_id"])
        self.assertEqual("desk_1", audit[0]["canonical_id"])
        self.assertEqual(["desk_2"], tracks[0]["alias_ids"])

    def test_fixture_alias_normalizes_failures_and_worker_feedback(self) -> None:
        aliases = {"desk_2": "desk_1"}
        state = canonicalize_fixture_lifecycle_state(
            aliases=aliases,
            fixture_tracks=[
                {
                    "object_id": "desk_1",
                    "class_name": "desk",
                    "center": [0.0, 0.0, 0.5],
                }
            ],
            visited_fixtures=[
                {
                    "object_id": "desk_2",
                    "class_name": "desk",
                    "center": [-1.0, 0.0, 0.5],
                }
            ],
            failed_viewpoints={
                "desk_1": [[0.0, 1.0]],
                "desk_2": [[1.0, 1.0]],
            },
            failure_totals={"desk_1": 1, "desk_2": 2},
            deferred_until_frame={"desk_1": 150, "desk_2": 180},
            cooldown_failure_watermarks={"desk_1": 1, "desk_2": 2},
            failure_records=[
                {"target_object_id": "desk_2", "reason": "stalled"}
            ],
            id_sets={
                "known": {"desk_1", "desk_2"},
                "completed": {"desk_2"},
            },
        )
        self.assertEqual(
            ["desk_1"],
            [item["object_id"] for item in state["visited_fixtures"]],
        )
        self.assertEqual(
            [[0.0, 1.0], [1.0, 1.0]],
            state["failed_viewpoints"]["desk_1"],
        )
        self.assertEqual(3, state["failure_totals"]["desk_1"])
        self.assertEqual(180, state["deferred_until_frame"]["desk_1"])
        self.assertEqual(
            3,
            state["cooldown_failure_watermarks"]["desk_1"],
        )
        self.assertEqual(
            "desk_2",
            state["failure_records"][0]["aliased_from_target_object_id"],
        )
        self.assertEqual({"desk_1"}, state["id_sets"]["known"])
        self.assertEqual({"desk_1"}, state["id_sets"]["completed"])

        feedback = canonicalize_online_fine_feedback(
            {
                "completed_parent_ids": {"desk_2"},
                "failed_parent_ids": {"desk_2"},
                "in_progress_parent_ids": set(),
                "failed_parent_evidence": [
                    {"target_id": "desk_2", "capture_id": "capture_desk_2"}
                ],
            },
            aliases,
        )
        self.assertEqual({"desk_1"}, feedback["completed_parent_ids"])
        self.assertEqual(
            "desk_1", feedback["failed_parent_evidence"][0]["target_id"]
        )
        self.assertEqual(
            "desk_2",
            feedback["failed_parent_evidence"][0][
                "aliased_from_target_id"
            ],
        )

    def test_confirmation_and_missed_check_window(self) -> None:
        tracks = [
            {
                "object_id": "desk_1",
                "class_name": "desk",
                "center": [0.0, 0.0, 0.5],
                "confidence": 0.7,
                "seen_checks": 2,
                "last_seen_frame": 40,
            },
            {
                "object_id": "desk_2",
                "class_name": "desk",
                "center": [2.0, 0.0, 0.5],
                "confidence": 0.8,
                "seen_checks": 1,
                "last_seen_frame": 60,
            },
        ]
        confirmed = confirmed_fixture_tracks(
            tracks,
            frame_count=80,
            min_confirmations=2,
            max_missed_checks=3,
            check_every=20,
        )
        self.assertEqual(["desk_1"], [item["object_id"] for item in confirmed])

    def test_pending_inspection_track_survives_missed_check_window(self) -> None:
        tracks = [
            {
                "object_id": "bed_1",
                "class_name": "bed",
                "center": [-1.3, -2.4, 0.5],
                "confidence": 0.7,
                "seen_checks": 2,
                "last_seen_frame": 40,
            },
            {
                "object_id": "bed_2",
                "class_name": "bed",
                "center": [-2.0, -0.4, 0.5],
                "confidence": 0.7,
                "seen_checks": 2,
                "last_seen_frame": 40,
            },
        ]

        confirmed = confirmed_fixture_tracks(
            tracks,
            frame_count=125,
            min_confirmations=2,
            max_missed_checks=3,
            check_every=20,
            persistent_track_ids={"bed_1"},
        )

        self.assertEqual(["bed_1"], [item["object_id"] for item in confirmed])

    def test_late_bed_inside_stable_shelf_is_rejected_but_adjacent_bed_remains(self) -> None:
        stable_shelf = {
            "object_id": "shelf_2",
            "class_name": "shelf",
            "center": [2.07, 1.22, 0.70],
            "bbox_min": [1.76, -0.53, 0.0],
            "bbox_max": [2.33, 3.54, 1.57],
            "association_bbox_min": [1.44, -0.84, 0.0],
            "association_bbox_max": [2.33, 3.54, 1.57],
            "seen_checks": 18,
            "first_seen_frame": 80,
            "last_seen_frame": 420,
        }
        provisional_false_bed = {
            "object_id": "bed_3",
            "class_name": "bed",
            "center": [1.55, 2.59, 0.65],
            "bbox_min": [-0.01, 2.24, 0.0],
            "bbox_max": [2.33, 3.33, 1.50],
            "seen_checks": 1,
            "first_seen_frame": 420,
            "last_seen_frame": 420,
        }
        stable_adjacent_nightstand = {
            "object_id": "nightstand_1",
            "class_name": "nightstand",
            "center": [-0.8, -1.2, 0.45],
            "bbox_min": [-1.2, -1.6, 0.0],
            "bbox_max": [-0.4, -0.8, 0.9],
            "seen_checks": 12,
            "first_seen_frame": 40,
            "last_seen_frame": 420,
        }
        repeated_false_bed = {
            **provisional_false_bed,
            "candidate_tag": "false_bed_in_shelf",
        }
        adjacent_real_bed = {
            "candidate_tag": "adjacent_real_bed",
            "class_name": "bed",
            "center": [-1.8, -2.0, 0.55],
            "bbox_min": [-2.4, -3.0, 0.0],
            "bbox_max": [-0.6, -0.9, 1.4],
            "confidence": 0.13,
        }

        kept, rejected = filter_cross_class_fixture_conflicts(
            [repeated_false_bed, adjacent_real_bed],
            [stable_shelf, provisional_false_bed, stable_adjacent_nightstand],
            frame_count=440,
            lifecycle_track_ids={"shelf_2"},
            mutually_exclusive_pairs=parse_mutually_exclusive_fixture_pairs(
                "bed:shelf,bed:desk,bed:stand"
            ),
            association_distance_m=0.8,
            stable_min_confirmations=3,
            stable_max_age_frames=60,
            min_candidate_overlap=0.35,
            min_iou=0.12,
            strong_candidate_overlap=0.55,
        )

        self.assertEqual(
            ["adjacent_real_bed"], [item["candidate_tag"] for item in kept]
        )
        self.assertEqual(1, len(rejected))
        rejection = rejected[0]
        self.assertEqual(
            "late_cross_class_spatial_conflict", rejection["rejection_reason"]
        )
        self.assertEqual("shelf_2", rejection["conflicting_track"]["object_id"])
        self.assertTrue(rejection["conflicting_track"]["lifecycle_backed"])
        self.assertGreaterEqual(
            rejection["spatial_conflict"]["candidate_footprint_overlap_ratio"],
            0.35,
        )
        self.assertTrue(rejection["ground_truth_used"] is False)
        # The provisional same-class birth does not receive a second check and
        # therefore cannot become a confirmed navigation target.
        self.assertEqual(1, provisional_false_bed["seen_checks"])

        # Once independent VLM evidence rejects the old shelf track, it must
        # not keep suppressing a plausible replacement class at that footprint.
        replacement_kept, replacement_rejected = (
            filter_cross_class_fixture_conflicts(
                [repeated_false_bed],
                [stable_shelf],
                frame_count=440,
                lifecycle_track_ids={"shelf_2"},
                excluded_track_ids={"shelf_2"},
                mutually_exclusive_pairs=parse_mutually_exclusive_fixture_pairs(
                    "bed:shelf"
                ),
                association_distance_m=0.8,
            )
        )
        self.assertEqual(["false_bed_in_shelf"], [
            item["candidate_tag"] for item in replacement_kept
        ])
        self.assertEqual([], replacement_rejected)

    def test_inspected_fixture_stays_in_graph_history_without_reentering_queue(self) -> None:
        shelf = {
            "object_id": "shelf_1",
            "class_name": "shelf",
            "center": [1.0, 2.0, 0.7],
            "bbox_min": [0.5, 1.6, 0.0],
            "bbox_max": [1.5, 2.4, 1.4],
            "confidence": 0.75,
            "seen_checks": 3,
            "last_seen_frame": 160,
        }
        stale_unvisited = {
            **shelf,
            "object_id": "shelf_2",
            "center": [3.0, 2.0, 0.7],
        }
        unconfirmed_false_target = {
            **shelf,
            "object_id": "shelf_99",
            "center": [5.0, 2.0, 0.7],
            "seen_checks": 1,
        }
        visited = [dict(shelf)]
        history_ids = persistent_fixture_track_ids(
            visited,
            # A lifecycle record cannot bypass the confirmation threshold.
            additional_ids={"shelf_99"},
        )
        confirmed = confirmed_fixture_tracks(
            [shelf, stale_unvisited, unconfirmed_false_target],
            frame_count=200,
            min_confirmations=2,
            max_missed_checks=3,
            check_every=10,
            persistent_track_ids=history_ids,
        )

        self.assertEqual(["shelf_1"], [item["object_id"] for item in confirmed])
        self.assertEqual("persistent_history", confirmed[0]["online_track_state"])
        graph = online_fixture_graph(confirmed, frame_count=200)
        self.assertIn("shelf_1", graph["nodes"])
        self.assertEqual(
            "online_semantic_fixture_history",
            graph["nodes"]["shelf_1"]["source"],
        )

        pending = pending_fixture_inspection_candidates(
            confirmed,
            ["shelf"],
            visited,
            association_distance_m=0.8,
            current_frame=200,
        )
        self.assertEqual([], pending)

        # The Rerun merge must also retain a visited/completed parent when the
        # current confirmation-window input is empty, so fine children do not
        # fall back to floor_0.
        rerun_graph = build_rerun_relation_graph_snapshot(
            [],
            [
                {
                    "object_id": "cup_1",
                    "class_name": "cup",
                    "parent_id": "shelf_1",
                    "parent_relation": "on",
                    "vlm_verified": True,
                }
            ],
            visited_fixtures=visited,
            fine_completed_parent_ids={"shelf_1"},
        )
        self.assertIn("shelf_1", rerun_graph["node_ids"])
        self.assertIn(("cup_1", "shelf_1"), rerun_graph["edges"])

        completed_only_ids = persistent_fixture_track_ids(
            [], additional_ids={"shelf_1"}
        )
        completed_only = confirmed_fixture_tracks(
            [shelf],
            frame_count=200,
            min_confirmations=2,
            max_missed_checks=3,
            check_every=10,
            persistent_track_ids=completed_only_ids,
        )
        self.assertEqual(["shelf_1"], [item["object_id"] for item in completed_only])
        self.assertEqual(
            [],
            pending_fixture_inspection_candidates(
                completed_only,
                ["shelf"],
                [],
                association_distance_m=0.8,
                current_frame=200,
                externally_blocked_fixture_ids={"shelf_1"},
            ),
        )

    def test_dbscan_core_density_is_independent_from_object_evidence_count(self) -> None:
        points = np.asarray(
            [[0.08 * row, 0.08 * col, 0.4] for row in range(5) for col in range(5)],
            dtype=np.float32,
        )
        voxel_map = _FakeVoxelMap(
            points,
            {"bed": np.full(points.shape[0], 0.20, dtype=np.float32)},
        )
        common = dict(
            min_similarity=0.10,
            dbscan_eps_m=0.12,
            min_cluster_points=20,
            topk_per_class=100,
        )

        coupled = semantic_fixture_candidates(voxel_map, ["bed"], **common)
        separated = semantic_fixture_candidates(
            voxel_map,
            ["bed"],
            dbscan_min_samples=4,
            **common,
        )

        self.assertEqual([], coupled)
        self.assertEqual(1, len(separated))
        self.assertEqual(25, separated[0]["num_points"])

    def test_semantic_fixture_candidate_carries_voxel_source_freshness(self) -> None:
        points = np.asarray(
            [[0.08 * row, 0.08 * col, 0.4] for row in range(5) for col in range(5)],
            dtype=np.float32,
        )
        source_obs_ids = np.asarray([5] * 12 + [19] * 13, dtype=np.int32)
        voxel_map = _FakeVoxelMap(
            points,
            {"bed": np.full(points.shape[0], 0.20, dtype=np.float32)},
            source_obs_ids,
        )

        candidates = semantic_fixture_candidates(
            voxel_map,
            ["bed"],
            min_similarity=0.10,
            dbscan_eps_m=0.12,
            dbscan_min_samples=4,
            min_cluster_points=20,
            topk_per_class=100,
        )

        self.assertEqual(1, len(candidates))
        self.assertEqual([5, 19], candidates[0]["source_obs_ids"])
        self.assertEqual(19, candidates[0]["latest_source_obs_id"])

    def test_online_horizontal_slab_branch_recovers_multi_view_shelf_board(self) -> None:
        grid_x, grid_y = np.meshgrid(
            np.linspace(0.0, 0.45, 6),
            np.linspace(0.0, 0.24, 4),
        )
        points = np.column_stack(
            (
                grid_x.reshape(-1),
                grid_y.reshape(-1),
                np.full(grid_x.size, 0.28),
            )
        ).astype(np.float32)
        source_obs_ids = np.resize(
            np.asarray([311, 444], dtype=np.int32),
            len(points),
        )
        voxel_map = _FakeVoxelMap(
            points,
            {
                "shelf": np.full(len(points), 0.13, dtype=np.float32),
                "wall": np.full(len(points), 0.11, dtype=np.float32),
            },
            source_obs_ids,
        )
        common = dict(
            competition_class_names=["shelf", "wall"],
            min_similarity=0.09,
            min_score_margin=0.005,
            dbscan_eps_m=0.15,
            dbscan_min_samples=8,
            min_cluster_points=30,
            class_min_cluster_points={"shelf": 30},
            class_min_height_m={"shelf": 0.50},
            class_min_horizontal_span_m={"shelf": 0.50},
            class_min_horizontal_minor_span_m={"shelf": 0.18},
            topk_per_class=100,
        )

        without_slab = semantic_fixture_candidates(
            voxel_map,
            ["shelf"],
            **common,
        )
        with_slab = semantic_fixture_candidates(
            voxel_map,
            ["shelf"],
            horizontal_slab_classes=["shelf"],
            **common,
        )

        self.assertEqual([], without_slab)
        self.assertEqual(1, len(with_slab))
        self.assertEqual(24, with_slab[0]["num_points"])
        self.assertTrue(
            with_slab[0]["horizontal_slab_prior"]["passed"]
        )
        self.assertEqual(2, with_slab[0]["initial_seen_checks"])
        tracks: list[dict] = []
        associate_fixture_tracks(
            with_slab,
            tracks,
            0.8,
            frame_count=460,
        )
        confirmed = confirmed_fixture_tracks(
            tracks,
            frame_count=460,
            min_confirmations=2,
            max_missed_checks=3,
            check_every=20,
        )
        self.assertEqual(["shelf_1"], [item["object_id"] for item in confirmed])

    def test_full_taxonomy_competition_rejects_non_fixture_points(self) -> None:
        points = np.asarray(
            [[0.08 * row, 0.08 * col, 0.4] for row in range(5) for col in range(5)],
            dtype=np.float32,
        )
        voxel_map = _FakeVoxelMap(
            points,
            {
                "bed": np.full(points.shape[0], 0.20, dtype=np.float32),
                "floor": np.full(points.shape[0], 0.25, dtype=np.float32),
            },
        )

        candidates = semantic_fixture_candidates(
            voxel_map,
            ["bed"],
            competition_class_names=["bed", "floor"],
            min_similarity=0.10,
            dbscan_eps_m=0.12,
            dbscan_min_samples=4,
            min_cluster_points=20,
            topk_per_class=100,
        )

        self.assertEqual([], candidates)

    def test_prompt_ensemble_recovers_cafe_table_without_changing_label(self) -> None:
        points = np.asarray(
            [[0.08 * row, 0.08 * col, 0.4] for row in range(5) for col in range(5)],
            dtype=np.float32,
        )
        voxel_map = _FakeVoxelMap(
            points,
            {
                "table": np.full(points.shape[0], 0.10, dtype=np.float32),
                "cafe table": np.full(points.shape[0], 0.20, dtype=np.float32),
                "grocery shelf": np.full(points.shape[0], 0.15, dtype=np.float32),
            },
        )
        common = dict(
            competition_class_names=["table", "grocery shelf"],
            min_similarity=0.085,
            dbscan_eps_m=0.12,
            dbscan_min_samples=4,
            min_cluster_points=20,
            topk_per_class=100,
        )

        without_alias = semantic_fixture_candidates(
            voxel_map,
            ["table"],
            **common,
        )
        with_alias = semantic_fixture_candidates(
            voxel_map,
            ["table"],
            class_prompt_aliases={"table": ["cafe table"]},
            **common,
        )

        self.assertEqual([], without_alias)
        self.assertEqual(1, len(with_alias))
        self.assertEqual("table", with_alias[0]["class_name"])
        self.assertAlmostEqual(0.20, with_alias[0]["confidence"], places=5)

    def test_hotel_fixture_footprint_guard_rejects_thin_wall_planes(self) -> None:
        cases = {
            # Reproduces the geometry of hotel shelf_5: a tall wall strip with
            # enough extent and points to pass the old shelf-only span checks.
            "shelf": {
                "points": np.asarray(
                    [
                        [0.04 * x, 0.10 * y, 0.25 * z]
                        for x in range(4)
                        for y in range(10)
                        for z in range(2)
                    ],
                    dtype=np.float32,
                ),
                "min_points": 30,
                "minor_span": 0.18,
            },
            # Reproduces hotel desk_2: a wall-aligned cluster whose 0.33 m
            # short side and 86 points barely cleared the former thresholds.
            "desk": {
                "points": np.asarray(
                    [
                        [0.10 * x, 0.15 * y, 0.25 * z]
                        for x in range(4)
                        for y in range(10)
                        for z in range(3)
                    ],
                    dtype=np.float32,
                ),
                "min_points": 80,
                "minor_span": 0.40,
            },
            # Reproduces the hotel door-plane fragment classified as stand_1:
            # it has enough points and height to confirm over time, but only
            # two millimetres of observed horizontal thickness.
            "stand": {
                "points": np.asarray(
                    [
                        [0.102675 * x, 0.002 * y, 0.1464 * z]
                        for x in range(5)
                        for y in range(2)
                        for z in range(4)
                    ],
                    dtype=np.float32,
                ),
                "min_points": 30,
                "minor_span": 0.08,
            },
        }

        for class_name, case in cases.items():
            with self.subTest(class_name=class_name):
                points = case["points"]
                voxel_map = _FakeVoxelMap(
                    points,
                    {class_name: np.full(points.shape[0], 0.12, dtype=np.float32)},
                )
                common = dict(
                    min_similarity=0.10,
                    dbscan_eps_m=0.18,
                    dbscan_min_samples=4,
                    min_cluster_points=case["min_points"],
                    topk_per_class=1000,
                )

                self.assertEqual(
                    1,
                    len(semantic_fixture_candidates(voxel_map, [class_name], **common)),
                )
                self.assertEqual(
                    [],
                    semantic_fixture_candidates(
                        voxel_map,
                        [class_name],
                        class_min_horizontal_minor_span_m={
                            class_name: case["minor_span"]
                        },
                        **common,
                    ),
                )

    def test_semantic_map_visualization_hides_only_synthetic_far_boundary(self) -> None:
        explored = np.zeros((100, 100), dtype=bool)
        explored[45:56, 45:56] = True
        obstacles = np.zeros_like(explored)
        obstacles[:10, :] = True
        obstacles[-10:, :] = True
        obstacles[:, :10] = True
        obstacles[:, -10:] = True
        obstacles[50, 56] = True

        display_obstacles, display_explored, crop = semantic_map_visualization_layers(
            obstacles,
            explored,
            robot_grid=(50, 50),
            obstacle_context_cells=3,
            crop_padding_cells=4,
        )

        self.assertTrue(display_obstacles[50, 56])
        self.assertFalse(display_obstacles[0, 0])
        self.assertEqual(int(explored.sum()), int(display_explored.sum()))
        self.assertLess(crop[0].stop - crop[0].start, explored.shape[0])
        self.assertLess(crop[1].stop - crop[1].start, explored.shape[1])

    def test_rerun_world_model_starts_with_floor_and_frontier_only(self) -> None:
        frontier = {
            "ok": True,
            "mode": "frontier_exploration",
            "priority": 10,
            "goal_xyt": [1.2, -0.5, 0.3],
        }

        graph = build_rerun_relation_graph_snapshot(
            [],
            [],
            navigation_command=frontier,
        )
        queue = make_rerun_navigation_queue_markdown(
            [],
            [],
            navigation_command=frontier,
        )

        self.assertEqual(["floor_0"], graph["node_ids"])
        self.assertEqual([], graph["edges"])
        self.assertIn("FRONTIER only", queue)
        self.assertIn("P10 · FRONTIER", queue)
        self.assertNotIn("P100 · fixture inspection", queue)

    def test_fixture_world_model_and_inspection_queue_use_independent_class_sets(self) -> None:
        fixtures = [
            {
                "object_id": "bed_1",
                "class_name": "bed",
                "center": [1.0, 0.0, 0.5],
                "confidence": 0.8,
            },
            {
                "object_id": "desk_1",
                "class_name": "desk",
                "center": [2.0, 0.0, 0.5],
                "confidence": 0.7,
            },
        ]
        inspection_classes = resolve_fixture_inspection_classes(
            ["bed", "desk"],
            "bed",
        )
        pending = pending_fixture_inspection_candidates(
            fixtures,
            inspection_classes,
            [],
            association_distance_m=0.8,
            current_frame=20,
        )
        graph = build_rerun_relation_graph_snapshot(fixtures, [])
        queue = make_rerun_navigation_queue_markdown(
            fixtures,
            pending,
            fixture_classes=["bed", "desk"],
            fixture_inspection_classes=inspection_classes,
        )

        self.assertEqual(["bed"], inspection_classes)
        self.assertEqual(["bed_1"], [item["object_id"] for item in pending])
        self.assertIn("desk_1", graph["node_ids"])
        self.assertIn("`bed_1`", queue)
        self.assertNotIn("`desk_1`", queue)
        self.assertIn("在线识别全类:** bed, desk", queue)
        self.assertIn("主动精检子集:** bed", queue)

        self.assertEqual(
            ["bed", "desk"],
            resolve_fixture_inspection_classes(["bed", "desk"], None),
        )
        self.assertEqual(
            [],
            resolve_fixture_inspection_classes(["bed", "desk"], ""),
        )
        with self.assertRaises(ValueError):
            resolve_fixture_inspection_classes(["bed", "desk"], "shelf")

    def test_rerun_hierarchy_floor_only_image_is_nonempty(self) -> None:
        graph = build_rerun_relation_graph_snapshot([], [])
        layout = build_rerun_relation_hierarchy_layout(graph)
        image = render_rerun_relation_hierarchy(graph)

        self.assertTrue(layout["empty"])
        self.assertEqual({"floor_0"}, set(layout["nodes"]))
        self.assertGreaterEqual(layout["width"], 960)
        self.assertGreaterEqual(layout["height"], 380)
        self.assertEqual((layout["height"], layout["width"], 3), image.shape)
        self.assertGreater(float(image.std()), 5.0)

    def test_rerun_hierarchy_keeps_all_fixtures_on_one_second_level_row(self) -> None:
        fixtures = [
            {"object_id": "bed_1", "class_name": "bed"},
            {"object_id": "desk_1", "class_name": "desk"},
            {"object_id": "nightstand_1", "class_name": "nightstand"},
            {"object_id": "shelf_1", "class_name": "shelf"},
            {"object_id": "stand_1", "class_name": "stand"},
        ]
        graph = build_rerun_relation_graph_snapshot(fixtures, [])
        # Even a legacy wrap limit of one must not split a semantic level.
        layout = build_rerun_relation_hierarchy_layout(
            graph,
            max_fixture_groups_per_row=1,
        )
        image = render_rerun_relation_hierarchy(graph)

        floor = layout["nodes"]["floor_0"]
        fixture_nodes = [layout["nodes"][item["object_id"]] for item in fixtures]
        self.assertTrue(
            all(node["center"][1] > floor["center"][1] for node in fixture_nodes)
        )
        self.assertEqual(1, len({node["center"][1] for node in fixture_nodes}))
        for left, right in zip(fixture_nodes, fixture_nodes[1:]):
            self.assertLessEqual(left["bbox"][2], right["bbox"][0])
        self.assertGreater(layout["width"], 960)
        self.assertEqual((layout["height"], layout["width"], 3), image.shape)
        self.assertGreater(float(image.std()), 5.0)

    def test_rerun_hierarchy_fine_objects_stay_below_their_fixture(self) -> None:
        fixtures = [
            {"object_id": "bed_1", "class_name": "bed"},
            {"object_id": "desk_1", "class_name": "desk"},
        ]
        fine_tracks = [
            {
                "object_id": "cup_1",
                "class_name": "cup",
                "parent_id": "desk_1",
                "parent_relation": "on",
                "seen_checks": 2,
            },
            {
                "object_id": "pen_1",
                "class_name": "pen",
                "parent_id": "desk_1",
                "parent_relation": "near",
                "seen_checks": 3,
            },
            {
                "object_id": "notebook_1",
                "class_name": "notebook",
                "parent_id": "bed_1",
                "parent_relation": "on",
                "seen_checks": 2,
            },
        ]
        graph = build_rerun_relation_graph_snapshot(fixtures, fine_tracks)
        layout = build_rerun_relation_hierarchy_layout(graph)
        image = render_rerun_relation_hierarchy(graph)

        desk = layout["nodes"]["desk_1"]
        cup = layout["nodes"]["cup_1"]
        pen = layout["nodes"]["pen_1"]
        notebook = layout["nodes"]["notebook_1"]
        self.assertEqual("desk_1", cup["parent_id"])
        self.assertEqual("desk_1", pen["parent_id"])
        self.assertGreater(cup["bbox"][1], desk["bbox"][3])
        self.assertGreater(pen["bbox"][1], desk["bbox"][3])
        self.assertEqual(
            1,
            len(
                {
                    cup["center"][1],
                    pen["center"][1],
                    notebook["center"][1],
                }
            ),
        )
        self.assertNotEqual(cup["center"][0], pen["center"][0])
        self.assertEqual("near", pen["relation"])
        self.assertEqual((layout["height"], layout["width"], 3), image.shape)
        self.assertGreater(float(image.std()), 5.0)

    def test_rerun_world_model_adds_fixture_fine_nodes_and_priority_queue(self) -> None:
        fixtures = [
            {"object_id": "bed_1", "class_name": "bed", "confidence": 0.8},
            {"object_id": "desk_1", "class_name": "desk", "confidence": 0.7},
        ]
        fine_tracks = [
            {
                "object_id": "cup_1",
                "class_name": "cup",
                "parent_id": "bed_1",
                "parent_relation": "on",
                "seen_checks": 3,
            },
            {
                "object_id": "pen_1",
                "class_name": "pen",
                "parent_id": "unconfirmed_table_1",
                "parent_relation": "on",
            },
        ]
        active = {
            "ok": True,
            "mode": "inspect_support_object",
            "priority": 100,
            "goal_xyt": [2.0, 1.0, 0.0],
            "target_object": fixtures[0],
        }
        frontier = {
            "ok": True,
            "mode": "frontier_exploration",
            "priority": 10,
            "goal_xyt": [-1.0, 0.5, 1.2],
        }

        graph = build_rerun_relation_graph_snapshot(
            fixtures,
            fine_tracks,
            navigation_command=active,
            visited_fixtures=[fixtures[1]],
        )
        queue = make_rerun_navigation_queue_markdown(
            fixtures,
            fixtures,
            navigation_command=active,
            frontier_fallback=frontier,
            visited_fixtures=[fixtures[1]],
            dynamic_memory_tracks=fine_tracks,
        )

        self.assertEqual({"floor_0", "bed_1", "desk_1", "cup_1", "pen_1"}, set(graph["node_ids"]))
        self.assertIn(("bed_1", "floor_0"), graph["edges"])
        self.assertIn(("cup_1", "bed_1"), graph["edges"])
        self.assertIn(("pen_1", "floor_0"), graph["edges"])
        self.assertIn("P100 · fixture inspection", queue)
        self.assertIn("ACTIVE", queue)
        self.assertIn("`desk_1`", queue)
        self.assertIn("P10 · frontier fallback", queue)
        self.assertIn("fine/dynamic tracks: 2", queue)

        retained = build_rerun_relation_graph_snapshot(
            [],
            [],
            navigation_command={
                "priority": 10,
                "mode": "frontier_exploration",
                "goal_xyt": [0.0, 0.0, 0.0],
            },
            visited_fixtures=[fixtures[1]],
        )
        self.assertIn("desk_1", retained["node_ids"])

    def test_verified_online_fine_handoff_marks_parent_after_capture(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            handoff = Path(temporary) / "online_fine_tracks_latest.json"
            handoff.write_text(
                json.dumps(
                    {
                        "tracks": [
                            {
                                "graph_node_id": "bed_1::local::capture::notebook_1",
                                "object_id": "notebook_1",
                                "class_name": "notebook",
                                "parent_id": "bed_1",
                                "parent_relation": "on",
                                "source": "verified_active_fine_inspection",
                                "vlm_verified": True,
                            }
                        ],
                        "ground_truth_used": False,
                    }
                ),
                encoding="utf-8",
            )
            online = load_online_fine_tracks(handoff)
            merged = merge_display_fine_tracks([], online)
            graph = build_rerun_relation_graph_snapshot(
                [{"object_id": "bed_1", "class_name": "bed"}],
                merged,
                visited_fixtures=[{"object_id": "bed_1", "class_name": "bed"}],
            )
            bed_label = graph["labels"][graph["node_ids"].index("bed_1")]
            self.assertIn("FINE INSPECTED", bed_label)
            self.assertIn("notebook_1", graph["node_ids"])

            handoff.write_text(
                json.dumps({"tracks": online, "ground_truth_used": True}),
                encoding="utf-8",
            )
            self.assertEqual([], load_online_fine_tracks(handoff))

    def test_completed_empty_inspection_is_not_shown_as_pending(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            handoff = Path(temporary) / "online_fine_tracks_latest.json"
            handoff.write_text(
                json.dumps(
                    {
                        "tracks": [],
                        "completed_parent_ids": ["bed_1"],
                        "ground_truth_used": False,
                    }
                ),
                encoding="utf-8",
            )
            completed = load_online_fine_completed_parent_ids(handoff)
            graph = build_rerun_relation_graph_snapshot(
                [{"object_id": "bed_1", "class_name": "bed"}],
                [],
                visited_fixtures=[{"object_id": "bed_1", "class_name": "bed"}],
                fine_completed_parent_ids=completed,
            )
            bed_label = graph["labels"][graph["node_ids"].index("bed_1")]
            self.assertIn("FINE COMPLETE (0 NODES)", bed_label)

    def test_external_stop_drains_existing_markers_before_finalize(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            capture = Path(temporary)
            live_frames = capture / "live_frames"
            live_frames.mkdir()
            (live_frames / "000000.json").write_text(
                json.dumps({"image_id": 0}), encoding="utf-8"
            )
            (capture / "stop_capture.json").write_text("{}", encoding="utf-8")
            (capture / "frames.json").write_text("{}", encoding="utf-8")

            marker = wait_for_frame_marker(capture, 0, timeout_s=0.1, require_marker=True)
            self.assertEqual(0, marker["image_id"])
            with self.assertRaises(GracefulStopRequested):
                wait_for_frame_marker(capture, 1, timeout_s=0.1, require_marker=True)


if __name__ == "__main__":
    unittest.main()
