from __future__ import annotations

import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))

from live_simulated_dream_mapping import (  # noqa: E402
    classify_fixture_inspection_state,
    evaluate_vlm_false_fixture_rejections,
    fixture_semantic_stop_state,
    fixture_graph_stability,
    fixture_graph_stability_sample,
    resolve_runtime_device,
    world_model_stop_decision,
)
import simulated_world_model_experiment as EXPERIMENT_MODULE  # noqa: E402


def stable_graph_state() -> dict:
    candidates = [
        {
            "object_id": "bed_1",
            "class_name": "bed",
            "center": [-1.0, 0.0, 0.5],
        },
        {
            "object_id": "desk_1",
            "class_name": "desk",
            "center": [1.0, 0.0, 0.7],
        },
    ]
    samples = []
    for frame, offset in ((20, 0.00), (40, 0.03), (60, 0.05), (80, 0.07)):
        shifted = [
            {
                **candidate,
                "center": [
                    candidate["center"][0] + offset,
                    candidate["center"][1],
                    candidate["center"][2],
                ],
            }
            for candidate in candidates
        ]
        samples.append(
            fixture_graph_stability_sample(shifted, frame_count=frame)
        )
    return fixture_graph_stability(
        samples,
        required_stable_intervals=3,
        max_step_center_shift_m=0.25,
        max_total_center_shift_m=0.30,
    )


def converged_decision(
    inspection_state: dict,
    *,
    graph_state: dict | None = None,
    semantic_growth_ratio_abs: float = 0.02,
    frontier_density: float | None = 100.0 / 11000.0,
    no_valid_frontier_streak: int = 0,
    fixture_semantic_state: dict | None = None,
) -> dict:
    return world_model_stop_decision(
        auto_stop=True,
        processed_frames=400,
        min_frames=180,
        settled_exploration_frames=61,
        required_settled_exploration_frames=60,
        explored_growth_ratio=0.002,
        max_explored_growth_ratio=0.005,
        semantic_growth_ratio_abs=semantic_growth_ratio_abs,
        max_semantic_growth_ratio_abs=0.05,
        frontier_density=frontier_density,
        max_frontier_density=0.01,
        no_valid_frontier_streak=no_valid_frontier_streak,
        no_valid_frontier_frames=30,
        fixture_graph_state=graph_state or stable_graph_state(),
        inspection_state=inspection_state,
        fixture_semantic_state=fixture_semantic_state,
    )


class SimulatedWorldModelEarlyStopTest(unittest.TestCase):
    def test_explicit_cuda_request_fails_instead_of_falling_back(self) -> None:
        with mock.patch(
            "live_simulated_dream_mapping.torch.cuda.is_available",
            return_value=False,
        ):
            with self.assertRaisesRegex(RuntimeError, "refusing to fall back"):
                resolve_runtime_device("cuda")

    def test_implicit_device_keeps_nonformal_cpu_compatibility(self) -> None:
        with mock.patch(
            "live_simulated_dream_mapping.torch.cuda.is_available",
            return_value=False,
        ):
            self.assertEqual("cpu", resolve_runtime_device(None))

    @staticmethod
    def semantic_stop_state(
        *,
        processed_frames: int,
        last_check_frame: int | None,
        tracks: list[dict] | None = None,
        rejections: list[dict] | None = None,
        fixture_checks_required: bool = True,
        verification_required: bool = False,
    ) -> dict:
        return fixture_semantic_stop_state(
            fixture_checks_required=fixture_checks_required,
            processed_frames=processed_frames,
            last_check_frame=last_check_frame,
            fixture_tracks=tracks or [],
            fixture_candidate_rejections=rejections or [],
            min_confirmations=2,
            check_every=20,
            max_missed_checks=3,
            min_mean_score_margin=0.005,
            min_candidate_points=20,
            verification_required=verification_required,
        )

    @staticmethod
    def provisional_track(
        *,
        first_seen_frame: int = 440,
        last_seen_frame: int = 440,
        latest_source_obs_id: int = 439,
    ) -> dict:
        return {
            "object_id": "shelf_3",
            "class_name": "shelf",
            "seen_checks": 1,
            "first_seen_frame": first_seen_frame,
            "last_seen_frame": last_seen_frame,
            "latest_source_obs_id": latest_source_obs_id,
            "source_obs_ids": [latest_source_obs_id],
            "num_points": 24,
            "mean_score_margin": 0.014,
        }

    def test_stop_waits_for_fresh_fixture_semantic_check(self) -> None:
        inspection = {
            "success_complete": True,
            "partial_terminal": False,
            "in_progress_ids": [],
            "unresolved_ids": [],
        }
        stale = self.semantic_stop_state(
            processed_frames=457,
            last_check_frame=440,
        )
        fresh = self.semantic_stop_state(
            processed_frames=460,
            last_check_frame=460,
        )

        stale_decision = converged_decision(
            inspection,
            fixture_semantic_state=stale,
        )
        fresh_decision = converged_decision(
            inspection,
            fixture_semantic_state=fresh,
        )

        self.assertFalse(stale_decision["stop"])
        self.assertEqual(
            "fixture_semantic_check_stale",
            stale_decision["reason"],
        )
        self.assertTrue(fresh_decision["stop"])

    def test_inflight_selective_vlm_blocks_successful_auto_stop(self) -> None:
        state = self.semantic_stop_state(
            processed_frames=460,
            last_check_frame=460,
            tracks=[
                {
                    **self.provisional_track(
                        first_seen_frame=420,
                        last_seen_frame=460,
                        latest_source_obs_id=459,
                    ),
                    "seen_checks": 3,
                    "online_vlm_verification": {
                        "status": "in_flight",
                        "reason": "asynchronous_vlm_request_submitted",
                    },
                }
            ],
            verification_required=True,
        )
        self.assertFalse(state["ready"])
        self.assertEqual(["shelf_3"], state["blocking_verification_ids"])

    def test_stale_selective_vlm_is_audited_but_does_not_block_stop(self) -> None:
        state = self.semantic_stop_state(
            processed_frames=500,
            last_check_frame=500,
            tracks=[
                {
                    **self.provisional_track(
                        first_seen_frame=400,
                        last_seen_frame=500,
                        latest_source_obs_id=499,
                    ),
                    "seen_checks": 3,
                    "online_vlm_verification": {
                        "status": "in_flight",
                        "reason": "asynchronous_vlm_request_submitted",
                        "submitted_at_frame": 420,
                    },
                }
            ],
            verification_required=True,
        )
        self.assertTrue(state["ready"])
        self.assertEqual([], state["blocking_verification_ids"])
        self.assertEqual(["shelf_3"], state["expired_verification_ids"])

    def test_recent_provisional_blocks_only_until_next_check(self) -> None:
        track = self.provisional_track()
        at_birth = self.semantic_stop_state(
            processed_frames=440,
            last_check_frame=440,
            tracks=[track],
        )
        just_before_next_check = self.semantic_stop_state(
            processed_frames=459,
            last_check_frame=459,
            tracks=[track],
        )
        at_next_check = self.semantic_stop_state(
            processed_frames=460,
            last_check_frame=460,
            tracks=[track],
        )

        self.assertEqual(["shelf_3"], at_birth["blocking_provisional_ids"])
        self.assertEqual(
            ["shelf_3"],
            just_before_next_check["blocking_provisional_ids"],
        )
        self.assertEqual([], at_next_check["blocking_provisional_ids"])
        self.assertTrue(at_next_check["ready"])

    def test_new_source_refreshes_provisional_but_hard_age_caps_it(self) -> None:
        refreshed = self.provisional_track(
            first_seen_frame=440,
            last_seen_frame=460,
            latest_source_obs_id=459,
        )
        recent = self.semantic_stop_state(
            processed_frames=460,
            last_check_frame=460,
            tracks=[refreshed],
        )
        over_hard_cap = self.semantic_stop_state(
            processed_frames=500,
            last_check_frame=500,
            tracks=[
                self.provisional_track(
                    first_seen_frame=440,
                    last_seen_frame=500,
                    latest_source_obs_id=499,
                )
            ],
        )

        self.assertEqual(["shelf_3"], recent["blocking_provisional_ids"])
        self.assertEqual([], over_hard_cap["blocking_provisional_ids"])

    def test_cross_class_conflict_requires_new_source_to_refresh(self) -> None:
        def rejection(frame: int, source: int) -> dict:
            return {
                "class_name": "shelf",
                "num_points": 28,
                "mean_score_margin": 0.014,
                "source_obs_ids": [source],
                "latest_source_obs_id": source,
                "rejection_reason": "late_cross_class_spatial_conflict",
                "rejected_at_frame": frame,
                "conflicting_track": {"object_id": "bed_1"},
            }

        first = rejection(440, 439)
        repeated = rejection(460, 439)
        stale_repeat = self.semantic_stop_state(
            processed_frames=460,
            last_check_frame=460,
            rejections=[first, repeated],
        )
        refreshed = self.semantic_stop_state(
            processed_frames=460,
            last_check_frame=460,
            rejections=[first, rejection(460, 459)],
        )

        self.assertEqual([], stale_repeat["blocking_conflict_keys"])
        self.assertEqual(
            ["shelf:bed_1"],
            refreshed["blocking_conflict_keys"],
        )

    def test_no_fixture_classes_do_not_require_semantic_check(self) -> None:
        state = self.semantic_stop_state(
            processed_frames=400,
            last_check_frame=None,
            fixture_checks_required=False,
        )
        self.assertTrue(state["check_fresh"])
        self.assertTrue(state["ready"])

    @staticmethod
    def rejection_evidence(
        capture_id: str,
        goal_id: str,
        corrected_label: str,
    ) -> dict:
        return {
            "target_id": "shelf_1",
            "capture_id": capture_id,
            "goal_id": goal_id,
            "goal_xyt": [
                1.0 if capture_id == "capture_1" else 2.0,
                0.0,
                0.0,
            ],
            "class_name": "shelf",
            "status": "failed",
            "support_view_contract": {"passed": True},
            "parent_fixture_verification": {
                "schema_version": "dream/target_support_mllm_verification/v1",
                "status": "corrected_different_fixture",
                "passed": False,
                "answer": False,
                "confidence": 0.95,
                "requested_label": "shelf",
                "identified_label": corrected_label,
                "evidence_source": "independent_target_support_crop_and_full_image_mllm",
                "independent_of_small_object_inventory": True,
                "detector_confidence_withheld_from_vlm": True,
                "api_usage": {"total_tokens": 321},
                "ground_truth_used": False,
            },
            "ground_truth_used": False,
        }

    def test_false_fixture_rejection_requires_two_distinct_consistent_views(self) -> None:
        first = self.rejection_evidence(
            "capture_1", "shelf_1:viewpoint:1", "Cabinet"
        )
        second = self.rejection_evidence(
            "capture_2", "shelf_1:viewpoint:2", "cabinet"
        )
        one_view = evaluate_vlm_false_fixture_rejections([first])
        self.assertEqual([], one_view["rejected_false_ids"])

        accepted = evaluate_vlm_false_fixture_rejections([first, second])
        self.assertEqual(["shelf_1"], accepted["rejected_false_ids"])

        duplicate_capture = evaluate_vlm_false_fixture_rejections(
            [first, {**second, "capture_id": "capture_1"}]
        )
        self.assertEqual([], duplicate_capture["rejected_false_ids"])

        inconsistent = evaluate_vlm_false_fixture_rejections(
            [
                first,
                self.rejection_evidence(
                    "capture_2", "shelf_1:viewpoint:2", "wall"
                ),
            ]
        )
        self.assertEqual([], inconsistent["rejected_false_ids"])

        missing_explicit_no = {
            **second,
            "capture_id": "capture_3",
            "goal_xyt": [3.0, 0.0, 0.0],
            "parent_fixture_verification": {
                **second["parent_fixture_verification"],
                "answer": None,
            },
        }
        self.assertEqual(
            [],
            evaluate_vlm_false_fixture_rejections(
                [first, missing_explicit_no]
            )["rejected_false_ids"],
        )
        missing_usage = {
            **second,
            "parent_fixture_verification": {
                **second["parent_fixture_verification"],
                "api_usage": {},
            },
        }
        self.assertEqual(
            [],
            evaluate_vlm_false_fixture_rejections(
                [first, missing_usage]
            )["rejected_false_ids"],
        )

    def test_fine_child_object_cannot_reject_its_parent_fixture(self) -> None:
        first = self.rejection_evidence(
            "capture_1", "nightstand_2:viewpoint:1", "lamp"
        )
        second = self.rejection_evidence(
            "capture_2", "nightstand_2:viewpoint:2", "lamp"
        )
        for evidence in (first, second):
            evidence["target_id"] = "nightstand_2"
            evidence["class_name"] = "nightstand"
            evidence["parent_fixture_verification"]["requested_label"] = "nightstand"

        result = evaluate_vlm_false_fixture_rejections([first, second])

        self.assertEqual([], result["rejected_false_ids"])
        self.assertNotIn("nightstand_2", result["targets"])

    def test_layered_stop_profile_is_serialized_for_the_runner(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            config = {
                "experiment": {"output_root": str(root)},
                "simulation": {"scene": "hotel_suite_large"},
                "taxonomy": {"fixture_classes": ["bed", "nightstand"]},
                "exploration": {
                    "auto_stop": True,
                    "auto_stop_min_frames": 180,
                    "auto_stop_window_frames": 60,
                    "auto_stop_max_frontier_density": 0.01,
                    "auto_stop_no_valid_frontier_frames": 30,
                    "auto_stop_settled_exploration_frames": 60,
                    "auto_stop_fixture_graph_stable_intervals": 3,
                    "auto_stop_fixture_graph_max_step_center_shift_m": 0.25,
                    "auto_stop_fixture_graph_max_total_center_shift_m": 0.30,
                    "auto_stop_max_explored_growth_ratio": 0.005,
                    "auto_stop_max_semantic_growth_ratio": 0.05,
                },
            }
            env_path = root / "episode.env"
            with mock.patch.object(EXPERIMENT_MODULE, "LAST_ENV", env_path):
                EXPERIMENT_MODULE.write_env(
                    EXPERIMENT_MODULE.episode_layout(
                        config, "early_stop_test"
                    ),
                    root / "config.yaml",
                    config,
                )
            environment = env_path.read_text(encoding="utf-8")
            for expected in (
                'export SIM_AUTO_STOP_MIN_FRAMES="180"',
                'export SIM_AUTO_STOP_WINDOW="60"',
                'export SIM_AUTO_STOP_MAX_FRONTIER_DENSITY="0.01"',
                'export SIM_AUTO_STOP_NO_VALID_FRONTIER_FRAMES="30"',
                'export SIM_AUTO_STOP_SETTLED_EXPLORATION_FRAMES="60"',
                'export SIM_AUTO_STOP_FIXTURE_GRAPH_STABLE_INTERVALS="3"',
                'export SIM_AUTO_STOP_FIXTURE_GRAPH_MAX_STEP_CENTER_SHIFT="0.25"',
                'export SIM_AUTO_STOP_FIXTURE_GRAPH_MAX_TOTAL_CENTER_SHIFT="0.3"',
                'export SIM_AUTO_STOP_MAX_EXPLORED_GROWTH="0.005"',
                'export SIM_AUTO_STOP_MAX_SEMANTIC_GROWTH="0.05"',
            ):
                self.assertIn(expected, environment)

    def test_completed_and_explicit_false_rejection_close_successfully(self) -> None:
        state = classify_fixture_inspection_state(
            known_target_ids={"bed_1", "shelf_1"},
            completed_ids={"bed_1"},
            rejected_false_ids={"shelf_1"},
        )
        self.assertTrue(state["success_complete"])
        self.assertEqual(["shelf_1"], state["rejected_false_ids"])

        decision = converged_decision(state)
        self.assertTrue(decision["stop"])
        self.assertTrue(decision["success"])
        self.assertEqual("success", decision["completion_status"])
        self.assertEqual("world_model_converged", decision["reason"])

    def test_converged_fixture_search_with_empty_graph_stops_as_partial_failure(self) -> None:
        state = classify_fixture_inspection_state(
            known_target_ids=set(), completed_ids=set()
        )
        semantic = self.semantic_stop_state(
            processed_frames=400,
            last_check_frame=400,
            tracks=[],
            fixture_checks_required=True,
        )
        empty_graph_samples = [
            fixture_graph_stability_sample([], frame_count=frame)
            for frame in (340, 360, 380, 400)
        ]
        empty_graph = fixture_graph_stability(
            empty_graph_samples,
            required_stable_intervals=3,
            max_step_center_shift_m=0.25,
            max_total_center_shift_m=0.30,
        )

        decision = converged_decision(
            state,
            graph_state=empty_graph,
            fixture_semantic_state=semantic,
        )

        self.assertTrue(decision["stop"])
        self.assertFalse(decision["success"])
        self.assertEqual("partial_failure", decision["completion_status"])
        self.assertEqual(
            "map_converged_without_confirmed_fixtures",
            decision["reason"],
        )
        self.assertTrue(decision["conditions"]["fixture_graph_empty"])

    def test_large_negative_explored_change_is_not_stable(self) -> None:
        state = classify_fixture_inspection_state(
            known_target_ids={"bed_1"}, completed_ids={"bed_1"}
        )
        decision = world_model_stop_decision(
            auto_stop=True,
            processed_frames=400,
            min_frames=180,
            settled_exploration_frames=61,
            required_settled_exploration_frames=60,
            explored_growth_ratio=-0.20,
            max_explored_growth_ratio=0.005,
            semantic_growth_ratio_abs=0.01,
            max_semantic_growth_ratio_abs=0.05,
            frontier_density=0.0,
            max_frontier_density=0.01,
            no_valid_frontier_streak=30,
            no_valid_frontier_frames=30,
            fixture_graph_state=stable_graph_state(),
            inspection_state=state,
        )
        self.assertFalse(decision["stop"])
        self.assertFalse(decision["conditions"]["growth_stable"])

    def test_abandoned_targets_are_partial_and_never_success(self) -> None:
        # Regression for hotel_full_adaptive_focus_seed007_20260723_103104:
        # four completed parents and four failure-budget abandonments made the
        # old schedulable queue look empty at frame 325.
        completed = {"bed_1", "bed_2", "desk_1", "shelf_3"}
        abandoned = {
            "nightstand_1",
            "nightstand_2",
            "nightstand_3",
            "shelf_2",
        }
        state = classify_fixture_inspection_state(
            known_target_ids=completed | abandoned,
            completed_ids=completed,
            abandoned_ids=abandoned,
        )
        self.assertFalse(state["success_complete"])
        self.assertTrue(state["partial_terminal"])
        self.assertEqual(4, state["terminal_failed_count"])

        decision = converged_decision(state)
        self.assertTrue(decision["stop"])
        self.assertFalse(decision["success"])
        self.assertEqual("partial_failure", decision["completion_status"])
        self.assertEqual(
            "map_converged_with_unresolved_inspections", decision["reason"]
        )

    def test_deferred_and_waiting_targets_cannot_stop_before_retry(self) -> None:
        state = classify_fixture_inspection_state(
            known_target_ids={"bed_1", "nightstand_1", "shelf_2"},
            completed_ids={"bed_1"},
            deferred_ids={"nightstand_1"},
        )
        self.assertEqual(["nightstand_1"], state["deferred_ids"])
        self.assertEqual(["shelf_2"], state["waiting_ids"])
        self.assertFalse(state["success_complete"])

        decision = converged_decision(state)
        self.assertFalse(decision["stop"])
        self.assertFalse(decision["success"])
        self.assertFalse(
            decision["conditions"]["inspection_partial_terminal"]
        )
        self.assertCountEqual(
            ["nightstand_1", "shelf_2"],
            decision["unresolved_inspection_ids"],
        )

    def test_in_progress_or_pending_capture_blocks_even_partial_stop(self) -> None:
        for kwargs in (
            {"in_progress_ids": {"bed_1"}},
            {"pending_capture_ids": {"bed_1"}},
            {"retry_blocked_ids": {"bed_1"}},
            {"active_id": "bed_1"},
        ):
            with self.subTest(kwargs=kwargs):
                state = classify_fixture_inspection_state(
                    known_target_ids={"bed_1"},
                    **kwargs,
                )
                self.assertEqual(["bed_1"], state["in_progress_ids"])
                decision = converged_decision(state)
                self.assertFalse(decision["stop"])
                self.assertFalse(decision["success"])
                self.assertFalse(
                    decision["conditions"]["no_inspection_in_progress"]
                )

    def test_graph_requires_three_stable_intervals_not_one_snapshot(self) -> None:
        candidate = {
            "object_id": "bed_1",
            "class_name": "bed",
            "center": [0.0, 0.0, 0.5],
        }
        samples = [
            fixture_graph_stability_sample([candidate], frame_count=frame)
            for frame in (20, 40, 60)
        ]
        state = fixture_graph_stability(
            samples, required_stable_intervals=3
        )
        self.assertFalse(state["stable"])
        self.assertEqual(4, state["required_sample_count"])

        samples.append(
            fixture_graph_stability_sample([candidate], frame_count=80)
        )
        self.assertTrue(
            fixture_graph_stability(
                samples, required_stable_intervals=3
            )["stable"]
        )

    def test_empty_fixture_graph_is_visible_but_cannot_claim_success(self) -> None:
        samples = [
            fixture_graph_stability_sample([], frame_count=frame)
            for frame in (20, 40, 60, 80)
        ]
        state = fixture_graph_stability(
            samples, required_stable_intervals=3
        )
        self.assertFalse(state["stable"])
        self.assertTrue(state["empty_graph"])

    def test_graph_identity_relation_and_geometry_changes_reset_stability(self) -> None:
        stable = [
            fixture_graph_stability_sample(
                [
                    {
                        "object_id": "bed_1",
                        "class_name": "bed",
                        "center": [0.0, 0.0, 0.5],
                    }
                ],
                frame_count=frame,
            )
            for frame in (20, 40, 60)
        ]
        changed_identity = fixture_graph_stability_sample(
            [
                {
                    "object_id": "bed_1",
                    "class_name": "bed",
                    "center": [0.0, 0.0, 0.5],
                },
                {
                    "object_id": "desk_1",
                    "class_name": "desk",
                    "center": [1.0, 0.0, 0.7],
                },
            ],
            frame_count=80,
        )
        identity_state = fixture_graph_stability(
            stable + [changed_identity], required_stable_intervals=3
        )
        self.assertFalse(identity_state["stable"])
        self.assertFalse(identity_state["signature_stable"])

        shifted = fixture_graph_stability_sample(
            [
                {
                    "object_id": "bed_1",
                    "class_name": "bed",
                    "center": [0.40, 0.0, 0.5],
                }
            ],
            frame_count=80,
        )
        geometry_state = fixture_graph_stability(
            stable + [shifted],
            required_stable_intervals=3,
            max_step_center_shift_m=0.25,
            max_total_center_shift_m=0.30,
        )
        self.assertFalse(geometry_state["stable"])
        self.assertTrue(geometry_state["signature_stable"])
        self.assertAlmostEqual(
            0.40, geometry_state["max_step_center_shift_m"]
        )

    def test_normalized_frontier_or_exhaustion_replaces_absolute_cell_gate(self) -> None:
        state = classify_fixture_inspection_state(
            known_target_ids={"bed_1"}, completed_ids={"bed_1"}
        )
        # 100 residual boundary cells used to fail the absolute <=20 rule, but
        # are below one percent of this reachable hotel map.
        density_decision = converged_decision(state)
        self.assertTrue(density_decision["stop"])
        self.assertTrue(
            density_decision["conditions"]["frontier_density_stable"]
        )

        exhausted_decision = converged_decision(
            state,
            frontier_density=0.03,
            no_valid_frontier_streak=30,
        )
        self.assertTrue(exhausted_decision["stop"])
        self.assertTrue(
            exhausted_decision["conditions"]["frontier_exhausted"]
        )

    def test_absolute_semantic_change_and_settling_are_required(self) -> None:
        state = classify_fixture_inspection_state(
            known_target_ids={"bed_1"}, completed_ids={"bed_1"}
        )
        unstable_semantics = converged_decision(
            state, semantic_growth_ratio_abs=0.08
        )
        self.assertFalse(unstable_semantics["stop"])
        self.assertFalse(
            unstable_semantics["conditions"]["growth_stable"]
        )

        insufficient_settling = world_model_stop_decision(
            auto_stop=True,
            processed_frames=400,
            min_frames=180,
            settled_exploration_frames=20,
            required_settled_exploration_frames=60,
            explored_growth_ratio=0.0,
            max_explored_growth_ratio=0.005,
            semantic_growth_ratio_abs=0.0,
            max_semantic_growth_ratio_abs=0.05,
            frontier_density=0.0,
            max_frontier_density=0.01,
            no_valid_frontier_streak=30,
            no_valid_frontier_frames=30,
            fixture_graph_state=stable_graph_state(),
            inspection_state=state,
        )
        self.assertFalse(insufficient_settling["stop"])
        self.assertFalse(
            insufficient_settling["conditions"][
                "enough_settled_exploration"
            ]
        )


if __name__ == "__main__":
    unittest.main()
