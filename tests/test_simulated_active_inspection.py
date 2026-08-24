from __future__ import annotations

import argparse
import importlib.util
import json
import os
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np
from PIL import Image


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from dream.simulation.inspection_capture import (  # noqa: E402
    active_inspection_execution_evidence,
    active_inspection_execution_state,
    active_inspection_attempt_identity,
    active_inspection_attempt_to_capture,
    build_support_view_contract,
    inspection_support_focus,
    offset_camera_look_target,
    ordered_camera_sweep_offsets,
    parse_camera_sweep_offsets_degrees,
    parse_class_depth_consistency_ratios,
    parse_class_projected_area_ratios,
    resolve_active_inspection_failure_reason,
    select_best_inspection_camera_candidate,
    serialize_camera_sweep_offsets_degrees,
    serialize_class_depth_consistency_ratios,
    serialize_class_projected_area_ratios,
)

SCRIPT = ROOT / "tools" / "prepare_simulated_inspection_replay.py"
SPEC = importlib.util.spec_from_file_location("prepare_simulated_inspection_replay", SCRIPT)
assert SPEC is not None and SPEC.loader is not None
MODULE = importlib.util.module_from_spec(SPEC)
sys.modules[SPEC.name] = MODULE
SPEC.loader.exec_module(MODULE)

WRAPPER_SCRIPT = ROOT / "tools" / "run_simulated_fine_inspection.py"
WRAPPER_SPEC = importlib.util.spec_from_file_location(
    "run_simulated_fine_inspection", WRAPPER_SCRIPT
)
assert WRAPPER_SPEC is not None and WRAPPER_SPEC.loader is not None
WRAPPER = importlib.util.module_from_spec(WRAPPER_SPEC)
sys.modules[WRAPPER_SPEC.name] = WRAPPER
WRAPPER_SPEC.loader.exec_module(WRAPPER)


class SimulatedActiveInspectionTest(unittest.TestCase):
    def test_camera_sweep_contexts_keep_two_contract_valid_alternates(
        self,
    ) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            candidates = []
            for index, (yaw, passed) in enumerate(
                ((0.0, True), (-10.0, True), (10.0, True), (0.0, False))
            ):
                rgb = root / f"rgb_{index}.png"
                Image.new("RGB", (64, 48), color=(index * 20, 0, 0)).save(
                    rgb
                )
                candidates.append(
                    {
                        "candidate_id": f"pan_tilt_{index:02d}",
                        "burst_index": index,
                        "yaw_offset_deg": yaw,
                        "pitch_offset_deg": 0.0,
                        "rgb_path": str(rgb),
                        "projected_bbox_xyxy": [5, 5, 55, 40],
                        "score": 10 - index,
                        "support_view_contract": {"passed": passed},
                    }
                )

            contexts = MODULE.alternate_camera_sweep_contexts(
                {
                    "selected_burst_index": 0,
                    "candidates": candidates,
                }
            )

        self.assertEqual(
            ["pan_tilt_01", "pan_tilt_02"],
            [item["candidate_id"] for item in contexts],
        )
        self.assertTrue(all(item["fixed_base_position"] for item in contexts))
        self.assertTrue(
            all(not item["ground_truth_used"] for item in contexts)
        )

    def test_camera_sweep_reuses_burst_budget_for_distinct_angles(self) -> None:
        candidates = ordered_camera_sweep_offsets(
            yaw_offsets_deg=[-10, 0, 10],
            pitch_offsets_deg=[-8, 0, 8],
            max_candidates=5,
        )

        self.assertEqual(5, len(candidates))
        self.assertEqual(
            (0.0, 0.0),
            (
                candidates[0]["yaw_offset_deg"],
                candidates[0]["pitch_offset_deg"],
            ),
        )
        self.assertEqual(
            5,
            len(
                {
                    (
                        item["yaw_offset_deg"],
                        item["pitch_offset_deg"],
                    )
                    for item in candidates
                }
            ),
        )

    def test_camera_sweep_offsets_are_bounded_and_include_nominal_view(self) -> None:
        self.assertEqual(
            (-10.0, 0.0, 10.0),
            parse_camera_sweep_offsets_degrees("10,-10"),
        )
        self.assertEqual(
            "-10,0,10",
            serialize_camera_sweep_offsets_degrees([10, -10]),
        )
        with self.assertRaises(ValueError):
            parse_camera_sweep_offsets_degrees("-60,0,60")

    def test_camera_pan_rotates_look_target_without_moving_camera(self) -> None:
        target = offset_camera_look_target(
            [0.0, 0.0, 1.0],
            [1.0, 0.0, 1.0],
            yaw_offset_deg=10.0,
            pitch_offset_deg=0.0,
        )

        self.assertAlmostEqual(np.cos(np.deg2rad(10.0)), target[0], places=6)
        self.assertAlmostEqual(np.sin(np.deg2rad(10.0)), target[1], places=6)
        self.assertAlmostEqual(1.0, target[2], places=6)

    def test_camera_candidate_selection_prefers_contract_pass_over_sharp_crop(self) -> None:
        def candidate(
            *,
            index: int,
            passed: bool,
            coverage: float,
            depth: float,
            visual_score: float,
        ) -> dict[str, object]:
            return {
                "candidate_index": index,
                "burst_index": index,
                "projected_surface_coverage": coverage,
                "projected_area_ratio": 0.12,
                "depth_consistent_surface_ratio": depth,
                "projected_bbox_margin_clearance_px": [5.0] * 4,
                "score": visual_score,
                "support_view_contract": {
                    "passed": passed,
                    "min_projected_surface_coverage": 0.85,
                    "min_projected_support_area_ratio": 0.08,
                    "min_depth_consistent_surface_ratio": 0.35,
                    "image_margin_satisfied": True,
                },
            }

        selected = select_best_inspection_camera_candidate(
            [
                candidate(
                    index=0,
                    passed=False,
                    coverage=0.80,
                    depth=0.90,
                    visual_score=100.0,
                ),
                candidate(
                    index=1,
                    passed=True,
                    coverage=0.90,
                    depth=0.60,
                    visual_score=1.0,
                ),
            ]
        )

        self.assertEqual(1, selected["candidate_index"])

    def test_camera_candidate_selection_prefers_less_occluded_valid_view(self) -> None:
        candidates = []
        for index, coverage, depth in (
            (0, 1.0, 0.84),
            (1, 0.9955, 0.8527),
        ):
            candidates.append(
                {
                    "candidate_index": index,
                    "projected_surface_coverage": coverage,
                    "projected_area_ratio": 0.31,
                    "depth_consistent_surface_ratio": depth,
                    "projected_bbox_margin_clearance_px": [5.0] * 4,
                    "score": 1.0,
                    "support_view_contract": {
                        "passed": True,
                        "min_projected_surface_coverage": 0.85,
                        "min_projected_support_area_ratio": 0.08,
                        "min_depth_consistent_surface_ratio": 0.68,
                        "image_margin_satisfied": True,
                    },
                }
            )

        selected = select_best_inspection_camera_candidate(candidates)

        self.assertEqual(1, selected["candidate_index"])

    def test_vlm_fallback_uses_only_contract_valid_same_pose_candidates(self) -> None:
        capture = {
            "camera_orientation_sweep": {
                "selected_candidate_id": "pan_tilt_01"
            },
            "candidates": [
                {
                    "candidate_id": "pan_tilt_00",
                    "depth_consistent_surface_ratio": 0.84,
                    "projected_surface_coverage": 1.0,
                    "projected_area_ratio": 0.31,
                    "support_view_contract": {"passed": True},
                },
                {
                    "candidate_id": "pan_tilt_01",
                    "depth_consistent_surface_ratio": 0.85,
                    "projected_surface_coverage": 0.995,
                    "projected_area_ratio": 0.36,
                    "support_view_contract": {"passed": True},
                },
                {
                    "candidate_id": "pan_tilt_02",
                    "depth_consistent_surface_ratio": 0.99,
                    "projected_surface_coverage": 0.70,
                    "projected_area_ratio": 0.40,
                    "support_view_contract": {"passed": False},
                },
            ],
        }

        candidates = WRAPPER.camera_sweep_vlm_candidates(
            capture,
            max_candidates=3,
        )

        self.assertEqual(2, len(candidates))
        self.assertEqual("pan_tilt_01", candidates[0]["candidate_id"])
        self.assertTrue(
            all(
                candidate["support_view_contract"]["passed"]
                for candidate in candidates
            )
        )

    def test_camera_fallback_never_retries_after_verified_parent_network_failure(self) -> None:
        verified_parent = {
            "passed": True,
            "status": "verified",
            "evidence_source": (
                "independent_target_support_crop_and_full_image_mllm"
            ),
            "ground_truth_used": False,
        }
        occluded_parent = {
            "passed": False,
            "status": "nonfixture_foreground_occlusion",
            "evidence_source": (
                "independent_target_support_crop_and_full_image_mllm"
            ),
            "ground_truth_used": False,
        }

        self.assertFalse(
            WRAPPER.parent_verification_requires_camera_fallback(
                verified_parent
            )
        )
        self.assertTrue(
            WRAPPER.parent_verification_requires_camera_fallback(
                occluded_parent
            )
        )
        self.assertFalse(
            WRAPPER.parent_verification_requires_camera_fallback(None)
        )

    def test_materialized_camera_sweep_variant_preserves_original_capture(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            original = root / "producer_capture"
            burst = original / "burst"
            burst.mkdir(parents=True)
            (original / "base_pose.npy").write_bytes(b"base")
            sources = {}
            for name in (
                "rgb_path",
                "depth_path",
                "intrinsics_path",
                "camera_pose_path",
            ):
                path = burst / f"{name}.bin"
                path.write_bytes(name.encode())
                sources[name] = str(path)
            capture = {
                "capture_id": "capture_000001_bed_1",
                "capture_dir": str(original),
                "target_object_id": "bed_1",
                "target_object": {"class_name": "bed"},
                "actual_resolution": [1920, 1080],
                "ground_truth_used": False,
            }
            candidate = {
                "candidate_id": "pan_tilt_01",
                "burst_index": 1,
                **sources,
                "projected_surface_coverage": 0.95,
                "projected_area_ratio": 0.2,
                "depth_consistent_surface_ratio": 0.8,
                "support_view_contract": {"passed": True},
            }

            variant, variant_root = WRAPPER.materialize_camera_sweep_capture(
                capture,
                candidate,
                root / "online",
            )

            variant_dir = Path(variant["capture_dir"])
            self.assertTrue((variant_dir / "capture_info.json").is_file())
            self.assertEqual(
                variant_dir.parent,
                variant_root,
            )
            self.assertEqual(
                "pan_tilt_01",
                variant["camera_sweep_candidate_id"],
            )
            self.assertEqual(b"base", (original / "base_pose.npy").read_bytes())

    def test_online_summary_completed_parent_wins_over_failed_attempt(self) -> None:
        summary = WRAPPER.online_summary(
            {
                "records": {
                    "capture_1": {
                        "capture_id": "capture_1",
                        "source_frame": 20,
                        "target_id": "bed_1",
                        "status": "failed",
                    },
                    "capture_2": {
                        "capture_id": "capture_2",
                        "source_frame": 40,
                        "target_id": "bed_1",
                        "status": "completed",
                        "vlm_execution_evidence": {"passed": True},
                    },
                }
            }
        )
        self.assertEqual("completed", summary["status"])
        self.assertEqual(1, summary["targets_requested"])
        self.assertEqual(1, summary["targets_completed"])
        self.assertEqual(0, summary["targets_failed"])
        self.assertEqual(2, summary["capture_attempt_count"])
        self.assertEqual(1, summary["capture_attempts_failed_or_interrupted"])

    def test_failed_online_capture_preserves_only_trusted_parent_vlm_report(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            capture_dir = Path(temporary)
            relation_dir = capture_dir / "local_relation_mllm"
            relation_dir.mkdir()
            report_path = relation_dir / "target_support_mllm_verification.json"
            report_path.write_text(
                json.dumps(
                    {
                        "schema_version": "dream/target_support_mllm_verification/v1",
                        "requested_label": "shelf",
                        "status": "corrected_different_fixture",
                        "passed": False,
                        "answer": False,
                        "confidence": 0.95,
                        "identified_label": "cabinet",
                        "alternate_fixture_evidence_eligible": True,
                        "evidence_source": "independent_target_support_crop_and_full_image_mllm",
                        "independent_of_small_object_inventory": True,
                        "detector_confidence_withheld_from_vlm": True,
                        "api_usage": {"total_tokens": 321},
                    }
                ),
                encoding="utf-8",
            )
            evidence = WRAPPER.load_failed_parent_vlm_verification(
                capture_dir, {"ground_truth_used": False}
            )
            self.assertEqual("cabinet", evidence["identified_label"])
            self.assertIs(
                evidence["alternate_fixture_evidence_eligible"], True
            )
            self.assertIs(evidence["ground_truth_used"], False)

            report_path.write_text("{not-json", encoding="utf-8")
            self.assertIsNone(
                WRAPPER.load_failed_parent_vlm_verification(
                    capture_dir, {"ground_truth_used": False}
                )
            )

    def test_bed_highres_focus_uses_support_surface_not_headboard_geometry(self) -> None:
        focus = inspection_support_focus(
            {
                "class_name": "bed",
                # The point-weighted center is biased toward the headboard and
                # must not determine the high-resolution camera target.
                "center": [-2.116477, -0.276014, 0.693648],
                "bbox_min": [-2.302640, -1.215749, 0.439059],
                "bbox_max": [-1.183203, 0.705715, 1.389633],
                "support_surface_z": 0.638482,
            },
            camera_position=[0.2558, -1.238983, 1.55],
        )

        self.assertTrue(focus["applied"])
        self.assertEqual(
            "bbox_xy_center_plus_observed_support_surface", focus["reason"]
        )
        np.testing.assert_allclose(
            focus["focus_point"],
            [-1.7429215, -0.255017, 0.638482],
            atol=1.0e-6,
        )
        self.assertNotEqual(1.389633, focus["focus_point"][2])
        self.assertNotEqual(0.693648, focus["focus_point"][2])
        self.assertEqual("inspection_support_look_at", focus["orientation_source"])
        self.assertAlmostEqual(-22.2523, focus["focus_pitch_deg"], places=3)

    def test_bed_focus_falls_back_for_nearly_vertical_target(self) -> None:
        focus = inspection_support_focus(
            {
                "class_name": "bed",
                "bbox_min": [0.0, 0.0, 0.0],
                "bbox_max": [1.0, 1.0, 1.0],
                "support_surface_z": 0.5,
            },
            camera_position=[0.5, 0.5, 1.5],
        )

        self.assertFalse(focus["applied"])
        self.assertEqual("focus_target_nearly_vertical", focus["reason"])
        self.assertEqual("mapping_viewpoint", focus["orientation_source"])

    def test_bed_focus_falls_back_for_too_close_target(self) -> None:
        focus = inspection_support_focus(
            {
                "class_name": "bed",
                "bbox_min": [0.0, 0.0, 0.0],
                "bbox_max": [1.0, 1.0, 1.0],
                "support_surface_z": 0.5,
            },
            camera_position=[0.6, 0.5, 0.5],
        )

        self.assertFalse(focus["applied"])
        self.assertEqual("focus_target_too_close", focus["reason"])

    def test_nightstand_focus_uses_audited_eight_centimetre_upward_offset(self) -> None:
        focus = inspection_support_focus(
            {
                "class_name": "nightstand",
                "bbox_min": [0.0, 0.0, 0.0],
                "bbox_max": [1.0, 1.0, 1.0],
                "support_surface_z": 0.5,
            }
        )

        self.assertTrue(focus["applied"])
        self.assertEqual([0.5, 0.5, 0.58], focus["focus_point"])
        self.assertEqual(0.08, focus["support_focus_height_offset_m"])
        self.assertIn("class_height_offset", focus["reason"])

    def test_support_focus_does_not_change_non_enabled_capture(self) -> None:
        focus = inspection_support_focus(
            {
                "class_name": "chair",
                "bbox_min": [0.0, 0.0, 0.0],
                "bbox_max": [1.0, 1.0, 1.0],
                "support_surface_z": 0.5,
            }
        )

        self.assertFalse(focus["applied"])
        self.assertEqual("target_class_not_enabled", focus["reason"])

    def test_bed_focus_fails_closed_without_observed_support_surface(self) -> None:
        focus = inspection_support_focus(
            {
                "class_name": "bed",
                "bbox_min": [0.0, 0.0, 0.0],
                "bbox_max": [1.0, 1.0, 1.0],
            }
        )

        self.assertFalse(focus["applied"])
        self.assertEqual("support_surface_unavailable", focus["reason"])

    def test_open_shelf_uses_class_aware_depth_consistency_contract(self) -> None:
        quality = {
            "projected_surface_coverage": 0.91,
            "projected_area_ratio": 0.12,
            "depth_consistent_surface_ratio": 0.227,
        }
        overrides = parse_class_depth_consistency_ratios("shelf=0.20")

        shelf_contract = build_support_view_contract(
            selected_quality=quality,
            target_class="shelf",
            min_projected_surface_coverage=0.85,
            min_projected_support_area_ratio=0.08,
            min_depth_consistent_surface_ratio=0.35,
            class_min_depth_consistent_surface_ratio=overrides,
        )
        bed_contract = build_support_view_contract(
            selected_quality=quality,
            target_class="bed",
            min_projected_surface_coverage=0.85,
            min_projected_support_area_ratio=0.08,
            min_depth_consistent_surface_ratio=0.35,
            class_min_depth_consistent_surface_ratio=overrides,
        )

        self.assertTrue(shelf_contract["passed"])
        self.assertEqual(0.20, shelf_contract["min_depth_consistent_surface_ratio"])
        self.assertEqual(
            "class_override",
            shelf_contract["min_depth_consistent_surface_ratio_source"],
        )
        self.assertEqual(
            "class_min_depth_consistent_surface_ratio[shelf]",
            shelf_contract["depth_consistency_threshold_resolution"]["source_key"],
        )
        self.assertFalse(bed_contract["passed"])
        self.assertEqual(0.35, bed_contract["min_depth_consistent_surface_ratio"])
        self.assertEqual(
            "global_default",
            bed_contract["min_depth_consistent_surface_ratio_source"],
        )
        self.assertEqual("shelf=0.2", serialize_class_depth_consistency_ratios(overrides))

    def test_nightstand_uses_audited_projected_area_override_only(self) -> None:
        quality = {
            "projected_surface_coverage": 1.0,
            "projected_area_ratio": 0.06646744873061039,
            "depth_consistent_surface_ratio": 0.95,
        }
        overrides = parse_class_projected_area_ratios(
            "nightstand=0.06"
        )
        nightstand_contract = build_support_view_contract(
            selected_quality=quality,
            target_class="nightstand",
            min_projected_surface_coverage=0.85,
            min_projected_support_area_ratio=0.08,
            min_depth_consistent_surface_ratio=0.35,
            class_min_projected_support_area_ratio=overrides,
        )
        bed_contract = build_support_view_contract(
            selected_quality=quality,
            target_class="bed",
            min_projected_surface_coverage=0.85,
            min_projected_support_area_ratio=0.08,
            min_depth_consistent_surface_ratio=0.35,
            class_min_projected_support_area_ratio=overrides,
        )

        self.assertTrue(nightstand_contract["passed"])
        self.assertEqual(
            0.06,
            nightstand_contract["min_projected_support_area_ratio"],
        )
        self.assertEqual(
            "class_override",
            nightstand_contract[
                "min_projected_support_area_ratio_source"
            ],
        )
        self.assertEqual(
            "class_min_projected_support_area_ratio[nightstand]",
            nightstand_contract[
                "projected_area_threshold_resolution"
            ]["source_key"],
        )
        self.assertFalse(bed_contract["passed"])
        self.assertEqual(
            0.08,
            bed_contract["min_projected_support_area_ratio"],
        )
        self.assertEqual(
            "nightstand=0.06",
            serialize_class_projected_area_ratios(overrides),
        )

    def test_nightstand_depth_override_separates_clear_and_occluded_views(self) -> None:
        """Keep the hotel gate below clear views but above the saved bed occlusion."""

        depth_overrides = parse_class_depth_consistency_ratios(
            "nightstand=0.68"
        )

        def contract(depth_ratio: float) -> dict[str, object]:
            return build_support_view_contract(
                selected_quality={
                    "projected_surface_coverage": 1.0,
                    "projected_area_ratio": 0.16,
                    "depth_consistent_surface_ratio": depth_ratio,
                },
                target_class="nightstand",
                min_projected_surface_coverage=0.85,
                min_projected_support_area_ratio=0.08,
                min_depth_consistent_surface_ratio=0.35,
                class_min_projected_support_area_ratio={"nightstand": 0.06},
                class_min_depth_consistent_surface_ratio=depth_overrides,
            )

        # Clear hotel nightstand captures measured 0.716--0.773.  A saved
        # target projection landing on the neighboring bed measured 0.625.
        self.assertTrue(contract(0.716)["passed"])
        self.assertFalse(contract(0.625)["passed"])
        self.assertEqual(
            0.68,
            contract(0.716)["min_depth_consistent_surface_ratio"],
        )

    def test_arrival_contract_audits_margin_without_over_rejecting_usable_bed(self) -> None:
        # Reproduces the useful hotel bed framing: the large support bbox
        # touches the safety margin, but 86.7% of its sampled surface remains
        # margin-safe and exceeds the 85% arrival floor.
        contract = build_support_view_contract(
            selected_quality={
                "projected_surface_coverage": 0.8666667,
                "projected_area_ratio": 0.66,
                "depth_consistent_surface_ratio": 0.95,
                "projected_bbox_border_clearance_px": [
                    327.7,
                    211.7,
                    -104.0,
                    -364.1,
                ],
                "projected_bbox_margin_clearance_px": [
                    174.1,
                    125.3,
                    -257.6,
                    -450.5,
                ],
            },
            target_class="bed",
            min_projected_surface_coverage=0.85,
            min_projected_support_area_ratio=0.08,
            min_depth_consistent_surface_ratio=0.35,
            image_margin_ratio=0.08,
        )

        self.assertTrue(contract["passed"])
        self.assertTrue(contract["image_margin_audited"])
        self.assertFalse(contract["image_margin_satisfied"])
        self.assertFalse(contract["severe_crop_rejected"])
        self.assertEqual(0.08, contract["required_image_margin_ratio"])

    def test_arrival_contract_rejects_severe_margin_aware_crop(self) -> None:
        contract = build_support_view_contract(
            selected_quality={
                "projected_surface_coverage": 0.80,
                "projected_area_ratio": 0.30,
                "depth_consistent_surface_ratio": 0.90,
                "projected_bbox_border_clearance_px": [20.0, 40.0, 20.0, -8.0],
                "projected_bbox_margin_clearance_px": [
                    -76.0,
                    -46.4,
                    -76.0,
                    -94.4,
                ],
            },
            target_class="nightstand",
            min_projected_surface_coverage=0.85,
            min_projected_support_area_ratio=0.08,
            min_depth_consistent_surface_ratio=0.35,
            image_margin_ratio=0.08,
        )

        self.assertFalse(contract["passed"])
        self.assertTrue(contract["severe_crop_rejected"])
        self.assertFalse(contract["image_margin_satisfied"])

    def test_class_depth_consistency_ratios_reject_invalid_config(self) -> None:
        for value in ("shelf", "shelf=1.1", "shelf=nan", {"shelf": -0.1}):
            with self.subTest(value=value), self.assertRaises(ValueError):
                parse_class_depth_consistency_ratios(value)

    def test_class_projected_area_ratios_reject_invalid_config(self) -> None:
        for value in (
            "nightstand",
            "nightstand=1.1",
            "nightstand=nan",
            {"nightstand": -0.1},
        ):
            with self.subTest(value=value), self.assertRaises(ValueError):
                parse_class_projected_area_ratios(value)

    def test_inspection_attempt_identity_deduplicates_polling_but_allows_retry(self) -> None:
        execution = {"target_object_id": "shelf_1"}
        first = {
            "goal_id": "shelf_1:viewpoint:1",
            "issued_obs_id": 133,
            "obs_id": 133,
        }
        republished = {**first, "obs_id": 144}
        retry = {
            "goal_id": "shelf_1:viewpoint:1",
            "issued_obs_id": 205,
            "obs_id": 211,
        }

        self.assertEqual(
            active_inspection_attempt_identity(first, execution),
            active_inspection_attempt_identity(republished, dict(execution)),
        )
        self.assertNotEqual(
            active_inspection_attempt_identity(first, execution),
            active_inspection_attempt_identity(retry, execution),
        )

    def test_inspection_attempt_identity_accepts_legacy_obs_id(self) -> None:
        execution = {"target_object_id": "shelf_1"}
        first = {"goal_id": "shelf_1:viewpoint:1", "obs_id": 133}
        retry = {"goal_id": "shelf_1:viewpoint:1", "obs_id": 205}

        self.assertNotEqual(
            active_inspection_attempt_identity(first, execution),
            active_inspection_attempt_identity(retry, execution),
        )

    def test_stale_frontier_execution_cannot_affect_new_inspection_attempt(self) -> None:
        active = {
            "goal_id": "shelf_1:viewpoint:1",
            "issued_obs_id": 200,
            "target_object": {"object_id": "shelf_1"},
        }
        state = active_inspection_execution_state(
            active,
            {
                "goal_id": "frontier:199:1.0:2.0",
                "issued_obs_id": 199,
            },
            {
                "command_mode": "frontier_exploration",
                "target_object_id": None,
                "goal_id": "frontier:199:1.0:2.0",
                "issued_obs_id": 199,
                "goal_snap_distance_m": 0.45,
                "status": "failed",
                "failure_reason": "executor_projection_exceeds_limit",
                "active_goal_reached_after_step": True,
            },
            max_executor_snap_m=0.30,
        )

        self.assertFalse(state["matches_active_attempt"])
        self.assertFalse(state["may_accumulate_stall"])
        self.assertIsNone(state["snap_distance_m"])
        self.assertFalse(state["projection_exceeds_limit"])
        self.assertFalse(state["executor_failed"])
        self.assertFalse(state["reached"])

    def test_old_same_target_viewpoint_cannot_affect_retry(self) -> None:
        active = {
            "goal_id": "shelf_1:viewpoint:2",
            "issued_obs_id": 202,
            "target_object": {"object_id": "shelf_1"},
        }
        old_command = {
            "goal_id": "shelf_1:viewpoint:1",
            "issued_obs_id": 200,
            "target_object": {"object_id": "shelf_1"},
        }
        state = active_inspection_execution_state(
            active,
            old_command,
            {
                "command_mode": "inspect_support_object",
                "target_object_id": "shelf_1",
                "goal_id": "shelf_1:viewpoint:1",
                "issued_obs_id": 200,
                "goal_snap_distance_m": 0.90,
                "status": "failed",
                "failure_reason": "executor_projection_exceeds_limit",
                "active_goal_reached_after_step": True,
            },
            max_executor_snap_m=0.30,
        )

        self.assertFalse(state["matches_active_attempt"])
        self.assertFalse(state["may_accumulate_stall"])
        self.assertFalse(state["projection_exceeds_limit"])
        self.assertFalse(state["executor_failed"])
        self.assertFalse(state["reached"])

    def test_reissued_same_goal_id_requires_issued_obs_id_match(self) -> None:
        active = {
            "goal_id": "shelf_1:viewpoint:1",
            "issued_obs_id": 260,
            "target_object": {"object_id": "shelf_1"},
        }
        state = active_inspection_execution_state(
            active,
            {
                "goal_id": "shelf_1:viewpoint:1",
                "issued_obs_id": 200,
                "target_object": {"object_id": "shelf_1"},
            },
            {
                "command_mode": "inspect_support_object",
                "target_object_id": "shelf_1",
                "goal_id": "shelf_1:viewpoint:1",
                "issued_obs_id": 200,
                "goal_snap_distance_m": 0.90,
                "status": "failed",
                "active_goal_reached_after_step": True,
            },
            max_executor_snap_m=0.30,
        )

        self.assertFalse(state["matches_active_attempt"])
        self.assertFalse(state["may_accumulate_stall"])
        self.assertFalse(state["executor_failed"])
        self.assertFalse(state["reached"])

    def test_exact_attempt_above_executor_snap_limit_is_rejected(self) -> None:
        active = {
            "goal_id": "bed_2:viewpoint:1",
            "issued_obs_id": 72,
            "target_object": {"object_id": "bed_2"},
        }
        execution = {
            "command_mode": "inspect_support_object",
            "target_object_id": "bed_2",
            "goal_id": "bed_2:viewpoint:1",
            "issued_obs_id": 72,
            "goal_snap_distance_m": 0.300002,
            "status": "active",
            "active_goal_reached_after_step": False,
        }
        state = active_inspection_execution_state(
            active,
            dict(active),
            execution,
            max_executor_snap_m=0.30,
        )

        self.assertTrue(state["matches_active_attempt"])
        self.assertTrue(state["may_accumulate_stall"])
        self.assertTrue(state["projection_exceeds_limit"])

    def test_exact_attempt_snap_within_epsilon_and_reached_is_accepted(self) -> None:
        active = {
            "goal_id": "bed_2:viewpoint:1",
            "issued_obs_id": 72,
            "target_object": {"object_id": "bed_2"},
        }
        execution = {
            "command_mode": "inspect_support_object",
            "target_object_id": "bed_2",
            "goal_id": "bed_2:viewpoint:1",
            "issued_obs_id": 72,
            "goal_snap_distance_m": 0.3000005,
            "status": "active",
            "active_goal_reached_after_step": True,
        }
        state = active_inspection_execution_state(
            active,
            dict(active),
            execution,
            max_executor_snap_m=0.30,
        )

        self.assertTrue(state["matches_active_attempt"])
        self.assertFalse(state["projection_exceeds_limit"])
        self.assertTrue(state["reached"])

    def test_exact_attempt_valid_projected_view_overrides_snap_limit(self) -> None:
        active = {
            "goal_id": "nightstand_3:viewpoint:1",
            "issued_obs_id": 139,
            "target_object": {"object_id": "nightstand_3"},
        }
        execution = {
            "command_mode": "inspect_support_object",
            "target_object_id": "nightstand_3",
            "goal_id": "nightstand_3:viewpoint:1",
            "issued_obs_id": 139,
            "goal_snap_distance_m": 1.11,
            "status": "active",
            "active_goal_reached_after_step": True,
            "projected_fixture_view_contract": {
                "schema_version": "dream/executed_fixture_view_contract/v1",
                "passed": True,
                "reason": "projected_fixture_view_valid",
                "target_object_id": "nightstand_3",
                "goal_id": "nightstand_3:viewpoint:1",
                "issued_obs_id": 139,
                "observed_free": True,
                "standoff_valid": True,
                "line_of_sight_valid": True,
                "camera_contract_valid": True,
                "ground_truth_used": False,
            },
        }
        state = active_inspection_execution_state(
            active,
            dict(active),
            execution,
            max_executor_snap_m=0.30,
        )

        self.assertTrue(state["matches_active_attempt"])
        self.assertTrue(
            state["projected_fixture_view_contract_accepted"]
        )
        self.assertFalse(state["projection_exceeds_limit"])
        self.assertTrue(state["reached"])

    def test_exact_executor_contract_failure_precedes_generic_snap_failure(
        self,
    ) -> None:
        active = {
            "goal_id": "nightstand_3:viewpoint:1",
            "issued_obs_id": 182,
            "target_object": {"object_id": "nightstand_3"},
        }
        execution = {
            "command_mode": "inspect_support_object",
            "target_object_id": "nightstand_3",
            "goal_id": "nightstand_3:viewpoint:1",
            "issued_obs_id": 182,
            "goal_snap_distance_m": 1.151,
            "status": "failed",
            "failure_reason": "projected_goal_fixture_area_insufficient",
            "executor_projection_accepted": False,
            "executor_projection_decision_reason": (
                "projected_goal_fixture_area_insufficient"
            ),
            "projected_fixture_view_contract": {
                "schema_version": "dream/executed_fixture_view_contract/v1",
                "passed": False,
                "reason": "projected_goal_fixture_area_insufficient",
                "target_object_id": "nightstand_3",
                "goal_id": "nightstand_3:viewpoint:1",
                "issued_obs_id": 182,
                "predicted_projected_support_area_ratio": 0.066467,
                "min_projected_support_area_ratio": 0.08,
                "ground_truth_used": False,
            },
        }
        state = active_inspection_execution_state(
            active,
            dict(active),
            execution,
            max_executor_snap_m=0.45,
        )

        self.assertTrue(state["executor_failed"])
        self.assertTrue(state["projection_exceeds_limit"])
        self.assertEqual(
            "projected_goal_fixture_area_insufficient",
            resolve_active_inspection_failure_reason(state),
        )
        evidence = active_inspection_execution_evidence(
            state,
            execution,
        )
        assert evidence is not None
        self.assertEqual(
            {
                "target_object_id": "nightstand_3",
                "goal_id": "nightstand_3:viewpoint:1",
                "issued_obs_id": 182,
            },
            evidence["execution_attempt_identity"],
        )
        self.assertEqual(
            "projected_goal_fixture_area_insufficient",
            evidence["projected_fixture_view_contract"]["reason"],
        )

    def test_stale_projected_view_contract_cannot_override_snap_limit(self) -> None:
        active = {
            "goal_id": "nightstand_3:viewpoint:2",
            "issued_obs_id": 140,
            "target_object": {"object_id": "nightstand_3"},
        }
        execution = {
            "command_mode": "inspect_support_object",
            "target_object_id": "nightstand_3",
            "goal_id": "nightstand_3:viewpoint:2",
            "issued_obs_id": 140,
            "goal_snap_distance_m": 1.32,
            "status": "active",
            "active_goal_reached_after_step": True,
            "projected_fixture_view_contract": {
                "schema_version": "dream/executed_fixture_view_contract/v1",
                "passed": True,
                "reason": "projected_fixture_view_valid",
                "target_object_id": "nightstand_3",
                "goal_id": "nightstand_3:viewpoint:1",
                "issued_obs_id": 139,
                "observed_free": True,
                "standoff_valid": True,
                "line_of_sight_valid": True,
                "camera_contract_valid": True,
                "ground_truth_used": False,
            },
        }
        state = active_inspection_execution_state(
            active,
            dict(active),
            execution,
            max_executor_snap_m=0.30,
        )

        self.assertTrue(state["matches_active_attempt"])
        self.assertFalse(
            state["projected_fixture_view_contract_accepted"]
        )
        self.assertTrue(state["projection_exceeds_limit"])

    def test_capture_gate_deduplicates_issued_viewpoint_not_fixture(self) -> None:
        execution = {
            "target_object_id": "shelf_1",
            "command_mode": "inspect_support_object",
            "active_goal_reached_after_step": True,
        }
        first = {
            "goal_id": "shelf_1:viewpoint:1",
            "issued_obs_id": 133,
            "obs_id": 133,
        }
        attempted: set[tuple[str, str, int]] = set()

        first_identity = active_inspection_attempt_to_capture(
            first,
            execution,
            attempted,
        )
        self.assertEqual(("shelf_1", "shelf_1:viewpoint:1", 133), first_identity)
        attempted.add(first_identity)

        # Polling can republish the reached command while the mapper consumes
        # completion/failure feedback; it must not create a second burst.
        self.assertIsNone(
            active_inspection_attempt_to_capture(
                {**first, "obs_id": 144},
                dict(execution),
                attempted,
            )
        )

        # If independent verification rejects the first image, the mapper may
        # issue a retry. The same fixture and goal number are still capturable
        # because issued_obs_id identifies a new commanded viewpoint attempt.
        retry = {
            "goal_id": "shelf_1:viewpoint:1",
            "issued_obs_id": 205,
            "obs_id": 211,
        }
        self.assertEqual(
            ("shelf_1", "shelf_1:viewpoint:1", 205),
            active_inspection_attempt_to_capture(
                retry,
                execution,
                attempted,
            ),
        )

    def test_online_watcher_ledger_prevents_duplicate_execution_after_restart(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            capture_root = root / "captures"
            capture = capture_root / "capture_000012_bed_1"
            capture.mkdir(parents=True)
            for name in ("camera_pose.npy", "base_pose.npy"):
                np.save(capture / name, np.eye(4, dtype=np.float32))
            np.save(capture / "intrinsics.npy", np.eye(3, dtype=np.float32))
            Image.fromarray(np.zeros((1080, 1920, 3), dtype=np.uint8)).save(capture / "rgb.png")
            Image.fromarray(np.ones((1080, 1920), dtype=np.uint16)).save(capture / "depth.png")
            info = {
                "capture_id": capture.name,
                "source_frame": 12,
                "target_object_id": "bed_1",
                "target_object": {"object_id": "bed_1", "class_name": "bed", "center": [0, 0, 0.5]},
                "actual_resolution": [1920, 1080],
                "support_view_contract": {"passed": True},
                "navigation_command": {"goal_id": "bed_1:viewpoint:1"},
                "ground_truth_used": False,
            }
            (capture / "capture_info.json").write_text(json.dumps(info), encoding="utf-8")
            (capture_root / "index.json").write_text(
                json.dumps({"captures": [info], "ground_truth_used": False}), encoding="utf-8"
            )
            stop = root / "stop.signal"
            stop.touch()
            output = root / "output"
            done = root / "done.json"
            args = argparse.Namespace(
                execute=True,
                output_dir=str(output),
                inspection_capture_root=str(capture_root),
                watch_stop_path=str(stop),
                watch_done_file=str(done),
                fixture_classes="bed",
                min_capture_width=1920,
                min_capture_height=1080,
                require_support_view_contract=True,
                max_targets=0,
                continue_on_error=False,
                watch_poll_sec=0.01,
            )
            completed = {
                "capture_id": capture.name,
                "source_frame": 12,
                "target_id": "bed_1",
                "class_name": "bed",
                "status": "completed",
                "ground_truth_used": False,
            }
            with mock.patch.dict(os.environ, {"DASHSCOPE_API_KEY": "test-only"}), mock.patch.object(
                WRAPPER, "execute_online_capture", return_value=completed
            ) as execute:
                WRAPPER.watch_active_captures(args)
                WRAPPER.watch_active_captures(args)
            self.assertEqual(1, execute.call_count)
            ledger = json.loads(
                (output / "online_fine_inspection_state.json").read_text()
            )
            self.assertEqual("completed", ledger["records"][capture.name]["status"])

    def test_online_watcher_consumes_only_atomically_indexed_complete_captures(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            committed = root / "capture_000012_bed_1"
            committed.mkdir()
            for name in ("camera_pose.npy", "base_pose.npy"):
                np.save(committed / name, np.eye(4, dtype=np.float32))
            np.save(committed / "intrinsics.npy", np.eye(3, dtype=np.float32))
            Image.fromarray(np.zeros((1080, 1920, 3), dtype=np.uint8)).save(committed / "rgb.png")
            Image.fromarray(np.ones((1080, 1920), dtype=np.uint16)).save(committed / "depth.png")
            info = {
                "capture_id": committed.name,
                "source_frame": 12,
                "target_object_id": "bed_1",
                "target_object": {
                    "object_id": "bed_1",
                    "class_name": "bed",
                    "center": [1.0, 2.0, 0.5],
                    "bbox_min": [0.0, 1.0, 0.0],
                    "bbox_max": [2.0, 3.0, 1.0],
                },
                "actual_resolution": [1920, 1080],
                "support_view_contract": {"passed": True},
                "navigation_command": {"goal_id": "bed_1:viewpoint:1"},
                "ground_truth_used": False,
            }
            (committed / "capture_info.json").write_text(json.dumps(info), encoding="utf-8")
            uncommitted = root / "capture_000013_bed_2"
            uncommitted.mkdir()
            (uncommitted / "capture_info.json").write_text(
                json.dumps({**info, "capture_id": uncommitted.name}), encoding="utf-8"
            )
            (root / "index.json").write_text(
                json.dumps({"captures": [info], "ground_truth_used": False}),
                encoding="utf-8",
            )

            records = WRAPPER.committed_active_capture_infos(
                root,
                ["bed"],
                min_width=1920,
                min_height=1080,
                require_support_view_contract=True,
            )
            self.assertEqual([committed.name], [item["capture_id"] for item in records])

    def test_online_watcher_rescans_final_index_before_draining(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            capture_root = root / "captures"
            capture_root.mkdir()

            def write_capture(capture_id: str, source_frame: int) -> dict:
                capture = capture_root / capture_id
                capture.mkdir()
                for name in ("camera_pose.npy", "base_pose.npy"):
                    np.save(capture / name, np.eye(4, dtype=np.float32))
                np.save(capture / "intrinsics.npy", np.eye(3, dtype=np.float32))
                Image.fromarray(np.zeros((1080, 1920, 3), dtype=np.uint8)).save(
                    capture / "rgb.png"
                )
                Image.fromarray(np.ones((1080, 1920), dtype=np.uint16)).save(
                    capture / "depth.png"
                )
                info = {
                    "capture_id": capture_id,
                    "source_frame": source_frame,
                    "target_object_id": f"bed_{source_frame}",
                    "target_object": {
                        "object_id": f"bed_{source_frame}",
                        "class_name": "bed",
                        "center": [float(source_frame), 0.0, 0.5],
                    },
                    "actual_resolution": [1920, 1080],
                    "support_view_contract": {"passed": True},
                    "navigation_command": {
                        "goal_id": f"bed_{source_frame}:viewpoint:1"
                    },
                    "ground_truth_used": False,
                }
                (capture / "capture_info.json").write_text(
                    json.dumps(info), encoding="utf-8"
                )
                return info

            first = write_capture("capture_000010_bed_10", 10)
            (capture_root / "index.json").write_text(
                json.dumps({"captures": [first], "ground_truth_used": False}),
                encoding="utf-8",
            )
            stop = root / "stop.signal"
            output = root / "output"
            done = root / "done.json"
            args = argparse.Namespace(
                execute=True,
                output_dir=str(output),
                inspection_capture_root=str(capture_root),
                watch_stop_path=str(stop),
                watch_done_file=str(done),
                fixture_classes="bed",
                min_capture_width=1920,
                min_capture_height=1080,
                require_support_view_contract=True,
                max_targets=0,
                continue_on_error=False,
                watch_poll_sec=0.01,
            )

            def execute_with_late_commit(
                _args: argparse.Namespace,
                _output_dir: Path,
                capture: dict,
            ) -> dict:
                if capture["capture_id"] == first["capture_id"]:
                    second = write_capture("capture_000020_bed_20", 20)
                    temporary_index = capture_root / ".index.json.tmp"
                    temporary_index.write_text(
                        json.dumps(
                            {
                                "captures": [first, second],
                                "ground_truth_used": False,
                            }
                        ),
                        encoding="utf-8",
                    )
                    os.replace(temporary_index, capture_root / "index.json")
                    stop.touch()
                return {
                    "capture_id": capture["capture_id"],
                    "source_frame": capture["source_frame"],
                    "target_id": capture["target_object_id"],
                    "class_name": "bed",
                    "status": "completed",
                    "ground_truth_used": False,
                }

            with mock.patch.dict(
                os.environ, {"DASHSCOPE_API_KEY": "test-only"}
            ), mock.patch.object(
                WRAPPER,
                "execute_online_capture",
                side_effect=execute_with_late_commit,
            ) as execute:
                WRAPPER.watch_active_captures(args)

            self.assertEqual(2, execute.call_count)
            ledger = json.loads(
                (output / "online_fine_inspection_state.json").read_text()
            )
            self.assertEqual(
                {"capture_000010_bed_10", "capture_000020_bed_20"},
                set(ledger["records"]),
            )
            self.assertEqual("drained", ledger["status"])

    def test_online_scene_snapshot_and_verified_track_handoff_use_no_gt(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            mapping = root / "mapping"
            mapping.mkdir()
            (mapping / "fixture_scene_graph_latest.json").write_text(
                json.dumps(
                    {
                        "nodes": {
                            "floor_0": {"object_id": "floor_0", "class_name": "floor"},
                            "bed_1": {
                                "object_id": "bed_1",
                                "class_name": "bed",
                                "center": [0.0, 0.0, 0.5],
                            },
                        },
                        "edges": [],
                        "ground_truth_used": False,
                    }
                ),
                encoding="utf-8",
            )
            snapshot = WRAPPER.materialize_online_scene_graph(
                mapping,
                {
                    "capture_id": "capture_000010_bed_1",
                    "source_frame": 10,
                    "target_object_id": "bed_1",
                    "target_object": {
                        "object_id": "bed_1",
                        "class_name": "bed",
                        "center": [0.0, 0.0, 0.5],
                        "bbox_min": [-1.0, -1.0, 0.0],
                        "bbox_max": [1.0, 1.0, 1.0],
                    },
                },
                root / "snapshot",
            )
            objects = json.loads((snapshot / "scene_objects.json").read_text())
            bed = next(item for item in objects["objects"] if item["object_id"] == "bed_1")
            self.assertEqual([10], bed["source_obs_ids"])
            self.assertFalse(objects["ground_truth_used"])

            first_capture = root / "capture_1"
            first_total = first_capture / "total_scene_graph/total_scene_graph.json"
            first_total.parent.mkdir(parents=True)
            first_total.write_text(
                json.dumps(
                    {
                        "nodes": {
                            "bed_1::local::capture::notebook_1": {
                                "object_id": "notebook_1",
                                "class_name": "notebook",
                                "parent_id": "bed_1",
                                "parent_relation": "on",
                                "center": [0.1, 0.2, 0.8],
                                "confidence": 0.9,
                                "source": "local_fine_grained_image",
                                "evidence": {"capture_dir": str(first_capture)},
                            }
                        }
                    }
                ),
                encoding="utf-8",
            )
            completed_records = {
                "capture_000010_bed_1": {
                    "capture_id": "capture_000010_bed_1",
                    "source_frame": 10,
                    "goal_id": "bed_1:viewpoint:1",
                    "target_id": "bed_1",
                    "status": "completed",
                    "capture_dir": str(first_capture),
                    "active_capture_match": {"online_target_object_id": "bed_1"},
                    "vlm_execution_evidence": {
                        "total_scene_graph_path": str(first_total)
                    },
                }
            }
            tracks = WRAPPER.publish_online_fine_tracks(
                root / "output",
                completed_records,
            )
            handoff = json.loads(
                (root / "output/online_fine_tracks_latest.json").read_text()
            )
            self.assertEqual(1, len(tracks))
            self.assertEqual("bed_1", tracks[0]["parent_id"])
            self.assertTrue(tracks[0]["vlm_verified"])
            self.assertEqual("capture_000010_bed_1", tracks[0]["capture_id"])
            self.assertEqual(10, tracks[0]["source_frame"])
            self.assertEqual("bed_1:viewpoint:1", tracks[0]["goal_id"])
            self.assertFalse(handoff["ground_truth_used"])

            second_capture = root / "capture_2"
            second_total = second_capture / "total_scene_graph/total_scene_graph.json"
            second_total.parent.mkdir(parents=True)
            # This later immutable snapshot intentionally contains only its own
            # bottle, reproducing a mutable runtime latest graph that no longer
            # contains the first capture's notebook.
            second_total.write_text(
                json.dumps(
                    {
                        "nodes": {
                            "bed_2::local::capture2::bottle_1": {
                                "object_id": "bottle_1",
                                "class_name": "drink bottle",
                                "parent_id": "bed_2",
                                "parent_relation": "on",
                                "center": [2.1, 0.2, 0.8],
                                "confidence": 0.8,
                                "source": "local_fine_grained_image",
                                "evidence": {"capture_dir": str(second_capture)},
                            }
                        }
                    }
                ),
                encoding="utf-8",
            )
            completed_records["capture_000020_bed_2"] = {
                "capture_id": "capture_000020_bed_2",
                "source_frame": 20,
                "goal_id": "bed_2:viewpoint:1",
                "target_id": "bed_2",
                "status": "completed",
                "capture_dir": str(second_capture),
                "active_capture_match": {"online_target_object_id": "bed_2"},
                "vlm_execution_evidence": {
                    "total_scene_graph_path": str(second_total)
                },
            }
            carried = WRAPPER.publish_online_fine_tracks(
                root / "output",
                completed_records,
            )
            self.assertEqual(2, len(carried))
            by_id = {item["object_id"]: item for item in carried}
            self.assertEqual("capture_000010_bed_1", by_id["notebook_1"]["capture_id"])
            self.assertEqual("capture_000020_bed_2", by_id["bottle_1"]["capture_id"])
            handoff = json.loads(
                (root / "output/online_fine_tracks_latest.json").read_text()
            )
            self.assertEqual(["bed_1", "bed_2"], handoff["completed_parent_ids"])

    def test_vlm_completion_requires_successful_inventory_and_graph_artifacts(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            capture = Path(temporary)
            relation = capture / "local_relation_mllm"
            relation.mkdir(parents=True)
            failed = WRAPPER.validate_vlm_execution(
                capture, {"state": "inspection_completed"}
            )
            self.assertFalse(failed["passed"])
            self.assertIn("missing_mllm_full_image_inventory", failed["errors"])

            (relation / "mllm_full_image_inventory.json").write_text(
                json.dumps({"reports": [{"status": "ok", "objects": []}]}),
                encoding="utf-8",
            )
            (relation / "mllm_api_usage_summary.json").write_text(
                json.dumps({"calls_with_usage": 0}), encoding="utf-8"
            )
            (relation / "local_scene_graph.json").write_text("{}", encoding="utf-8")
            total = capture / "total_scene_graph"
            total.mkdir()
            (total / "total_scene_graph.json").write_text("{}", encoding="utf-8")
            missing_usage = WRAPPER.validate_vlm_execution(
                capture, {"state": "inspection_completed"}
            )
            self.assertFalse(missing_usage["passed"])
            self.assertIn("no_qwen_api_usage_evidence", missing_usage["errors"])

            (relation / "mllm_api_usage_summary.json").write_text(
                json.dumps({"calls_with_usage": 1}), encoding="utf-8"
            )
            passed = WRAPPER.validate_vlm_execution(
                capture, {"state": "inspection_completed"}
            )
            self.assertTrue(passed["passed"], passed)
            self.assertEqual(1, passed["calls_with_usage"])

    def test_completed_ledger_rebuild_keeps_track_after_runtime_latest_is_overwritten(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            bed_capture = root / "online_capture_bed_2"
            bed_graph = bed_capture / "total_scene_graph/total_scene_graph.json"
            bed_graph.parent.mkdir(parents=True)
            bed_graph.write_text(
                json.dumps(
                    {
                        "nodes": {
                            "bed_2::local::capture::pen_1": {
                                "object_id": "pen_1",
                                "class_name": "pen",
                                "parent_id": "bed_2",
                                "parent_relation": "on",
                                "center": [1.0, 2.0, 0.5],
                                "confidence": 0.8,
                                "source": "local_fine_grained_image",
                                "evidence": {"capture_dir": str(bed_capture)},
                            }
                        }
                    }
                ),
                encoding="utf-8",
            )
            later_capture = root / "online_capture_shelf_1"
            later_graph = later_capture / "total_scene_graph/total_scene_graph.json"
            later_graph.parent.mkdir(parents=True)
            later_graph.write_text(json.dumps({"nodes": {}}), encoding="utf-8")
            records = {
                "capture_bed": {
                    "capture_id": "capture_bed",
                    "source_frame": 61,
                    "goal_id": "bed_2:viewpoint:1",
                    "target_id": "bed_2",
                    "status": "completed",
                    "capture_dir": str(bed_capture),
                    "vlm_execution_evidence": {
                        "total_scene_graph_path": str(bed_graph)
                    },
                },
                "capture_shelf": {
                    "capture_id": "capture_shelf",
                    "source_frame": 170,
                    "goal_id": "shelf_1:viewpoint:1",
                    "target_id": "shelf_1",
                    "status": "completed",
                    "capture_dir": str(later_capture),
                    "vlm_execution_evidence": {
                        "total_scene_graph_path": str(later_graph)
                    },
                },
            }
            runtime_latest = root / "online_runtime/total_scene_graph_latest.json"
            runtime_latest.parent.mkdir()
            runtime_latest.write_text(json.dumps({"nodes": {}}), encoding="utf-8")

            tracks = WRAPPER.publish_online_fine_tracks(root / "output", records)

            self.assertEqual(["pen_1"], [track["object_id"] for track in tracks])
            handoff = json.loads(
                (root / "output/online_fine_tracks_latest.json").read_text()
            )
            self.assertEqual(["bed_2", "shelf_1"], handoff["completed_parent_ids"])
            self.assertEqual("capture_bed", handoff["tracks"][0]["capture_id"])

    def test_handoff_reports_only_latest_failure_for_parent_without_completion(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            records = {
                "capture_shelf_old": {
                    "capture_id": "capture_shelf_old",
                    "source_frame": 10,
                    "target_id": "shelf_5",
                    "class_name": "shelf",
                    "status": "failed",
                    "error": "old failure",
                },
                "capture_shelf_latest": {
                    "capture_id": "capture_shelf_latest",
                    "source_frame": 20,
                    "target_id": "shelf_5",
                    "goal_id": "shelf_5:viewpoint:2",
                    "goal_xyt": [-2.6, 4.55, -2.07],
                    "class_name": "shelf",
                    "status": "failed",
                    "error": "support-anchor contract failed",
                    "failed_at": "2026-07-22T20:00:00+08:00",
                },
                "capture_bed_completed": {
                    "capture_id": "capture_bed_completed",
                    "source_frame": 11,
                    "target_id": "bed_2",
                    "class_name": "bed",
                    "status": "completed",
                },
                # A later speculative retry failure cannot erase an already
                # verified completion for the same parent.
                "capture_bed_retry": {
                    "capture_id": "capture_bed_retry",
                    "source_frame": 30,
                    "target_id": "bed_2",
                    "class_name": "bed",
                    "status": "failed",
                    "error": "retry failure",
                },
                "capture_table_failed": {
                    "capture_id": "capture_table_failed",
                    "source_frame": 12,
                    "target_id": "table_1",
                    "class_name": "table",
                    "status": "failed",
                    "error": "first viewpoint failed",
                },
                # The latest state is in flight, so table_1 is not exposed as
                # terminally failed while the worker may be using API tokens.
                "capture_table_retry": {
                    "capture_id": "capture_table_retry",
                    "source_frame": 40,
                    "target_id": "table_1",
                    "class_name": "table",
                    "status": "claimed",
                    "claimed_at": "2026-07-22T20:01:00+08:00",
                },
            }

            WRAPPER.publish_online_fine_tracks(root / "output", records)

            handoff = json.loads(
                (root / "output/online_fine_tracks_latest.json").read_text()
            )
            self.assertEqual(["bed_2"], handoff["completed_parent_ids"])
            self.assertEqual(["shelf_5"], handoff["failed_parent_ids"])
            self.assertEqual(["table_1"], handoff["in_progress_parent_ids"])
            self.assertEqual(1, len(handoff["failed_parent_evidence"]))
            failure = handoff["failed_parent_evidence"][0]
            self.assertEqual("capture_shelf_latest", failure["capture_id"])
            self.assertEqual("support-anchor contract failed", failure["error"])
            self.assertEqual("shelf_5:viewpoint:2", failure["goal_id"])
            self.assertEqual([-2.6, 4.55, -2.07], failure["goal_xyt"])

    def test_handoff_preserves_multiple_parent_vlm_rejection_views(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            verification = {
                "status": "corrected_different_fixture",
                "passed": False,
                "confidence": 0.95,
                "requested_label": "shelf",
                "identified_label": "cabinet",
                "ground_truth_used": False,
            }
            records = {
                f"capture_{index}": {
                    "capture_id": f"capture_{index}",
                    "source_frame": index,
                    "target_id": "shelf_1",
                    "goal_id": f"shelf_1:viewpoint:{index}",
                    "class_name": "shelf",
                    "status": "failed",
                    "error": "parent rejected",
                    "support_view_contract": {"passed": True},
                    "parent_fixture_verification": verification,
                    "ground_truth_used": False,
                }
                for index in (1, 2)
            }
            WRAPPER.publish_online_fine_tracks(Path(temporary) / "output", records)
            handoff = json.loads(
                (
                    Path(temporary)
                    / "output/online_fine_tracks_latest.json"
                ).read_text()
            )
            self.assertEqual(2, len(handoff["failed_parent_evidence"]))
            self.assertTrue(
                all(
                    item["parent_fixture_verification"]["passed"] is False
                    for item in handoff["failed_parent_evidence"]
                )
            )

    def test_reconciliation_summary_preserves_online_failures(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            output = root / "output"
            output.mkdir()
            local_graph = root / "completed_local_scene_graph.json"
            local_graph.write_text("{}", encoding="utf-8")
            local_capture = root / "completed_capture"
            local_capture.mkdir()
            state = {
                "records": {
                    "capture_completed": {
                        "status": "completed",
                        "capture_dir": str(local_capture),
                        "local_scene_graph_path": str(local_graph),
                        "result": {"state": "inspection_completed"},
                    },
                    "capture_failed": {
                        "status": "failed",
                        "error": "network error",
                    },
                    "capture_interrupted": {
                        "status": "interrupted_after_claim",
                    },
                    "capture_claimed_at_crash": {
                        "status": "claimed",
                    },
                }
            }
            (output / "online_fine_inspection_state.json").write_text(
                json.dumps(state), encoding="utf-8"
            )
            replay = (
                output
                / "reconciled_replay_sources"
                / "001_bed_final"
            )
            replay.mkdir(parents=True)
            (replay / "simulation_inspection_replay.json").write_text(
                json.dumps({"selected_observation": {}}), encoding="utf-8"
            )
            (output / "fine_grained_inspection_status.json").write_text(
                json.dumps({"state": "inspection_completed"}), encoding="utf-8"
            )
            fixture = {
                "object_id": "bed_final",
                "class_name": "bed",
                "_active_capture_match": {"capture_id": "capture_completed"},
            }
            args = argparse.Namespace(
                mapping_dir=str(root / "mapping"),
                scene_graph_dir=str(root / "scene_graph"),
                output_dir=str(output),
                inspection_capture_root=str(root / "inspection_captures"),
                fixture_classes="bed",
                min_capture_width=1920,
                min_capture_height=1080,
                require_support_view_contract=True,
                capture_match_max_center_distance_m=1.0,
                capture_match_min_bbox_overlap_ratio=0.25,
                max_targets=0,
                continue_on_error=False,
                dovsg_root=str(root / "dovsg"),
                local_classes=str(root / "classes.txt"),
                local_taxonomy=str(root / "taxonomy.yaml"),
                box_threshold=0.18,
                text_threshold=0.18,
                local_min_confidence=0.12,
                inventory_model="unused-during-reconcile",
                inventory_review_passes=1,
                crop_model="unused-during-reconcile",
                base_url="https://invalid.example.test/v1",
                device="cpu",
            )
            verified = {"passed": True, "errors": [], "calls_with_usage": 1}
            merge_commands: list[list[str]] = []

            def record_merge_command(command: list[str], **_kwargs: object) -> object:
                merge_commands.append(command)
                return mock.Mock(returncode=0)

            with mock.patch.object(
                WRAPPER, "fixture_records", return_value=[fixture]
            ), mock.patch.object(
                WRAPPER, "active_capture_records", return_value=[{}]
            ), mock.patch.object(
                WRAPPER,
                "match_fixtures_to_active_captures",
                return_value=([fixture], []),
            ), mock.patch.object(
                WRAPPER, "stage_replay_state"
            ), mock.patch.object(
                WRAPPER, "run", side_effect=record_merge_command
            ), mock.patch.object(
                WRAPPER, "validate_vlm_execution", return_value=verified
            ), mock.patch.object(
                WRAPPER, "publish_inspection_audit", return_value=root / "audit"
            ):
                WRAPPER.reconcile_online_results(args)
                WRAPPER.reconcile_online_results(args)

            summary = json.loads(
                (output / "simulated_fine_inspection_summary.json").read_text()
            )
            self.assertEqual("partial_failure", summary["status"])
            self.assertEqual(4, summary["online_targets_attempted"])
            self.assertEqual(1, summary["online_targets_completed"])
            self.assertEqual(1, summary["online_targets_failed"])
            self.assertEqual(2, summary["online_targets_interrupted"])
            self.assertEqual(0, summary["online_targets_pending"])
            self.assertEqual(1, summary["targets_completed"])
            self.assertEqual(3, summary["targets_failed"])
            self.assertEqual("online_execute_reconciled", summary["mode"])
            self.assertEqual(0, summary["reconciliation_api_call_count"])
            self.assertEqual(2, len(merge_commands))
            for command in merge_commands:
                self.assertIn("--local-scene-graph-json", command)
                self.assertIn("--allow-processed-target", command)
                self.assertNotIn("--execute", command)

    def test_1080p_active_capture_matches_predicted_fixture_without_gt(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            capture = root / "capture_000020_table_track_1"
            capture.mkdir(parents=True)
            Image.fromarray(np.full((1080, 1920, 3), 127, dtype=np.uint8)).save(capture / "rgb.png")
            Image.fromarray(np.full((1080, 1920), 2500, dtype=np.uint16)).save(capture / "depth.png")
            np.save(capture / "intrinsics.npy", np.asarray([[900, 0, 960], [0, 900, 540], [0, 0, 1]], dtype=np.float32))
            np.save(capture / "camera_pose.npy", np.eye(4, dtype=np.float32))
            np.save(capture / "base_pose.npy", np.eye(4, dtype=np.float32))
            (capture / "capture_info.json").write_text(
                json.dumps(
                    {
                        "capture_id": capture.name,
                        "capture_mode": "active_arrival_highres_burst",
                        "source_frame": 20,
                        "target_object_id": "table_track_1",
                        "target_object": {"object_id": "table_track_1", "class_name": "table", "center": [0, 0, 2.5]},
                        "actual_resolution": [1920, 1080],
                        "selected_quality": {"score": 5.0},
                        "selected_burst_index": 2,
                        "candidates": [
                            {
                                "burst_index": 2,
                                "width": 1920,
                                "height": 1080,
                                "projected_bbox_xyxy": [100.0, 200.0, 500.0, 600.0],
                            }
                        ],
                        "ground_truth_used": False,
                    }
                ),
                encoding="utf-8",
            )
            target = {
                "object_id": "table_final_1",
                "class_name": "table",
                "center": [0.05, 0.0, 2.5],
                "bbox_min": [-0.5, -0.4, 2.0],
                "bbox_max": [0.5, 0.4, 3.0],
            }
            candidates = MODULE.active_capture_candidates(
                root,
                target,
                max_center_distance_m=1.0,
                min_width=1920,
                min_height=1080,
            )
            self.assertEqual(1, len(candidates))
            self.assertEqual("active_arrival_highres_capture", candidates[0]["selection_source"])
            self.assertEqual([1920, 1080], candidates[0]["actual_resolution"])
            self.assertAlmostEqual(0.05, candidates[0]["target_center_distance_m"], places=5)
            self.assertFalse(candidates[0]["target_id_match"])
            self.assertEqual(
                "producer_selected_burst_projection",
                candidates[0]["projection_source"],
            )
            self.assertEqual(
                [100.0, 200.0, 500.0, 600.0],
                candidates[0]["projected_bbox_xyxy"],
            )
            self.assertEqual([300.0, 400.0], candidates[0]["projected_center_uv"])
            self.assertTrue(
                candidates[0]["projection_audit"][
                    "producer_selected_burst_projection_available"
                ]
            )

    def test_replay_projection_cli_forwards_bbox_and_target_center(self) -> None:
        cli = WRAPPER.target_support_projection_cli(
            {
                "projected_bbox_xyxy": [10, 20, 110, 220],
                "projected_center_uv": [60, 120],
            }
        )

        self.assertEqual(
            [
                "--target-support-bbox-xyxy",
                "10.0,20.0,110.0,220.0",
                "--target-support-center-uv",
                "60.0,120.0",
            ],
            cli,
        )

    def test_selected_burst_projection_falls_back_cleanly_for_legacy_capture(self) -> None:
        self.assertIsNone(
            MODULE.selected_burst_projection(
                {
                    "actual_resolution": [1920, 1080],
                    "selected_quality": {"score": 5.0},
                }
            )
        )

    def test_equal_online_and_final_ids_do_not_override_geometry_gate(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            capture = root / "capture_far_table_1"
            capture.mkdir()
            Image.fromarray(np.full((1080, 1920, 3), 127, dtype=np.uint8)).save(capture / "rgb.png")
            Image.fromarray(np.full((1080, 1920), 2500, dtype=np.uint16)).save(capture / "depth.png")
            np.save(capture / "intrinsics.npy", np.asarray([[900, 0, 960], [0, 900, 540], [0, 0, 1]], dtype=np.float32))
            np.save(capture / "camera_pose.npy", np.eye(4, dtype=np.float32))
            np.save(capture / "base_pose.npy", np.eye(4, dtype=np.float32))
            (capture / "capture_info.json").write_text(
                json.dumps(
                    {
                        "target_object_id": "table_1",
                        "target_object": {"class_name": "table", "center": [5.0, 0.0, 2.5]},
                        "actual_resolution": [1920, 1080],
                    }
                ),
                encoding="utf-8",
            )
            candidates = MODULE.active_capture_candidates(
                root,
                {
                    "object_id": "table_1",
                    "class_name": "table",
                    "center": [0.0, 0.0, 2.5],
                    "bbox_min": [-0.5, -0.4, 2.0],
                    "bbox_max": [0.5, 0.4, 3.0],
                },
                max_center_distance_m=1.0,
                min_width=1920,
                min_height=1080,
            )
            self.assertEqual([], candidates)

    def test_online_id_collision_selects_nearest_final_fixture_before_limit(self) -> None:
        capture = {
            "capture_id": "capture_000082_table_1",
            "target_object_id": "table_1",
            "class_name": "table",
            "center_xy": np.asarray([2.845, -2.936]),
            "source_frame": 82,
        }
        fixtures = [
            {
                "object_id": "table_1",
                "class_name": "table",
                "center": [2.847, 0.411, 0.16],
                "confidence": 0.14,
            },
            {
                "object_id": "table_2",
                "class_name": "table",
                "center": [3.033, -3.270, 0.27],
                "confidence": 0.13,
            },
        ]
        matched, unmatched = WRAPPER.match_fixtures_to_active_captures(
            fixtures, [capture], max_center_distance_m=1.0
        )
        self.assertEqual(["table_2"], [item["object_id"] for item in matched])
        self.assertEqual(["table_1"], [item["object_id"] for item in unmatched])
        self.assertEqual("table_1", matched[0]["_active_capture_match"]["online_target_object_id"])

    def test_one_capture_is_not_assigned_to_two_nearby_final_fixtures(self) -> None:
        capture = {
            "capture_id": "capture_1",
            "target_object_id": "online_table_1",
            "class_name": "table",
            "center_xy": np.asarray([0.0, 0.0]),
            "source_frame": 10,
        }
        fixtures = [
            {"object_id": "final_table_near", "class_name": "table", "center": [0.1, 0.0, 0.5]},
            {"object_id": "final_table_far", "class_name": "table", "center": [0.2, 0.0, 0.5]},
        ]
        matched, unmatched = WRAPPER.match_fixtures_to_active_captures(
            fixtures, [capture], max_center_distance_m=1.0
        )
        self.assertEqual(["final_table_near"], [item["object_id"] for item in matched])
        self.assertEqual(["final_table_far"], [item["object_id"] for item in unmatched])

    def test_revisited_fixture_uses_highest_quality_capture(self) -> None:
        fixtures = [
            {
                "object_id": "nightstand_1",
                "class_name": "nightstand",
                "center": [-1.97, 0.86, 0.24],
                "bbox_min": [-2.31, 0.27, 0.0],
                "bbox_max": [-1.37, 1.48, 1.57],
            }
        ]
        captures = [
            {
                "capture_id": "capture_000143_nightstand_1",
                "target_object_id": "nightstand_1",
                "class_name": "nightstand",
                "center_xy": np.asarray([-1.965, 0.840]),
                "bbox_min": [-2.30, 0.48, 0.0],
                "bbox_max": [-1.66, 1.43, 0.70],
                "source_frame": 143,
                "selected_quality_score": 10.18,
            },
            {
                "capture_id": "capture_000400_nightstand_1",
                "target_object_id": "nightstand_1",
                "class_name": "nightstand",
                "center_xy": np.asarray([-1.974, 0.865]),
                "bbox_min": [-2.30, 0.37, 0.0],
                "bbox_max": [-1.63, 1.28, 1.50],
                "source_frame": 400,
                "selected_quality_score": 10.73,
            },
        ]

        matched, unmatched = WRAPPER.match_fixtures_to_active_captures(
            fixtures, captures, max_center_distance_m=1.0
        )

        self.assertEqual([], unmatched)
        self.assertEqual(
            "capture_000400_nightstand_1",
            matched[0]["_active_capture_match"]["capture_id"],
        )

    def test_reconciled_fixture_preserves_best_capture_from_each_merged_track(self) -> None:
        fixture = {
            "object_id": "bed_1",
            "class_name": "bed",
            "center": [-0.90, -2.50, 0.55],
            "bbox_min": [-2.30, -3.35, 0.0],
            "bbox_max": [0.45, -1.65, 1.10],
            "geometry_stats": {
                "online_fixture_reconciliation": {
                    "canonical_online_object_id": "bed_1",
                    "merged_online_object_ids": ["bed_1", "bed_2"],
                    "ground_truth_used": False,
                }
            },
        }
        captures = [
            {
                "capture_id": "capture_100_bed_1",
                "target_object_id": "bed_1",
                "class_name": "bed",
                "center_xy": np.asarray([-1.60, -2.50]),
                "bbox_min": [-2.30, -3.35, 0.0],
                "bbox_max": [-1.00, -1.65, 1.10],
                "source_frame": 100,
                "selected_quality_score": 9.0,
            },
            {
                "capture_id": "capture_120_bed_2",
                "target_object_id": "bed_2",
                "class_name": "bed",
                "center_xy": np.asarray([-0.05, -2.50]),
                "bbox_min": [-0.55, -3.35, 0.0],
                "bbox_max": [0.45, -1.65, 1.10],
                "source_frame": 120,
                "selected_quality_score": 8.5,
            },
        ]
        matched, unmatched = WRAPPER.match_fixtures_to_active_captures(
            [fixture],
            captures,
            max_center_distance_m=1.0,
            min_bbox_overlap_ratio=0.25,
        )
        self.assertEqual([], unmatched)
        self.assertEqual(["bed_1", "bed_1"], [item["object_id"] for item in matched])
        self.assertEqual(
            {"capture_100_bed_1", "capture_120_bed_2"},
            {
                item["_active_capture_match"]["capture_id"]
                for item in matched
            },
        )
        self.assertTrue(
            all(
                "duplicate_lineage"
                in item["_active_capture_match"]["association"]
                for item in matched
            )
        )

    def test_large_fixture_fragment_matches_final_bbox_when_centers_are_far(self) -> None:
        capture = {
            "capture_id": "capture_000063_bed_1",
            "target_object_id": "bed_1",
            "class_name": "bed",
            "center_xy": np.asarray([-0.149, 0.177]),
            "bbox_min": [-0.406, -0.178, -0.004],
            "bbox_max": [0.265, 0.498, 0.501],
            "source_frame": 63,
        }
        fixture = {
            "object_id": "bed_2",
            "class_name": "bed",
            "center": [-1.269, -0.370, 0.435],
            "bbox_min": [-2.200, -1.056, -0.002],
            "bbox_max": [-0.069, 0.611, 0.612],
        }
        matched, unmatched = WRAPPER.match_fixtures_to_active_captures(
            [fixture],
            [capture],
            max_center_distance_m=1.0,
            min_bbox_overlap_ratio=0.25,
        )
        self.assertEqual([], unmatched)
        self.assertEqual(["bed_2"], [item["object_id"] for item in matched])
        evidence = matched[0]["_active_capture_match"]
        self.assertGreater(evidence["center_distance_m"], 1.0)
        self.assertGreater(evidence["bbox_overlap_over_smaller"], 0.49)
        self.assertIn("horizontal_bbox_overlap", evidence["association"])

    def test_low_resolution_capture_is_rejected(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            capture = root / "capture_low"
            capture.mkdir()
            (capture / "capture_info.json").write_text(
                json.dumps(
                    {
                        "target_object_id": "table_1",
                        "target_object": {"class_name": "table", "center": [0, 0, 2]},
                        "actual_resolution": [640, 360],
                    }
                ),
                encoding="utf-8",
            )
            candidates = MODULE.active_capture_candidates(
                root,
                {"object_id": "table_1", "class_name": "table", "center": [0, 0, 2]},
                max_center_distance_m=1.0,
                min_width=1920,
                min_height=1080,
            )
            self.assertEqual([], candidates)

    def test_failed_support_view_contract_is_rejected_when_required(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            capture = root / "capture_bad_view"
            capture.mkdir()
            Image.fromarray(np.full((1080, 1920, 3), 127, dtype=np.uint8)).save(capture / "rgb.png")
            Image.fromarray(np.full((1080, 1920), 2500, dtype=np.uint16)).save(capture / "depth.png")
            np.save(capture / "intrinsics.npy", np.eye(3, dtype=np.float32))
            np.save(capture / "camera_pose.npy", np.eye(4, dtype=np.float32))
            np.save(capture / "base_pose.npy", np.eye(4, dtype=np.float32))
            (capture / "capture_info.json").write_text(
                json.dumps(
                    {
                        "target_object_id": "bed_1",
                        "target_object": {"class_name": "bed", "center": [0, 0, 2]},
                        "actual_resolution": [1920, 1080],
                        "support_view_contract": {"passed": False},
                    }
                ),
                encoding="utf-8",
            )
            candidates = MODULE.active_capture_candidates(
                root,
                {
                    "object_id": "bed_1",
                    "class_name": "bed",
                    "center": [0, 0, 2],
                    "bbox_min": [-0.5, -0.5, 1.5],
                    "bbox_max": [0.5, 0.5, 2.5],
                },
                max_center_distance_m=1.0,
                min_width=1920,
                min_height=1080,
                require_support_view_contract=True,
            )
            self.assertEqual([], candidates)


if __name__ == "__main__":
    unittest.main()
