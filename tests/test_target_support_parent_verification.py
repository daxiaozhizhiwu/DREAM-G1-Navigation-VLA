from __future__ import annotations

import argparse
import importlib.util
import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from PIL import Image


ROOT = Path(__file__).resolve().parents[1]


def load_tool(module_name: str, relative_path: str):
    spec = importlib.util.spec_from_file_location(module_name, ROOT / relative_path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


LOCAL_GRAPH = load_tool(
    "target_support_build_local_image_relation_graph",
    "tools/build_local_image_relation_graph.py",
)
INSPECTION = load_tool(
    "target_support_run_g1_local_inspection",
    "tools/run_g1_local_inspection.py",
)


class FakeVisionClient:
    def __init__(self, response: dict):
        self.response = response
        self.last_usage = {"total_tokens": 17}
        self.calls: list[list] = []

    def __call__(self, command):
        self.calls.append(command)
        return json.dumps(self.response)


def active_args() -> argparse.Namespace:
    return argparse.Namespace(
        target_support_class="",
        use_mllm_inventory=True,
        use_mllm_verify=True,
        backend="qwen_grounded_sam2",
        require_target_support_anchor=True,
        local_scene_graph_json="",
        allow_processed_target=False,
    )


def capture_info() -> dict:
    return {
        "navigation_goal": {
            "target_object": {"object_id": "bed_3", "class_name": "bed"}
        }
    }


class TargetSupportParentVerificationTest(unittest.TestCase):
    @staticmethod
    def support(object_id: str, bbox: list[float], confidence: float = 0.5):
        return LOCAL_GRAPH.LocalObject(
            object_id=object_id,
            class_name="shelf",
            confidence=confidence,
            bbox_xyxy=bbox,
            image_path="unused.png",
        )

    def test_projected_center_containment_precedes_bbox_iou(self) -> None:
        expected_bbox = [0.0, 0.0, 100.0, 100.0]
        expected_center = [90.0, 50.0]
        center_anchor = self.support("center", [85.0, 45.0, 95.0, 55.0], 0.2)
        high_iou_anchor = self.support("high_iou", [0.0, 0.0, 80.0, 100.0], 0.9)

        selected = max(
            [high_iou_anchor, center_anchor],
            key=lambda item: LOCAL_GRAPH.target_support_anchor_rank(
                item, expected_bbox, expected_center
            ),
        )

        self.assertEqual("center", selected.object_id)
        metrics = LOCAL_GRAPH.target_support_anchor_metrics(
            selected, expected_bbox, expected_center
        )
        self.assertTrue(metrics["target_center_inside_bbox"])
        self.assertEqual(0.0, metrics["target_center_distance_to_bbox_px"])

    def test_projected_center_distance_precedes_iou_for_noncontaining_boxes(self) -> None:
        expected_bbox = [0.0, 0.0, 100.0, 100.0]
        expected_center = [120.0, 50.0]
        nearer = self.support("nearer", [90.0, 40.0, 110.0, 60.0], 0.2)
        higher_iou = self.support("higher_iou", [0.0, 0.0, 100.0, 100.0], 0.9)

        selected = max(
            [higher_iou, nearer],
            key=lambda item: LOCAL_GRAPH.target_support_anchor_rank(
                item, expected_bbox, expected_center
            ),
        )

        self.assertEqual("nearer", selected.object_id)
        self.assertEqual(
            10.0,
            LOCAL_GRAPH.target_support_anchor_metrics(
                nearer, expected_bbox, expected_center
            )["target_center_distance_to_bbox_px"],
        )

    def test_anchor_rank_without_center_preserves_legacy_iou_order(self) -> None:
        expected_bbox = [0.0, 0.0, 100.0, 100.0]
        high_iou = self.support("high_iou", [0.0, 0.0, 90.0, 100.0], 0.1)
        high_confidence = self.support("high_confidence", [0.0, 0.0, 40.0, 100.0], 0.99)

        selected = max(
            [high_confidence, high_iou],
            key=lambda item: LOCAL_GRAPH.target_support_anchor_rank(
                item, expected_bbox, None
            ),
        )

        self.assertEqual("high_iou", selected.object_id)

    def test_verified_fragment_uses_sensor_projected_inventory_envelope(self) -> None:
        support = self.support(
            "bed_fragment",
            [55.0, 0.0, 95.0, 45.0],
            0.91,
        )
        support.attributes = {
            "proposal_group": "support_anchor",
            "mask_path": "/tmp/fragment-mask.png",
        }

        inventory_support, report = (
            LOCAL_GRAPH.projected_support_inventory_geometry(
                support,
                [0.0, 30.0, 100.0, 100.0],
                [50.0, 65.0],
            )
        )

        self.assertTrue(report["applied"])
        self.assertEqual([0.0, 30.0, 115.0, 100.0], inventory_support.bbox_xyxy)
        self.assertEqual(15.0, report["horizontal_uncertainty_margin_px"])
        self.assertNotIn("mask_path", inventory_support.attributes)
        self.assertEqual(
            [55.0, 0.0, 95.0, 45.0],
            inventory_support.attributes["detected_anchor_bbox_xyxy"],
        )
        self.assertFalse(report["ground_truth_used"])

    def test_containing_anchor_retains_detector_geometry_for_inventory(self) -> None:
        support = self.support(
            "complete_bed",
            [0.0, 20.0, 100.0, 100.0],
            0.91,
        )

        inventory_support, report = (
            LOCAL_GRAPH.projected_support_inventory_geometry(
                support,
                [0.0, 30.0, 100.0, 100.0],
                [50.0, 65.0],
            )
        )

        self.assertIs(support, inventory_support)
        self.assertFalse(report["applied"])
        self.assertEqual(
            "detected_anchor_geometry_is_sufficient",
            report["reason"],
        )

    def test_foreground_anchor_containing_center_uses_full_projected_footprint(
        self,
    ) -> None:
        support = self.support(
            "foreground_bench_as_bed",
            [48.0, 45.0, 100.0, 100.0],
            0.91,
        )

        inventory_support, report = (
            LOCAL_GRAPH.projected_support_inventory_geometry(
                support,
                [0.0, 20.0, 100.0, 100.0],
                [50.0, 65.0],
            )
        )

        self.assertTrue(report["target_center_inside_detected_bbox"])
        self.assertTrue(report["applied"])
        self.assertEqual(
            "verified_local_anchor_did_not_cover_projected_target_footprint",
            report["reason"],
        )
        self.assertLess(
            report["detected_projected_bbox_iou"],
            report["min_sufficient_projected_iou"],
        )
        self.assertEqual([0.0, 20.0, 115.0, 100.0], inventory_support.bbox_xyxy)

    def test_latest_replay_capture_forwards_camera_sweep_contexts(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            state = root / "state"
            capture = root / "capture"
            graph = root / "graph"
            state.mkdir()
            graph.mkdir()
            (state / "frames.jsonl").write_text(
                json.dumps({"obs_id": -1}) + "\n",
                encoding="utf-8",
            )
            Image.new("RGB", (64, 48), color=(200, 200, 200)).save(
                state / "rgb_latest.png"
            )
            contexts = [
                {
                    "candidate_id": "pan_tilt_02",
                    "rgb_path": str(state / "alternate.png"),
                    "projected_bbox_xyxy": [4, 5, 50, 40],
                    "fixed_base_position": True,
                    "ground_truth_used": False,
                }
            ]
            (state / "simulation_inspection_replay.json").write_text(
                json.dumps({"camera_sweep_contexts": contexts}),
                encoding="utf-8",
            )

            info = INSPECTION.capture_latest_frame(
                state,
                capture,
                {"target_object": {"object_id": "bed_1"}},
                graph,
            )

            self.assertEqual(contexts, info["camera_sweep_contexts"])
            self.assertTrue(
                (capture / "simulation_inspection_replay.json").is_file()
            )

    def run_mock_verification(
        self,
        response: dict,
        *,
        support_class: str = "bed",
        class_aliases: dict[str, str] | None = None,
        verification_bbox_xyxy: list[float] | None = None,
        allowed_reclassification_classes: set[str] | None = None,
        context_count: int = 0,
        context_fixed_base: bool = True,
    ) -> tuple[dict, FakeVisionClient]:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            image_path = root / "rgb.png"
            Image.new("RGB", (160, 120), color=(220, 220, 220)).save(image_path)
            support = LOCAL_GRAPH.LocalObject(
                object_id="bed_1",
                class_name=support_class,
                confidence=0.92,
                bbox_xyxy=[20.0, 25.0, 145.0, 110.0],
                image_path=str(image_path),
                attributes={"proposal_group": "support_anchor"},
            )
            client = FakeVisionClient(response)
            context_views: list[dict] = []
            for index in range(context_count):
                alternate_path = root / f"alternate_{index}.png"
                Image.new(
                    "RGB",
                    (160, 120),
                    color=(200 - index * 10, 210, 220),
                ).save(alternate_path)
                context_views.append(
                    {
                        "candidate_id": f"pan_tilt_{index + 1:02d}",
                        "rgb_path": str(alternate_path),
                        "projected_bbox_xyxy": [10, 15, 150, 115],
                        "yaw_offset_deg": 10 * (index + 1),
                        "pitch_offset_deg": 0,
                        "fixed_base_position": context_fixed_base,
                        "semantic_context_only": not context_fixed_base,
                        "geometry_fusion_allowed": False,
                        "depth_backprojection_allowed": False,
                        "ground_truth_used": False,
                    }
                )
            with mock.patch.object(
                LOCAL_GRAPH, "make_mllm_client", return_value=client
            ):
                report = LOCAL_GRAPH.verify_target_support_anchor_with_mllm(
                    support,
                    provider="qwen",
                    model="offline-mock",
                    api_key="not-used",
                    base_url="https://not-used.invalid/v1",
                    timeout_sec=1,
                    confidence_threshold=0.45,
                    crop_padding=8,
                    output_dir=root / "result",
                    class_aliases=class_aliases or {},
                    verification_bbox_xyxy=verification_bbox_xyxy,
                    allowed_reclassification_classes=(
                        allowed_reclassification_classes
                    ),
                    context_views=context_views,
                )
            self.assertEqual(1, len(client.calls))
            supplied_images = [
                item for item in client.calls[0] if isinstance(item, Image.Image)
            ]
            self.assertEqual(2 + context_count, len(supplied_images))
            self.assertTrue(
                (root / "result" / "target_support_mllm_verification.json").is_file()
            )
            return report, client

    def test_parent_verification_integrates_fixed_base_multi_angle_context(
        self,
    ) -> None:
        report, client = self.run_mock_verification(
            {
                "answer": True,
                "confidence": 0.94,
                "corrected_label": "bed",
                "caption": "Alternate views consistently show the same bed.",
            },
            context_count=2,
        )

        self.assertTrue(report["passed"])
        self.assertTrue(report["multi_angle_context_used"])
        self.assertEqual(2, report["multi_angle_context_count"])
        self.assertIn(
            "Integrate evidence across all views",
            str(client.calls[0][0]),
        )

    def test_parent_verification_accepts_pose_varied_semantic_only_context(
        self,
    ) -> None:
        report, client = self.run_mock_verification(
            {
                "answer": True,
                "confidence": 0.93,
                "corrected_label": "bed",
                "caption": "Both observations show the same bed.",
            },
            context_count=1,
            context_fixed_base=False,
        )

        self.assertTrue(report["passed"])
        self.assertTrue(report["pose_varied_semantic_context_used"])
        self.assertFalse(report["context_geometry_fusion_used"])
        self.assertFalse(report["context_depth_backprojection_used"])
        self.assertIn("semantic corroboration only", str(client.calls[0]))

    def test_parent_verification_prefers_sensor_projected_fixture_footprint(
        self,
    ) -> None:
        report, client = self.run_mock_verification(
            {
                "answer": True,
                "confidence": 0.96,
                "corrected_label": "bed",
                "caption": "The projected region is dominated by a bed.",
            },
            verification_bbox_xyxy=[5.0, 10.0, 155.0, 115.0],
        )

        self.assertEqual(
            "sensor_projected_target_fixture",
            report["verification_bbox_source"],
        )
        self.assertEqual([5.0, 10.0, 155.0, 115.0], report["bbox_xyxy"])
        self.assertEqual(
            [20.0, 25.0, 145.0, 110.0],
            report["detected_anchor_bbox_xyxy"],
        )
        self.assertIn("sensor-projected target footprint", str(client.calls[0][0]))

    def test_scene_taxonomy_alias_keeps_service_counter_parent_consistent(self) -> None:
        aliases = LOCAL_GRAPH.load_taxonomy_aliases(
            ROOT / "configs/scene_graph/july_demo_keyword_taxonomy.yaml"
        )
        report, _client = self.run_mock_verification(
            {
                "answer": True,
                "confidence": 0.95,
                "corrected_label": "display case",
                "caption": "The marked parent is a display case counter.",
            },
            support_class="service counter",
            class_aliases=aliases,
        )

        self.assertEqual("service counter", aliases["display case"])
        self.assertEqual("service counter", report["identified_label"])
        self.assertTrue(report["label_matches_requested"])
        self.assertTrue(report["passed"])
        self.assertEqual("verified", report["status"])

    def test_cabinet_support_detection_expands_counter_prompts(self) -> None:
        prompts = LOCAL_GRAPH.target_support_detection_prompts(["cabinet"])
        self.assertIn("cabinet", prompts)
        self.assertIn("countertop", prompts)
        self.assertIn("kitchen counter", prompts)

    def test_countertop_can_confirm_canonical_cabinet_assembly(self) -> None:
        aliases = LOCAL_GRAPH.load_taxonomy_aliases(
            ROOT / "configs/scene_graph/july_demo_keyword_taxonomy.yaml"
        )
        report, _client = self.run_mock_verification(
            {
                "answer": False,
                "confidence": 0.94,
                "corrected_label": "countertop",
                "caption": "The marked support is a countertop rather than a literal cabinet.",
            },
            support_class="cabinet",
            class_aliases=aliases,
        )

        self.assertEqual("cabinet", report["identified_label"])
        self.assertTrue(report["label_matches_requested"])
        self.assertTrue(report["accepted_context_equivalent_correction"])
        self.assertTrue(report["passed"])
        args = active_args()
        args.target_support_class = "cabinet"
        audit = INSPECTION.validate_target_support_parent_verification(
            args,
            {"target_support_verification": report},
            capture_info(),
        )
        self.assertTrue(audit["contract_valid"])
        self.assertIn(
            "verified_context_equivalent_correction",
            audit["accepted_independent_verification_statuses"],
        )

    def test_correct_bed_parent_passes_independent_mock_vlm_and_completion_gate(self) -> None:
        report, _client = self.run_mock_verification(
            {
                "answer": True,
                "confidence": 0.96,
                "corrected_label": "bed",
                "caption": "The marked fixture visibly has a mattress and bed frame.",
            }
        )

        self.assertTrue(report["passed"])
        self.assertEqual("verified", report["status"])
        self.assertEqual(
            "independent_target_support_crop_and_full_image_mllm",
            report["evidence_source"],
        )
        audit = INSPECTION.validate_target_support_parent_verification(
            active_args(), {"target_support_verification": report}, capture_info()
        )
        self.assertTrue(audit["contract_valid"])

    def test_counter_mislabeled_as_bed_is_rejected_and_cannot_complete(self) -> None:
        report, _client = self.run_mock_verification(
            {
                "answer": False,
                "confidence": 0.99,
                "corrected_label": "countertop",
                "caption": "The marked region is a marble countertop, not a bed.",
            }
        )

        self.assertFalse(report["passed"])
        self.assertEqual("corrected_different_fixture", report["status"])
        self.assertEqual("countertop", report["identified_label"])
        with self.assertRaisesRegex(
            RuntimeError, "cannot complete|not independently VLM-verified"
        ):
            INSPECTION.validate_target_support_parent_verification(
                active_args(), {"target_support_verification": report}, capture_info()
            )

    def test_frozen_parent_ontology_allows_full_image_bed_reclassification(
        self,
    ) -> None:
        report, _client = self.run_mock_verification(
            {
                "answer": False,
                "confidence": 0.98,
                "corrected_label": "bed",
                "caption": "The full image clearly shows a bed, not a desk.",
            },
            support_class="desk",
            allowed_reclassification_classes={"bed", "desk", "nightstand"},
        )

        self.assertTrue(report["passed"])
        self.assertTrue(report["authoritative_reclassification"])
        self.assertEqual(
            "verified_authoritative_reclassification", report["status"]
        )
        self.assertEqual("bed", report["resolved_label"])
        args = active_args()
        args.target_support_class = "desk"
        args.allowed_parent_classes = "bed,desk,nightstand"
        info = {
            "navigation_goal": {
                "target_object": {"object_id": "bed_1", "class_name": "desk"}
            }
        }
        audit = INSPECTION.validate_target_support_parent_verification(
            args,
            {"target_support_verification": report},
            info,
        )
        self.assertTrue(audit["contract_valid"])
        self.assertTrue(audit["authoritative_reclassification_accepted"])
        self.assertEqual("bed", audit["resolved_class_name"])

    def test_child_lamp_cannot_be_promoted_to_alternate_parent_fixture(self) -> None:
        report, _client = self.run_mock_verification(
            {
                "answer": False,
                "confidence": 1.0,
                "corrected_label": "lamp",
                "caption": "The crop is dominated by a lamp on the support.",
            }
        )

        self.assertFalse(report["passed"])
        self.assertEqual("nonfixture_foreground_occlusion", report["status"])
        self.assertEqual("lamp", report["identified_label"])
        self.assertFalse(report["alternate_fixture_evidence_eligible"])
        self.assertEqual(
            "vlm_named_nonfixture_instead_of_parent_fixture",
            report["failure_reason"],
        )
        self.assertIn(
            "ignoring any lamp, cup",
            str(_client.calls[0][0]).lower(),
        )

    def test_parent_prompt_explicitly_ignores_objects_placed_on_fixture(self) -> None:
        prompt = LOCAL_GRAPH.TARGET_SUPPORT_MLLM_VERIFY_PROMPT.lower()
        self.assertIn("underlying large", prompt)
        self.assertIn("ignore lamps, cups", prompt)
        self.assertIn('corrected_label="unknown"', prompt)

    def test_fine_inventory_status_cannot_substitute_for_missing_parent_contract(self) -> None:
        graph = {
            "objects": [
                {
                    "class_name": "bed",
                    "attributes": {
                        "proposal_group": "support_anchor",
                        "mllm_verification": {
                            "status": "accepted_qwen_inventory",
                            "answer": True,
                        },
                    },
                }
            ]
        }

        with self.assertRaisesRegex(RuntimeError, "cannot complete"):
            INSPECTION.validate_target_support_parent_verification(
                active_args(), graph, capture_info()
            )


if __name__ == "__main__":
    unittest.main()
