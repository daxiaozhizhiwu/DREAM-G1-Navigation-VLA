from __future__ import annotations

import importlib.util
import sys
import tempfile
import types
import unittest
from pathlib import Path
from unittest import mock

import numpy as np
from PIL import Image


ROOT = Path(__file__).resolve().parents[1]
SPEC = importlib.util.spec_from_file_location(
    "build_local_image_relation_graph",
    ROOT / "tools" / "build_local_image_relation_graph.py",
)
MODULE = importlib.util.module_from_spec(SPEC)
assert SPEC is not None and SPEC.loader is not None
sys.modules[SPEC.name] = MODULE
SPEC.loader.exec_module(MODULE)


class LocalRelationSupportFilterTest(unittest.TestCase):
    preferred_classes = [
        "bottled water",
        "plastic bottle",
        "drink bottle",
        "cola bottle",
        "notebook",
    ]

    def test_support_anchor_keeps_authoritative_reviewed_id(self) -> None:
        support = MODULE.LocalObject(
            object_id="table_2",
            class_name="table",
            confidence=0.42,
            bbox_xyxy=[10.0, 20.0, 100.0, 90.0],
            image_path="rgb.png",
            attributes={"proposal_group": "support_anchor"},
        )
        can = MODULE.LocalObject(
            object_id="drink_can_det",
            class_name="drink can",
            confidence=0.80,
            bbox_xyxy=[40.0, 30.0, 60.0, 70.0],
            image_path="rgb.png",
        )

        kept = MODULE.suppress_duplicates([support, can], 0.99)

        self.assertEqual("table_2", support.object_id)
        self.assertEqual("drink_can_1", can.object_id)
        self.assertEqual(2, len(kept))

    def test_parent_fixture_alias_is_not_emitted_as_a_fine_child(self) -> None:
        support = MODULE.LocalObject(
            object_id="shelf_anchor",
            class_name="shelf",
            confidence=0.8,
            bbox_xyxy=[0.0, 0.0, 100.0, 100.0],
            image_path="rgb.png",
            attributes={"proposal_group": "support_anchor"},
        )
        duplicate_parent = MODULE.LocalObject(
            object_id="wooden_shelf_1",
            class_name="wooden shelf",
            confidence=0.9,
            bbox_xyxy=[0.0, 0.0, 100.0, 100.0],
            image_path="rgb.png",
        )
        legitimate_part = MODULE.LocalObject(
            object_id="shelf_bracket_1",
            class_name="shelf bracket",
            confidence=0.7,
            bbox_xyxy=[10.0, 10.0, 20.0, 20.0],
            image_path="rgb.png",
        )

        kept, report = MODULE.filter_target_support_self_aliases(
            [support, duplicate_parent, legitimate_part],
            target_classes={"shelf"},
        )

        self.assertEqual(
            ["shelf_anchor", "shelf_bracket_1"],
            [item.object_id for item in kept],
        )
        self.assertEqual("target_support_self_alias", report["dropped"][0]["reason"])

    def test_nightstand_inventory_roi_keeps_full_height_lamp_region(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            image_path = root / "rgb.png"
            Image.fromarray(np.full((120, 120, 3), 128, dtype=np.uint8)).save(image_path)
            support = MODULE.LocalObject(
                object_id="nightstand_1",
                class_name="nightstand",
                confidence=0.9,
                bbox_xyxy=[40.0, 70.0, 80.0, 100.0],
                image_path=str(image_path),
            )

            _, reports = MODULE.create_support_inventory_rois(
                [image_path],
                [support],
                root / "out",
                upward_ratio=0.35,
                horizontal_margin_ratio=0.0,
            )

            self.assertEqual(1.20, reports[0]["effective_upward_ratio"])
            self.assertEqual([40, 34, 80, 100], reports[0]["roi_bbox_xyxy"])

    def test_explicit_neighbor_support_claim_drops_lamp_but_keeps_bed_items(self) -> None:
        support = MODULE.LocalObject(
            object_id="bed_1",
            class_name="bed",
            confidence=0.8,
            bbox_xyxy=[0.0, 258.0, 1395.0, 1078.0],
            image_path="rgb.png",
            attributes={"proposal_group": "support_anchor"},
        )
        lamp = MODULE.LocalObject(
            object_id="lamp_1",
            class_name="lamp",
            confidence=0.9,
            bbox_xyxy=[374.0, 259.0, 538.0, 526.0],
            image_path="rgb.png",
            attributes={
                "inventory_locations": ["on the nightstand to the left of the bed"]
            },
        )
        cup = MODULE.LocalObject(
            object_id="coffee_cup_1",
            class_name="coffee cup",
            confidence=0.9,
            bbox_xyxy=[387.0, 772.0, 449.0, 841.0],
            image_path="rgb.png",
            attributes={"inventory_locations": ["on the bed near the center"]},
        )

        kept, report = MODULE.filter_objects_to_target_support(
            [support, lamp, cup],
            target_classes={"bed"},
            horizontal_margin_ratio=0.01,
            top_margin_ratio=0.10,
            min_horizontal_containment=0.65,
        )

        self.assertEqual(["bed_1", "coffee_cup_1"], [item.object_id for item in kept])
        self.assertEqual(1, report["dropped_count"])
        self.assertEqual("mllm_reports_different_support", report["dropped"][0]["reason"])
        self.assertEqual(["nightstand"], report["dropped"][0]["reported_support_classes"])

    def test_nearby_fixture_mention_without_support_relation_is_not_rejected(self) -> None:
        obj = MODULE.LocalObject(
            object_id="pen_1",
            class_name="pen",
            confidence=0.9,
            bbox_xyxy=[10.0, 10.0, 20.0, 20.0],
            image_path="rgb.png",
            attributes={"inventory_locations": ["on the bed near the nightstand"]},
        )
        self.assertEqual({"bed"}, MODULE.inventory_reported_support_classes(obj))

    def test_inconsistent_inventory_passes_defer_to_support_geometry(self) -> None:
        support = MODULE.LocalObject(
            object_id="bed_1",
            class_name="bed",
            confidence=0.8,
            bbox_xyxy=[0.0, 258.0, 1395.0, 1078.0],
            image_path="rgb.png",
            attributes={"proposal_group": "support_anchor"},
        )
        cup = MODULE.LocalObject(
            object_id="coffee_cup_1",
            class_name="coffee cup",
            confidence=0.9,
            bbox_xyxy=[142.0, 1013.0, 241.0, 1078.0],
            image_path="rgb.png",
            attributes={
                "inventory_locations": [
                    "bottom left corner on bedside table",
                    "bottom left corner of the bed",
                ]
            },
        )

        kept, report = MODULE.filter_objects_to_target_support(
            [support, cup],
            target_classes={"bed"},
            horizontal_margin_ratio=0.01,
            top_margin_ratio=0.10,
            min_horizontal_containment=0.65,
        )

        self.assertEqual(["bed_1", "coffee_cup_1"], [item.object_id for item in kept])
        self.assertEqual(0, report["dropped_count"])
        self.assertFalse(MODULE.inventory_has_unanimous_support_conflict(cup, {"bed"}))

    def test_countertop_inventory_claim_matches_canonical_cabinet_assembly(self) -> None:
        support = MODULE.LocalObject(
            object_id="cabinet_1",
            class_name="cabinet",
            confidence=0.9,
            bbox_xyxy=[0.0, 40.0, 120.0, 110.0],
            image_path="rgb.png",
            attributes={"proposal_group": "support_anchor"},
        )
        tissue_box = MODULE.LocalObject(
            object_id="tissue_box_1",
            class_name="tissue box",
            confidence=0.8,
            bbox_xyxy=[30.0, 25.0, 60.0, 50.0],
            image_path="rgb.png",
            attributes={
                "inventory_locations": ["on the countertop near the sink"]
            },
        )

        kept, report = MODULE.filter_objects_to_target_support(
            [support, tissue_box],
            target_classes={"cabinet"},
            horizontal_margin_ratio=0.05,
            top_margin_ratio=0.30,
            min_horizontal_containment=0.65,
        )

        self.assertFalse(
            MODULE.inventory_has_unanimous_support_conflict(
                tissue_box, {"cabinet"}
            )
        )
        self.assertEqual(
            ["cabinet_1", "tissue_box_1"],
            [item.object_id for item in kept],
        )
        self.assertEqual(0, report["dropped_count"])

    def test_support_anchor_cannot_be_suppressed_by_same_box_fine_alias(self) -> None:
        support = MODULE.LocalObject(
            object_id="nightstand_1",
            class_name="nightstand",
            confidence=0.42,
            bbox_xyxy=[892.59, 675.04, 1352.72, 933.63],
            image_path="rgb.png",
            attributes={"proposal_group": "support_anchor"},
        )
        tray_alias = MODULE.LocalObject(
            object_id="tray_1",
            class_name="tray",
            confidence=0.90,
            bbox_xyxy=[892.33, 674.58, 1352.56, 932.25],
            image_path="rgb.png",
            attributes={
                "proposal_group": "inventory_confirmed",
                "inventory_confidence": 0.95,
            },
        )

        kept, dropped = MODULE.suppress_cross_class_duplicates(
            [tray_alias, support], iou_threshold=0.85
        )

        self.assertEqual(["nightstand_1"], [item.object_id for item in kept])
        self.assertEqual("tray_1", dropped[0]["object_id"])
        self.assertEqual("nightstand_1", dropped[0]["duplicate_of"])

    def test_nonpreferred_book_grounds_to_unique_notebook_candidate(self) -> None:
        grounded = MODULE.ground_inventory_label(
            {
                "label": "book",
                "observed_attributes": {"document_type": "unknown"},
            },
            preferred_classes=self.preferred_classes,
            class_aliases={},
        )

        self.assertEqual("notebook", grounded["label"])
        self.assertFalse(grounded["raw_preferred_vocabulary"])
        self.assertTrue(grounded["preferred_vocabulary"])
        self.assertTrue(grounded["requires_visual_confirmation"])
        self.assertEqual(
            "nonpreferred_book_to_unique_notebook_candidate",
            grounded["grounding_reason"],
        )

    def test_sealed_clean_plastic_bottle_uses_water_hypothesis_for_visual_confirmation(self) -> None:
        grounded = MODULE.ground_inventory_label(
            {
                "label": "plastic bottle",
                "preferred_label": "plastic bottle",
                "observed_attributes": {
                    "package": "bottle",
                    "drink_type": "unknown",
                    "fullness": "sealed_full",
                    "condition": "clean",
                },
            },
            preferred_classes=self.preferred_classes,
            class_aliases={},
        )

        self.assertEqual("bottled water", grounded["label"])
        self.assertTrue(grounded["requires_visual_confirmation"])
        self.assertEqual(
            "sealed_clean_bottle_to_controlled_water_hypothesis",
            grounded["grounding_reason"],
        )

    def test_empty_or_nonwater_plastic_bottle_is_not_promoted_to_water(self) -> None:
        for attributes in (
            {"fullness": "empty", "condition": "used", "drink_type": "unknown"},
            {"fullness": "sealed_full", "condition": "clean", "drink_type": "beer"},
        ):
            with self.subTest(attributes=attributes):
                grounded = MODULE.ground_inventory_label(
                    {"label": "plastic bottle", "observed_attributes": attributes},
                    preferred_classes=self.preferred_classes,
                    class_aliases={},
                )
                self.assertEqual("plastic bottle", grounded["label"])

    def test_transparent_bottle_reported_empty_without_visible_interior_requires_crop(self) -> None:
        grounded = MODULE.ground_inventory_label(
            {
                "label": "plastic bottle",
                "preferred_label": "plastic bottle",
                "observed_attributes": {
                    "package": "bottle",
                    "drink_type": "unknown",
                    "fullness": "empty",
                    "content_visibility": "indeterminate",
                    "condition": "clean",
                },
            },
            preferred_classes=self.preferred_classes,
            class_aliases={},
        )

        # The tentative label is retained for localization, but it cannot enter
        # the graph without independently checking the crop.  In particular,
        # this must not silently become bottled water.
        self.assertEqual("plastic bottle", grounded["label"])
        self.assertTrue(grounded["requires_visual_confirmation"])
        self.assertEqual(
            "container_subtype_requires_crop_evidence",
            grounded["grounding_reason"],
        )

    def test_visibly_empty_used_bottle_has_disposable_state_evidence(self) -> None:
        self.assertFalse(
            MODULE.container_subtype_needs_visual_confirmation(
                "plastic bottle",
                observed_attributes={
                    "fullness": "empty",
                    "content_visibility": "interior_visibly_empty",
                    "condition": "used",
                },
                controlled_candidates=["bottled water", "plastic bottle", "drink bottle"],
            )
        )

    def test_indeterminate_clean_plastic_bottle_grounds_to_neutral_container(self) -> None:
        label, reason = MODULE.evidence_safe_container_label(
            "plastic bottle",
            "plastic bottle",
            observed_attributes={
                "drink_type": "unknown",
                "fullness": "empty",
                "content_visibility": "indeterminate",
                "condition": "clean",
            },
            controlled_candidates=["bottled water", "plastic bottle", "drink bottle"],
            allowed_classes=set(self.preferred_classes),
        )

        self.assertEqual("drink bottle", label)
        self.assertEqual("unresolved_container_subtype_to_neutral_label", reason)

    def test_crop_water_attribute_can_ground_plastic_shape_to_bottled_water(self) -> None:
        label, reason = MODULE.evidence_safe_container_label(
            "plastic bottle",
            "plastic bottle",
            observed_attributes={
                "drink_type": "water",
                "fullness": "unknown",
                "content_visibility": "liquid_visible",
            },
            controlled_candidates=["bottled water", "plastic bottle", "drink bottle"],
            allowed_classes=set(self.preferred_classes),
        )

        self.assertEqual("bottled water", label)
        self.assertEqual("visible_water_attribute", reason)

    def test_parser_preserves_container_observability_attributes(self) -> None:
        parsed = MODULE.parse_mllm_json_response(
            """{
              "answer": true,
              "confidence": 0.8,
              "corrected_label": "drink bottle",
              "observed_attributes": {
                "content_visibility": "indeterminate",
                "closure_state": "sealed"
              }
            }"""
        )

        self.assertEqual("indeterminate", parsed["observed_attributes"]["content_visibility"])
        self.assertEqual("sealed", parsed["observed_attributes"]["closure_state"])

    def test_outside_vocabulary_inventory_requires_crop_verification(self) -> None:
        obj = MODULE.LocalObject(
            object_id="book_1",
            class_name="book",
            confidence=0.9,
            bbox_xyxy=[10.0, 10.0, 40.0, 40.0],
            image_path="rgb.png",
            attributes={
                "inventory_preferred_vocabulary": False,
                "inventory_expected_count": 1,
            },
        )

        report = MODULE.mark_qwen_first_ambiguities(
            [obj],
            low_detector_confidence=0.2,
            competing_hypothesis_ratio=0.8,
        )

        self.assertTrue(obj.attributes["requires_mllm_verification"])
        self.assertIn(
            "outside_controlled_vocabulary",
            obj.attributes["mllm_ambiguity_reasons"],
        )
        self.assertEqual(1, report["ambiguous_count"])

    def test_shape_confusion_family_requires_one_crop_review(self) -> None:
        obj = MODULE.LocalObject(
            object_id="pen_holder_1",
            class_name="pen holder",
            confidence=0.9,
            bbox_xyxy=[10.0, 10.0, 40.0, 40.0],
            image_path="rgb.png",
            attributes={
                "inventory_preferred_vocabulary": True,
                "inventory_expected_count": 1,
            },
        )

        report = MODULE.mark_qwen_first_ambiguities(
            [obj],
            low_detector_confidence=0.2,
            competing_hypothesis_ratio=0.8,
        )

        self.assertEqual(
            ["coffee cup", "pen holder", "tissue box"],
            MODULE.shape_confusion_candidates("coffee cup"),
        )
        self.assertEqual(
            ["coffee cup", "pen holder", "tissue box"],
            MODULE.shape_confusion_candidates("pen holder"),
        )
        self.assertEqual(1, report["ambiguous_count"])
        self.assertIn(
            "shape_confusion_family",
            obj.attributes["mllm_ambiguity_reasons"],
        )

    def test_taxonomy_inventory_miss_fallback_is_opt_in_and_class_specific(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            taxonomy = Path(temp_dir) / "taxonomy.yaml"
            taxonomy.write_text(
                """
fine_grained_objects:
  - id: pen
    detector_prompts: [pen]
    aliases: [pencil, marker]
    inventory_miss_fallback:
      enabled: true
      detector_prompts: [pen]
      box_threshold: 0.15
      text_threshold: 0.14
  - id: wallet
    detector_prompts: [wallet]
""",
                encoding="utf-8",
            )

            specs = MODULE.load_taxonomy_inventory_miss_fallback_specs(
                taxonomy,
                fixed_classes=["pen", "wallet"],
                inventory_classes=[],
                default_box_threshold=0.18,
                default_text_threshold=0.18,
            )
            already_inventoried = MODULE.load_taxonomy_inventory_miss_fallback_specs(
                taxonomy,
                fixed_classes=["pen", "wallet"],
                inventory_classes=["pen"],
                default_box_threshold=0.18,
                default_text_threshold=0.18,
            )

        self.assertEqual(1, len(specs))
        self.assertEqual("pen", specs[0]["semantic_label"])
        self.assertEqual(0.15, specs[0]["box_threshold"])
        self.assertEqual(0.14, specs[0]["text_threshold"])
        self.assertTrue(specs[0]["requires_vocabulary_verification"])
        self.assertEqual([], already_inventoried)

    def test_inventory_miss_fallback_can_anchor_to_requested_family_sibling(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            taxonomy = Path(temp_dir) / "taxonomy.yaml"
            taxonomy.write_text(
                """
fine_grained_objects:
  - id: cola_drink
    detector_prompts: [cola bottle, cola can]
    aliases: [coke can, coca cola can]
    inventory_miss_fallback:
      enabled: true
      detector_prompts: [cola can, coke can]
""",
                encoding="utf-8",
            )
            specs = MODULE.load_taxonomy_inventory_miss_fallback_specs(
                taxonomy,
                fixed_classes=["cola can"],
                inventory_classes=["red object"],
                default_box_threshold=0.12,
                default_text_threshold=0.15,
            )

        self.assertEqual(2, len(specs))
        self.assertEqual({"cola can"}, {item["semantic_label"] for item in specs})
        self.assertEqual(
            {"cola can", "coke can"},
            {item["grounding_prompt"] for item in specs},
        )

    def test_taxonomy_grounding_threshold_override_is_class_scoped(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            taxonomy = Path(temp_dir) / "taxonomy.yaml"
            taxonomy.write_text(
                """
fine_grained_objects:
  - id: pen
    detector_prompts: [pen]
    grounding_threshold_override:
      box_threshold: 0.08
      text_threshold: 0.09
  - id: notebook
    detector_prompts: [notebook]
""",
                encoding="utf-8",
            )

            overrides = MODULE.load_taxonomy_grounding_threshold_overrides(taxonomy)
            adjusted = MODULE.apply_grounding_threshold_overrides(
                [
                    {"semantic_label": "pen", "grounding_prompt": "pen"},
                    {"semantic_label": "notebook", "grounding_prompt": "notebook"},
                ],
                overrides,
            )

        self.assertEqual(
            {"pen": {"box_threshold": 0.08, "text_threshold": 0.09}},
            overrides,
        )
        self.assertEqual(0.08, adjusted[0]["box_threshold"])
        self.assertEqual(0.09, adjusted[0]["text_threshold"])
        self.assertEqual(
            "taxonomy_class_override",
            adjusted[0]["grounding_threshold_source"],
        )
        self.assertNotIn("box_threshold", adjusted[1])

    def test_taxonomy_local_min_confidence_override_is_class_scoped(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            taxonomy = Path(temp_dir) / "taxonomy.yaml"
            taxonomy.write_text(
                """
fine_grained_objects:
  - id: pen
    detector_prompts: [pen]
    local_min_confidence_override: 0.08
  - id: notebook
    detector_prompts: [notebook]
""",
                encoding="utf-8",
            )

            overrides = MODULE.load_taxonomy_local_min_confidence_overrides(
                taxonomy
            )

        self.assertEqual({"pen": 0.08}, overrides)

    def test_qwen_grounding_applies_threshold_per_fallback_spec(self) -> None:
        calls: list[tuple[list[str], float, float]] = []

        class FakeDetector:
            def __init__(
                self,
                *,
                box_threshold: float,
                text_threshold: float,
                nms_threshold: float,
                device: str,
            ) -> None:
                del nms_threshold, device
                self.box_threshold = box_threshold
                self.text_threshold = text_threshold

            def run(self, *, image: np.ndarray, classes: list[str]) -> object:
                calls.append((list(classes), self.box_threshold, self.text_threshold))
                height, width = image.shape[:2]
                return types.SimpleNamespace(
                    xyxy=np.asarray([[1.0, 1.0, width - 1.0, height - 1.0]]),
                    confidence=np.asarray([0.6]),
                    class_id=np.asarray([0]),
                    mask=np.ones((1, height, width), dtype=bool),
                )

        fake_module = types.ModuleType(
            "dovsg.perception.models.mygroundingdinosam2"
        )
        fake_module.MyGroundingDINOSAM2 = FakeDetector
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            image_path = root / "rgb.png"
            Image.new("RGB", (20, 10), color=(200, 200, 200)).save(image_path)
            specs = [
                {
                    "semantic_label": "coffee cup",
                    "grounding_prompt": "coffee cup",
                    "expected_count": 1,
                },
                {
                    "semantic_label": "pen",
                    "grounding_prompt": "pen",
                    "expected_count": 1,
                    "proposal_group": "sop_inventory_miss_fallback",
                    "semantic_source": "taxonomy_fixed_sop_inventory_miss_fallback",
                    "inventory_miss_fallback": True,
                    "requires_vocabulary_verification": True,
                    "box_threshold": 0.15,
                    "text_threshold": 0.14,
                },
            ]
            with mock.patch.dict(
                sys.modules,
                {"dovsg.perception.models.mygroundingdinosam2": fake_module},
            ):
                objects = MODULE.detect_qwen_inventory_with_grounded_sam2(
                    image_paths=[image_path],
                    specs=specs,
                    dovsg_root=root,
                    box_threshold=0.18,
                    text_threshold=0.18,
                    nms_threshold=0.50,
                    device="cpu",
                    mask_output_dir=root / "masks",
                )

        self.assertEqual(
            [(["coffee cup"], 0.18, 0.18), (["pen"], 0.15, 0.14)],
            calls,
        )
        pen = next(obj for obj in objects if obj.class_name == "pen")
        self.assertEqual("sop_inventory_miss_fallback", pen.attributes["proposal_group"])
        self.assertEqual(
            "sop_inventory_miss_fallback_groundingdino_sam2", pen.source
        )
        self.assertEqual(0.15, pen.attributes["grounding_box_threshold"])
        self.assertTrue(pen.attributes["inventory_miss_fallback"])

    def test_inventory_miss_fallback_requires_crop_and_cannot_spawn_other_class(
        self,
    ) -> None:
        fallback = MODULE.LocalObject(
            object_id="pen_1",
            class_name="pen",
            confidence=0.53,
            bbox_xyxy=[10.0, 10.0, 50.0, 20.0],
            image_path="rgb.png",
            attributes={"inventory_miss_fallback": True},
        )

        report = MODULE.mark_qwen_first_ambiguities(
            [fallback],
            low_detector_confidence=0.20,
            competing_hypothesis_ratio=0.80,
        )
        allowed, reason = MODULE.localization_correction_policy(
            fallback,
            "notebook",
            {"pen", "notebook"},
        )

        self.assertEqual(1, report["ambiguous_count"])
        self.assertIn(
            "inventory_miss_sop_fallback",
            fallback.attributes["mllm_ambiguity_reasons"],
        )
        self.assertFalse(allowed)
        self.assertEqual(
            "inventory_miss_fallback_cannot_spawn_corrected_class", reason
        )

    def test_inventory_count_conflict_verifies_all_candidates_and_drops_false_primary(
        self,
    ) -> None:
        """A high-score false box must not consume the inventory count slot."""

        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            image_path = root / "rgb.png"
            Image.new("RGB", (120, 100), color=(220, 220, 220)).save(image_path)
            false_headboard = MODULE.LocalObject(
                object_id="notebook_1",
                class_name="notebook",
                confidence=0.91,
                bbox_xyxy=[2.0, 3.0, 112.0, 72.0],
                image_path=str(image_path),
                attributes={
                    "proposal_group": "inventory_confirmed",
                    "inventory_expected_count": 1,
                },
            )
            true_notebook = MODULE.LocalObject(
                object_id="notebook_2",
                class_name="notebook",
                confidence=0.62,
                bbox_xyxy=[45.0, 70.0, 78.0, 91.0],
                image_path=str(image_path),
                attributes={
                    "proposal_group": "inventory_confirmed",
                    "inventory_expected_count": 1,
                },
            )
            candidates = [false_headboard, true_notebook]

            ambiguity = MODULE.mark_qwen_first_ambiguities(
                candidates,
                low_detector_confidence=0.20,
                competing_hypothesis_ratio=0.80,
            )

            self.assertEqual(2, ambiguity["ambiguous_count"])
            self.assertEqual([], ambiguity["accepted_without_crop"])
            for candidate in candidates:
                self.assertTrue(candidate.attributes["requires_mllm_verification"])
                self.assertIn(
                    "localized_count_exceeds_inventory",
                    candidate.attributes["mllm_ambiguity_reasons"],
                )

            responses = iter(
                [
                    """{
                      "answer": false,
                      "confidence": 0.99,
                      "corrected_label": "bed",
                      "observed_attributes": {},
                      "caption": "The marked region is a headboard, not a notebook."
                    }""",
                    """{
                      "answer": true,
                      "confidence": 0.96,
                      "corrected_label": "notebook",
                      "observed_attributes": {"document_type": "notebook"},
                      "caption": "A notebook is visible inside the marked region."
                    }""",
                ]
            )

            class FakeClient:
                last_usage: dict[str, object] = {}

                def __call__(self, _content: object) -> str:
                    return next(responses)

            with mock.patch.object(
                MODULE, "make_mllm_client", return_value=FakeClient()
            ):
                kept, verification = MODULE.verify_objects_with_mllm(
                    candidates,
                    provider="qwen",
                    model="offline-test",
                    api_key="",
                    base_url="",
                    timeout_sec=1,
                    confidence_threshold=0.70,
                    keep_unverified=False,
                    drop_rejected=True,
                    max_objects=0,
                    crop_padding=2,
                    output_dir=root / "output",
                    accept_corrections=True,
                    correction_confidence_threshold=0.70,
                    allowed_correction_classes={"notebook", "bed"},
                    preferred_classes=["notebook", "bed"],
                    ambiguous_only=True,
                )

            # Duplicate suppression intentionally renumbers surviving object
            # IDs, so assert object identity/bounds rather than the old suffix.
            self.assertEqual(1, len(kept))
            self.assertIs(true_notebook, kept[0])
            self.assertEqual([45.0, 70.0, 78.0, 91.0], kept[0].bbox_xyxy)
            self.assertEqual(
                ["rejected", "verified"],
                [item["status"] for item in verification],
            )
            self.assertEqual(
                "excess_localization_cannot_spawn_corrected_class",
                verification[0]["correction_rejection_reason"],
            )

    def test_all_candidate_reviews_get_context_and_crop(
        self,
    ) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            image_path = root / "rgb.png"
            Image.new("RGB", (160, 120), color=(220, 220, 220)).save(image_path)
            bottle = MODULE.LocalObject(
                object_id="plastic_bottle_1",
                class_name="plastic bottle",
                confidence=0.82,
                bbox_xyxy=[18.0, 24.0, 52.0, 101.0],
                image_path=str(image_path),
                attributes={
                    "controlled_vocabulary_candidates": [
                        "bottled water",
                        "plastic bottle",
                        "drink bottle",
                    ],
                    "inventory_observed_attributes": {
                        "content_visibility": "indeterminate",
                        "fullness": "empty",
                    },
                },
            )
            notebook = MODULE.LocalObject(
                object_id="notebook_1",
                class_name="notebook",
                confidence=0.78,
                bbox_xyxy=[84.0, 62.0, 139.0, 98.0],
                image_path=str(image_path),
                attributes={
                    "controlled_vocabulary_candidates": ["notebook"],
                },
            )
            responses = iter(
                [
                    """{
                      "answer": true,
                      "confidence": 0.91,
                      "corrected_label": "drink bottle",
                      "observed_attributes": {
                        "drink_type": "unknown",
                        "fullness": "unknown",
                        "content_visibility": "indeterminate"
                      },
                      "caption": "Bottle geometry is visible, but subtype is unresolved."
                    }""",
                    """{
                      "answer": true,
                      "confidence": 0.95,
                      "corrected_label": "notebook",
                      "observed_attributes": {"document_type": "notebook"},
                      "caption": "The marked crop contains a notebook."
                    }""",
                ]
            )

            class RecordingClient:
                last_usage: dict[str, object] = {}

                def __init__(self) -> None:
                    self.calls: list[list[object]] = []

                def __call__(self, content: list[object]) -> str:
                    self.calls.append(content)
                    return next(responses)

            client = RecordingClient()
            with mock.patch.object(
                MODULE, "make_mllm_client", return_value=client
            ):
                _kept, verification = MODULE.verify_objects_with_mllm(
                    [bottle, notebook],
                    provider="qwen",
                    model="offline-test",
                    api_key="",
                    base_url="",
                    timeout_sec=1,
                    confidence_threshold=0.70,
                    keep_unverified=False,
                    drop_rejected=True,
                    max_objects=0,
                    crop_padding=4,
                    output_dir=root / "output",
                    accept_corrections=True,
                    correction_confidence_threshold=0.70,
                    allowed_correction_classes=set(self.preferred_classes),
                    preferred_classes=self.preferred_classes,
                    ambiguous_only=False,
                )

            self.assertEqual(2, len(client.calls))
            container_call, ordinary_call = client.calls
            self.assertEqual(
                ["Image 1 - full scene context:", "Image 2 - target crop:"],
                [container_call[1], container_call[3]],
            )
            self.assertEqual(
                2,
                sum(isinstance(item, Image.Image) for item in container_call),
            )
            self.assertIn(
                "Image 1 is the red-boxed full scene context",
                str(container_call[0]),
            )
            self.assertIn(
                "Image 2 is the red-boxed tight crop",
                str(container_call[0]),
            )
            self.assertEqual(
                ["Image 1 - full scene context:", "Image 2 - target crop:"],
                [ordinary_call[1], ordinary_call[3]],
            )
            self.assertEqual(
                2,
                sum(isinstance(item, Image.Image) for item in ordinary_call),
            )
            self.assertIn(
                "Image 1 is the red-boxed full scene context",
                str(ordinary_call[0]),
            )
            self.assertEqual(
                ["full_context_plus_tight_crop", "full_context_plus_tight_crop"],
                [item["verification_view_mode"] for item in verification],
            )
            self.assertEqual(
                [2, 2],
                [item["verification_image_count"] for item in verification],
            )
            self.assertTrue(Path(verification[0]["full_image_path"]).is_file())
            self.assertTrue(Path(verification[1]["full_image_path"]).is_file())

    def test_tiny_object_annotation_does_not_overpaint_candidate_pixels(
        self,
    ) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            image_path = root / "rgb.png"
            image = Image.new("RGB", (120, 80), color=(240, 240, 240))
            for x in range(45, 76):
                for y in range(38, 43):
                    image.putpixel((x, y), (25, 25, 25))
            image.save(image_path)
            pen = MODULE.LocalObject(
                object_id="pen_1",
                class_name="pen",
                confidence=0.11,
                bbox_xyxy=[45.0, 38.0, 75.0, 42.0],
                image_path=str(image_path),
            )

            context = MODULE.annotate_object_for_mllm(
                image_path,
                pen,
                root / "context.png",
            )
            crop = MODULE.crop_object_for_mllm(
                image_path,
                pen,
                root / "crop.png",
                16,
            )

        self.assertEqual((25, 25, 25), context.getpixel((60, 40)))
        # Crop origin is (29, 22), so the candidate midpoint is (31, 18).
        self.assertEqual((25, 25, 25), crop.getpixel((31, 18)))

    def test_inventory_metadata_preserves_vocabulary_grounding_audit(self) -> None:
        metadata = MODULE.build_inventory_metadata(
            [
                {
                    "status": "ok",
                    "objects": [
                        {
                            "label": "notebook",
                            "raw_label": "book",
                            "count": 1,
                            "confidence": 0.9,
                            "preferred_vocabulary": True,
                            "raw_preferred_vocabulary": False,
                            "requires_vocabulary_verification": True,
                            "controlled_vocabulary_candidates": ["notebook"],
                            "vocabulary_grounding_reason": "nonpreferred_book_to_unique_notebook_candidate",
                        }
                    ],
                }
            ]
        )

        notebook = metadata["notebook"]
        self.assertTrue(notebook["preferred_vocabulary"])
        self.assertFalse(notebook["raw_preferred_vocabulary"])
        self.assertEqual(["book"], notebook["raw_labels"])
        self.assertTrue(notebook["requires_vocabulary_verification"])
        self.assertEqual(["notebook"], notebook["controlled_vocabulary_candidates"])
        specs = MODULE.inventory_grounding_specs(metadata, {})
        self.assertEqual(
            {"notebook", "book"},
            {
                item["grounding_prompt"]
                for item in specs
                if item["semantic_label"] == "notebook"
            },
        )

    def test_cross_class_nms_uses_box_score_before_image_inventory_confidence(self) -> None:
        def candidate(
            object_id: str,
            class_name: str,
            detector_confidence: float,
            inventory_confidence: float,
            bbox: list[float],
        ) -> object:
            return MODULE.LocalObject(
                object_id=object_id,
                class_name=class_name,
                confidence=detector_confidence,
                bbox_xyxy=bbox,
                image_path="rgb.png",
                attributes={
                    "proposal_group": "inventory_confirmed",
                    "inventory_confidence": inventory_confidence,
                },
            )

        # Whole-image inventory is slightly more confident that a lamp exists,
        # but the local detector strongly says this overlapping box is a bottle.
        water = candidate(
            "bottled_water_1",
            "bottled water",
            0.87,
            0.95,
            [20.0, 30.0, 60.0, 120.0],
        )
        false_lamp = candidate(
            "table_lamp_1",
            "table lamp",
            0.24,
            0.99,
            [20.2, 30.1, 60.1, 120.2],
        )

        kept, dropped = MODULE.suppress_cross_class_duplicates(
            [false_lamp, water],
            iou_threshold=0.85,
        )

        self.assertEqual(["bottled water"], [obj.class_name for obj in kept])
        self.assertEqual("table lamp", dropped[0]["class_name"])
        self.assertEqual(
            "proposal_source_priority_then_detector_confidence_then_inventory_confidence",
            dropped[0]["selection_policy"],
        )

    def test_cross_class_nms_still_keeps_true_lamp_when_its_box_score_is_higher(self) -> None:
        lamp = MODULE.LocalObject(
            object_id="table_lamp_1",
            class_name="table lamp",
            confidence=0.80,
            bbox_xyxy=[20.0, 30.0, 60.0, 120.0],
            image_path="rgb.png",
            attributes={"proposal_group": "inventory_confirmed", "inventory_confidence": 0.99},
        )
        false_water = MODULE.LocalObject(
            object_id="bottled_water_1",
            class_name="bottled water",
            confidence=0.31,
            bbox_xyxy=[20.1, 30.0, 60.2, 120.1],
            image_path="rgb.png",
            attributes={"proposal_group": "inventory_confirmed", "inventory_confidence": 0.95},
        )

        kept, _ = MODULE.suppress_cross_class_duplicates(
            [false_water, lamp],
            iou_threshold=0.85,
        )

        self.assertEqual(["table lamp"], [obj.class_name for obj in kept])

    def test_sop_can_fallback_reaches_crop_verification_before_generic_red_object(self) -> None:
        fallback = MODULE.LocalObject(
            object_id="cola_can_1",
            class_name="cola can",
            confidence=0.83,
            bbox_xyxy=[350.0, 40.0, 420.0, 150.0],
            image_path="rgb.png",
            attributes={
                "proposal_group": "sop_inventory_miss_fallback",
                "inventory_miss_fallback": True,
            },
        )
        generic = MODULE.LocalObject(
            object_id="red_object_1",
            class_name="red object",
            confidence=0.76,
            bbox_xyxy=[351.0, 41.0, 419.0, 149.0],
            image_path="rgb.png",
            attributes={"proposal_group": "inventory_confirmed"},
        )

        kept, dropped = MODULE.suppress_cross_class_duplicates(
            [generic, fallback], iou_threshold=0.85
        )

        self.assertEqual(["cola can"], [obj.class_name for obj in kept])
        self.assertEqual("red object", dropped[0]["class_name"])
        self.assertIn(
            "red object",
            {
                item["class_name"]
                for item in kept[0].attributes["alternative_class_hypotheses"]
            },
        )

    def test_rejected_excess_localization_cannot_spawn_a_different_class(self) -> None:
        excess = MODULE.LocalObject(
            object_id="bottled_water_2",
            class_name="bottled water",
            confidence=0.31,
            bbox_xyxy=[20.0, 30.0, 60.0, 120.0],
            image_path="rgb.png",
            attributes={
                "mllm_ambiguity_reasons": [
                    "contextual_vocabulary_grounding",
                    "localized_count_exceeds_inventory",
                ]
            },
        )

        allowed, reason = MODULE.localization_correction_policy(
            excess,
            "plastic bottle",
            {"bottled water", "plastic bottle"},
        )

        self.assertFalse(allowed)
        self.assertEqual("excess_localization_cannot_spawn_corrected_class", reason)
        same_allowed, _ = MODULE.localization_correction_policy(
            excess,
            "bottled water",
            {"bottled water", "plastic bottle"},
        )
        self.assertTrue(same_allowed)


if __name__ == "__main__":
    unittest.main()
