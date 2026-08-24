from __future__ import annotations

import unittest
import json
import tempfile
from collections import Counter
from pathlib import Path

from dream.simulation.dynamic_schedule import (
    apply_state_event,
    build_surface_placement_manifest,
    initial_states,
    object_configs,
    require_valid_surface_placement_manifest,
    resolve_surface_position,
    load_dynamic_schedule,
    resting_orientation_mode,
    select_resting_orientation,
)
from dream.simulation.experiment_config import load_experiment_config


class DynamicScheduleTest(unittest.TestCase):
    def setUp(self) -> None:
        self.schedule = {
            "objects": {
                "cup_gt": {
                    "name": "dynamic_cup",
                    "category": "coffee_cup",
                    "model": "ckkwmj",
                    "initial": {"present": False, "parent_id": "table_1"},
                }
            },
            "events": [],
        }

    def test_hidden_objects_start_outside_the_scene(self) -> None:
        state = initial_states(self.schedule)["cup_gt"]
        config = object_configs(self.schedule)[0]
        self.assertFalse(state["present"])
        self.assertFalse(config["visible"])
        self.assertEqual(-100.0, config["position"][2])
        self.assertFalse(config["fixed_base"])
        self.assertIsNone(config["kinematic_only"])

    def test_invalid_surface_placement_manifest_fails_closed(self) -> None:
        manifest = build_surface_placement_manifest(
            [
                {"object_id": "cup_gt", "placement_valid": True},
                {"object_id": "book_gt", "placement_valid": False},
            ]
        )
        self.assertFalse(manifest["all_placements_valid"])
        self.assertEqual(["book_gt"], manifest["invalid_placements"])
        with self.assertRaisesRegex(RuntimeError, "book_gt"):
            require_valid_surface_placement_manifest(manifest)

    def test_valid_surface_placement_manifest_is_accepted(self) -> None:
        manifest = build_surface_placement_manifest(
            [{"object_id": "cup_gt", "placement_valid": True}]
        )
        self.assertTrue(manifest["all_placements_valid"])
        require_valid_surface_placement_manifest(manifest)

    def test_static_benchmark_schedule_uses_a_real_fixed_base(self) -> None:
        self.schedule["fixed_base"] = True
        config = object_configs(self.schedule)[0]
        self.assertTrue(config["fixed_base"])
        self.assertTrue(config["kinematic_only"])

    def test_asset_category_is_separate_from_observable_evaluation_class(self) -> None:
        self.schedule["objects"]["cup_gt"]["evaluation_class_name"] = "plastic bottle"
        state = initial_states(self.schedule)["cup_gt"]
        self.assertEqual("coffee_cup", state["class_name"])
        self.assertEqual("plastic bottle", state["evaluation_class_name"])

    def test_appear_and_reparent_update_timeline_state(self) -> None:
        state = initial_states(self.schedule)["cup_gt"]
        appeared = apply_state_event(
            state,
            {"frame": 10, "type": "appear", "object_id": "cup_gt", "position": [1, 2, 3]},
        )
        moved = apply_state_event(
            appeared,
            {
                "frame": 20,
                "type": "reparent",
                "object_id": "cup_gt",
                "position": [4, 5, 6],
                "parent_id": "table_2",
            },
        )
        self.assertTrue(appeared["present"])
        self.assertEqual([4.0, 5.0, 6.0], moved["center"])
        self.assertEqual("table_2", moved["parent_id"])

    def test_relative_surface_placement_preserves_child_root_offset(self) -> None:
        position = resolve_surface_position(
            parent_bbox_min=[0.0, 0.0, 0.0],
            parent_bbox_max=[2.0, 1.0, 0.8],
            child_bbox_min=[-0.1, -0.2, -100.1],
            child_bbox_max=[0.1, 0.2, -99.7],
            child_root_position=[0.0, 0.0, -100.0],
            placement={
                "surface_uv": [0.25, 0.75],
                "edge_margin_m": 0.1,
                "clearance_m": 0.02,
            },
        )
        self.assertAlmostEqual(0.60, position[0])
        self.assertAlmostEqual(0.60, position[1])
        self.assertAlmostEqual(0.92, position[2])

    def test_relative_surface_placement_support_height_offset(self) -> None:
        position = resolve_surface_position(
            parent_bbox_min=[0.0, 0.0, 0.0],
            parent_bbox_max=[2.0, 1.0, 0.8],
            child_bbox_min=[-0.1, -0.2, -100.1],
            child_bbox_max=[0.1, 0.2, -99.7],
            child_root_position=[0.0, 0.0, -100.0],
            placement={
                "surface_uv": [0.25, 0.75],
                "edge_margin_m": 0.1,
                "clearance_m": 0.02,
                "support_height_offset_m": -0.2,
            },
        )
        self.assertAlmostEqual(0.72, position[2])

    def test_resting_orientation_uses_measured_mesh_extents(self) -> None:
        candidates = [
            {
                "name": "identity",
                "orientation_xyzw": [0.0, 0.0, 0.0, 1.0],
                "bbox_extent": [0.20, 0.02, 0.28],
            },
            {
                "name": "x+90",
                "orientation_xyzw": [0.707, 0.0, 0.0, 0.707],
                "bbox_extent": [0.20, 0.28, 0.02],
            },
        ]
        notebook = select_resting_orientation(class_name="notebook", candidates=candidates)
        bottle = select_resting_orientation(class_name="water_bottle", candidates=candidates)
        self.assertEqual("x+90", notebook["name"])
        self.assertEqual("flat", notebook["orientation_mode"])
        self.assertEqual("identity", bottle["name"])
        self.assertEqual("upright", bottle["orientation_mode"])
        self.assertEqual("upright", resting_orientation_mode("bottle_of_water"))
        self.assertEqual("upright", resting_orientation_mode("teacup"))
        self.assertEqual("configured", resting_orientation_mode("toy"))

    def test_schedule_accepts_parent_relative_initial_placement(self) -> None:
        payload = {
            "objects": {
                "cup_gt": {
                    "category": "coffee_cup",
                    "model": "ckkwmj",
                    "initial": {
                        "present": True,
                        "surface_placement": {
                            "parent_id": "table_asset_0",
                            "surface_uv": [0.2, 0.8],
                        },
                    },
                }
            },
            "events": [],
        }
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "schedule.json"
            path.write_text(json.dumps(payload), encoding="utf-8")
            schedule = load_dynamic_schedule(path)
        state = initial_states(schedule)["cup_gt"]
        self.assertEqual("table_asset_0", state["parent_id"])
        self.assertEqual("pending_surface_placement", state["position_source"])

    def test_experiment_config_inheritance_merges_nested_sections(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            (root / "base.yaml").write_text(
                "simulation:\n  scene: base\n  seed: 7\nsensor:\n  width: 640\n",
                encoding="utf-8",
            )
            (root / "child.yaml").write_text(
                "extends: base.yaml\nsimulation:\n  scene: child\nsensor:\n  height: 360\n",
                encoding="utf-8",
            )
            config = load_experiment_config(root / "child.yaml")
        self.assertEqual("child", config["simulation"]["scene"])
        self.assertEqual(7, config["simulation"]["seed"])
        self.assertEqual({"width": 640, "height": 360}, config["sensor"])

    def test_multiscene_fine_benchmarks_match_coarse_gt_scale(self) -> None:
        project_root = Path(__file__).resolve().parents[1]
        cases = {
            "restaurant_brunch": {
                "schedule": "restaurant_brunch_fine_objects.json",
                "config": "restaurant_brunch_full_pipeline.yaml",
                "expected_count": 32,
                "expected_per_class": 8,
                "expected_parent_count": 17,
                "expected_inspection_classes": {"table"},
            },
            "grocery_store_cafe": {
                "schedule": "grocery_store_cafe_fine_objects.json",
                "config": "grocery_store_cafe_full_pipeline.yaml",
                "expected_count": 24,
                "expected_per_class": 6,
                "expected_parent_count": 9,
                "expected_inspection_classes": {"table", "service counter"},
            },
        }
        expected_categories = {"water_bottle", "notebook", "coffee_cup", "pen"}

        for scene, case in cases.items():
            with self.subTest(scene=scene):
                schedule_path = project_root / "configs" / "simulation" / case["schedule"]
                schedule = load_dynamic_schedule(schedule_path)
                states = initial_states(schedule)
                categories = Counter(
                    str(spec["category"]) for spec in schedule["objects"].values()
                )
                parent_ids = {
                    str(state["parent_id"])
                    for state in states.values()
                    if state["parent_id"] is not None
                }
                surface_uv_by_parent: dict[str, list[tuple[float, float]]] = {}
                for spec in schedule["objects"].values():
                    placement = spec["initial"]["surface_placement"]
                    parent_id = str(placement["parent_id"])
                    surface_uv_by_parent.setdefault(parent_id, []).append(
                        tuple(float(value) for value in placement["surface_uv"])
                    )

                self.assertEqual(case["expected_count"], len(states))
                self.assertEqual(case["expected_count"], len(set(states)))
                self.assertEqual(expected_categories, set(categories))
                self.assertTrue(
                    all(
                        count == case["expected_per_class"]
                        for count in categories.values()
                    )
                )
                self.assertEqual(case["expected_parent_count"], len(parent_ids))
                self.assertTrue(all(state["present"] for state in states.values()))
                self.assertTrue(
                    all(
                        len(uvs) == len(set(uvs))
                        for uvs in surface_uv_by_parent.values()
                    )
                )

                config = load_experiment_config(
                    project_root / "configs" / "simulation" / case["config"]
                )
                raw_target_classes = config["inspection"]["target_fixture_classes"]
                if isinstance(raw_target_classes, str):
                    target_classes = {
                        value.strip()
                        for value in raw_target_classes.split(",")
                        if value.strip()
                    }
                else:
                    target_classes = {
                        str(value).strip()
                        for value in raw_target_classes
                        if str(value).strip()
                    }
                self.assertEqual(
                    case["expected_inspection_classes"],
                    target_classes,
                )
                self.assertEqual(
                    str(schedule_path.relative_to(project_root)),
                    config["evaluation"]["dynamic_object_schedule"],
                )

    def test_frozen_household_fine_schedules_have_paper_scale_and_unique_placements(
        self,
    ) -> None:
        project_root = Path(__file__).resolve().parents[1]
        cases = {
            "hotel_suite_large": {
                "schedule": "hotel_suite_large_fine_objects_on_beds.json",
                "config": "hotel_suite_large_full_pipeline.yaml",
                "expected_count": 12,
                "expected_parent_count": 3,
                "expected_categories": {
                    "notebook",
                    "teacup",
                    "water_bottle",
                    "pen",
                },
            },
            "Benevolence_1_int": {
                "schedule": "benevolence_1_int_fine_objects.json",
                "config": "benevolence_1_int_full_pipeline.yaml",
                "expected_count": 12,
                "expected_parent_count": 4,
                "expected_categories": {
                    "box_of_tissues",
                    "notebook",
                    "teacup",
                    "pen",
                },
            },
            "gates_bedroom": {
                "schedule": "gates_bedroom_fine_objects.json",
                "config": "gates_bedroom_full_pipeline.yaml",
                "expected_count": 10,
                "expected_parent_count": 4,
                "expected_categories": {
                    "box_of_tissues",
                    "notebook",
                    "teacup",
                    "pen",
                },
            },
        }
        for scene, case in cases.items():
            with self.subTest(scene=scene):
                schedule_path = (
                    project_root
                    / "configs"
                    / "simulation"
                    / case["schedule"]
                )
                schedule = load_dynamic_schedule(schedule_path)
                states = initial_states(schedule)
                categories = {
                    str(spec["category"])
                    for spec in schedule["objects"].values()
                }
                parent_ids = {
                    str(state["parent_id"])
                    for state in states.values()
                    if state["parent_id"] is not None
                }
                placements = [
                    (
                        str(spec["initial"]["surface_placement"]["parent_id"]),
                        tuple(
                            float(value)
                            for value in spec["initial"]["surface_placement"][
                                "surface_uv"
                            ]
                        ),
                    )
                    for spec in schedule["objects"].values()
                ]
                self.assertEqual(case["expected_count"], len(states))
                self.assertEqual(case["expected_parent_count"], len(parent_ids))
                self.assertEqual(case["expected_categories"], categories)
                self.assertEqual(len(placements), len(set(placements)))
                self.assertTrue(schedule.get("fixed_base"))
                self.assertTrue(all(state["present"] for state in states.values()))
                if scene == "hotel_suite_large":
                    water_states = [
                        state
                        for state in states.values()
                        if state["class_name"] == "water_bottle"
                    ]
                    self.assertEqual(3, len(water_states))
                    self.assertEqual(
                        {"plastic bottle"},
                        {
                            state["evaluation_class_name"]
                            for state in water_states
                        },
                    )

                config = load_experiment_config(
                    project_root
                    / "configs"
                    / "simulation"
                    / case["config"]
                )
                self.assertEqual(
                    str(schedule_path.relative_to(project_root)),
                    config["evaluation"]["dynamic_object_schedule"],
                )


if __name__ == "__main__":
    unittest.main()
