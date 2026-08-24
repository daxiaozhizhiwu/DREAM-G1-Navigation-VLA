from __future__ import annotations

import json
import pickle
import tempfile
import unittest
from pathlib import Path

import numpy as np

from dream.scene_graph.graph_store import save_build_summary, save_scene_graph, save_scene_objects
from dream.scene_graph.online_fixture_reconciliation import (
    FINE_SUPPORT_ENVELOPE_SOURCE,
    OnlineFixtureReconciliationConfig,
    consolidate_duplicate_online_fixtures,
    reconcile_online_fixture_outputs,
    validate_fine_support_envelope,
)
from dream.scene_graph.schema import DreamSceneGraph, DreamSceneGraphNode, DreamSceneObject


ROOT = Path(__file__).resolve().parents[1]


def _object(
    object_id: str,
    class_name: str,
    bbox_min: list[float],
    bbox_max: list[float],
    *,
    feature: list[float] | None = None,
    obs_id: int = 1,
) -> DreamSceneObject:
    minimum = np.asarray(bbox_min, dtype=np.float32)
    maximum = np.asarray(bbox_max, dtype=np.float32)
    center = (minimum + maximum) * 0.5
    points = np.stack([minimum, center, maximum], axis=0)
    return DreamSceneObject(
        object_id=object_id,
        class_name=class_name,
        points=points,
        bbox_min=minimum,
        bbox_max=maximum,
        center=center,
        point_indices=np.asarray([obs_id * 10 + value for value in range(3)]),
        colors=np.asarray(
            [[obs_id, 0, 0], [0, obs_id, 0], [0, 0, obs_id]],
            dtype=np.uint8,
        ),
        feature_mean=np.asarray(feature or [1.0, 0.0], dtype=np.float32),
        confidence=0.8,
        semantic_score_max=0.7,
        semantic_score_mean=0.6,
        source_obs_ids=[obs_id],
    )


def _batch_graph(objects: list[DreamSceneObject]) -> DreamSceneGraph:
    graph = DreamSceneGraph(graph_id="batch_graph", obs_watermark=20)
    graph.ensure_root(floor_height=0.0)
    for obj in objects:
        graph.add_node(DreamSceneGraphNode.from_object(obj))
        graph.attach_child(
            obj.object_id,
            "floor_0",
            "on",
            0.8,
            {"source": "batch_relation"},
        )
    return graph


class OnlineFixtureReconciliationTest(unittest.TestCase):
    def test_opt_in_duplicate_online_track_consolidation_uses_geometry_and_history(self) -> None:
        nodes = [
            {
                "object_id": "table_10",
                "class_name": "table",
                "center": [0.0, 0.0, 0.4],
                "bbox_min": [-0.6, -0.5, 0.0],
                "bbox_max": [0.6, 0.5, 0.8],
                "source_obs_ids": [1, 2, 3, 4],
                "num_points": 100,
                "confidence": 0.8,
            },
            {
                "object_id": "table_16",
                "class_name": "table",
                "center": [0.4, 0.0, 0.4],
                "bbox_min": [-0.2, -0.5, 0.0],
                "bbox_max": [1.0, 0.5, 0.8],
                "source_obs_ids": [2, 3, 4, 5],
                "num_points": 80,
                "confidence": 0.7,
            },
            {
                "object_id": "table_distinct",
                "class_name": "table",
                "center": [3.0, 0.0, 0.4],
                "bbox_min": [2.5, -0.5, 0.0],
                "bbox_max": [3.5, 0.5, 0.8],
                "source_obs_ids": [10, 11],
                "num_points": 60,
                "confidence": 0.9,
            },
        ]
        consolidated, audit = consolidate_duplicate_online_fixtures(
            nodes,
            OnlineFixtureReconciliationConfig(
                merge_duplicate_online_fixtures=True,
            ),
        )
        self.assertEqual(2, len(consolidated))
        by_id = {item["object_id"]: item for item in consolidated}
        self.assertEqual(
            ["table_10", "table_16"],
            by_id["table_10"]["online_duplicate_consolidation"][
                "merged_object_ids"
            ],
        )
        self.assertEqual([1, 2, 3, 4, 5], by_id["table_10"]["source_obs_ids"])
        np.testing.assert_allclose(
            [-0.6, -0.5, 0.0],
            by_id["table_10"]["bbox_min"],
        )
        np.testing.assert_allclose(
            [1.0, 0.5, 0.8],
            by_id["table_10"]["bbox_max"],
        )
        self.assertTrue(audit)

    def test_adjacent_bed_fragments_merge_but_neighboring_beds_do_not(self) -> None:
        nodes = [
            {
                "object_id": "bed_left_fragment",
                "class_name": "bed",
                "center": [-1.65, -2.50, 0.55],
                "bbox_min": [-2.30, -3.35, 0.0],
                "bbox_max": [-1.00, -1.65, 1.10],
                "source_obs_ids": [10, 11, 12, 13, 14, 15],
                "position_history": [
                    {"frame": 80, "center": [-0.80, -2.50, 0.55]}
                ],
                "num_points": 120,
                "confidence": 0.82,
            },
            {
                "object_id": "bed_right_fragment",
                "class_name": "bed",
                "center": [-0.05, -2.50, 0.55],
                "bbox_min": [-0.55, -3.35, 0.0],
                "bbox_max": [0.45, -1.65, 1.10],
                "source_obs_ids": [15, 16, 17, 18, 19, 20],
                "position_history": [
                    {"frame": 84, "center": [-0.20, -2.50, 0.55]}
                ],
                "num_points": 90,
                "confidence": 0.78,
            },
            {
                "object_id": "neighboring_bed",
                "class_name": "bed",
                "center": [-1.75, -0.45, 0.55],
                "bbox_min": [-2.30, -1.25, 0.0],
                "bbox_max": [-1.20, 0.35, 1.10],
                "source_obs_ids": [14, 15, 21, 22],
                "position_history": [
                    {"frame": 88, "center": [-1.75, -0.45, 0.55]}
                ],
                "num_points": 110,
                "confidence": 0.84,
            },
        ]
        consolidated, audit = consolidate_duplicate_online_fixtures(
            nodes,
            OnlineFixtureReconciliationConfig(
                merge_duplicate_online_fixtures=True,
            ),
        )
        self.assertEqual(2, len(consolidated))
        merged = next(
            item
            for item in consolidated
            if "online_duplicate_consolidation" in item
        )
        self.assertEqual(
            ["bed_left_fragment", "bed_right_fragment"],
            merged["online_duplicate_consolidation"]["merged_object_ids"],
        )
        pairwise = next(
            item["pairwise_decisions"]
            for item in audit
            if "pairwise_decisions" in item
        )
        fragment_pair = next(
            item
            for item in pairwise
            if {
                item["first_object_id"],
                item["second_object_id"],
            }
            == {"bed_left_fragment", "bed_right_fragment"}
        )
        neighbor_pair = next(
            item
            for item in pairwise
            if {
                item["first_object_id"],
                item["second_object_id"],
            }
            == {"bed_left_fragment", "neighboring_bed"}
        )
        self.assertTrue(fragment_pair["fragment_duplicate_eligible"])
        self.assertFalse(neighbor_pair["fragment_duplicate_eligible"])
        self.assertGreater(
            neighbor_pair["position_history_min_distance_m"],
            0.75,
        )

    def test_online_fixture_ids_replace_fragments_and_four_outputs_agree(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            mapping_dir = root / "02_mapping"
            scene_graph_dir = root / "03_scene_graph"
            mapping_dir.mkdir()
            scene_graph_dir.mkdir()

            batch_objects = [
                _object(
                    "bed_fragment_1",
                    "bed",
                    [0.0, 0.0, 0.0],
                    [0.9, 1.0, 0.8],
                    feature=[1.0, 0.0],
                    obs_id=11,
                ),
                _object(
                    "bed_fragment_2",
                    "bed",
                    [1.1, 0.0, 0.0],
                    [2.0, 1.0, 0.8],
                    feature=[0.0, 1.0],
                    obs_id=12,
                ),
                _object(
                    "door_1",
                    "door",
                    [4.0, 0.0, 0.0],
                    [4.2, 1.0, 2.0],
                    obs_id=13,
                ),
                _object(
                    "television_1",
                    "television",
                    [5.0, 0.0, 0.8],
                    [5.8, 0.2, 1.4],
                    obs_id=14,
                ),
            ]
            save_scene_objects(scene_graph_dir, batch_objects)
            save_scene_graph(scene_graph_dir, _batch_graph(batch_objects))
            save_build_summary(
                scene_graph_dir,
                {
                    "object_count": len(batch_objects),
                    "node_count": len(batch_objects) + 1,
                    "edge_count": len(batch_objects),
                    "paths": {},
                },
            )

            online_graph = {
                "schema_version": "dream/online_fixture_scene_graph/v1",
                "frame": 200,
                "nodes": {
                    "floor_0": {"class_name": "floor"},
                    "bed_42": {
                        "object_id": "bed_42",
                        "class_name": "bed",
                        "center": [1.0, 0.5, 0.4],
                        "bbox_min": [-0.1, -0.1, 0.0],
                        "bbox_max": [2.1, 1.1, 0.9],
                        "association_bbox_min": [-0.2, -0.2, -0.05],
                        "association_bbox_max": [2.2, 1.2, 0.95],
                        "support_surface_z": 0.72,
                        "confidence": 0.93,
                        "online_track_state": "active_confirmation_window",
                        "parent_id": "floor_0",
                        "parent_relation": "on",
                        "source": "online_semantic_fixture_proposal",
                    },
                    "nightstand_9": {
                        "object_id": "nightstand_9",
                        "class_name": "nightstand",
                        "center": [8.0, 1.0, 0.3],
                        "bbox_min": [7.7, 0.7, 0.0],
                        "bbox_max": [8.3, 1.3, 0.6],
                        "support_surface_z": 0.58,
                        "confidence": 0.88,
                        "online_track_state": "confirmed",
                        "parent_id": "floor_0",
                        "parent_relation": "on",
                    },
                    "shelf_history": {
                        "object_id": "shelf_history",
                        "class_name": "shelf",
                        "center": [9.0, 1.0, 0.5],
                        "bbox_min": [8.5, 0.8, 0.0],
                        "bbox_max": [9.5, 1.2, 1.0],
                        "online_track_state": "persistent_history",
                        "source": "online_semantic_fixture_history",
                    },
                    "desk_abandoned": {
                        "object_id": "desk_abandoned",
                        "class_name": "desk",
                        "center": [10.0, 1.0, 0.5],
                        "bbox_min": [9.5, 0.5, 0.0],
                        "bbox_max": [10.5, 1.5, 1.0],
                        "online_track_state": "active_confirmation_window",
                    },
                    "stand_abandoned": {
                        "object_id": "stand_abandoned",
                        "class_name": "stand",
                        "center": [11.0, 1.0, 0.5],
                        "bbox_min": [10.5, 0.5, 0.0],
                        "bbox_max": [11.5, 1.5, 1.0],
                        "online_track_state": "confirmed",
                        "state": "abandoned",
                    },
                    "desk_rejected": {
                        "object_id": "desk_rejected",
                        "class_name": "desk",
                        "center": [12.0, 1.0, 0.5],
                        "bbox_min": [11.5, 0.5, 0.0],
                        "bbox_max": [12.5, 1.5, 1.0],
                        "online_track_state": "confirmed",
                        "state": "rejected",
                    },
                    "shelf_explicit_semantic_rejection": {
                        "object_id": "shelf_explicit_semantic_rejection",
                        "class_name": "shelf",
                        "center": [13.0, 1.0, 0.5],
                        "bbox_min": [12.5, 0.5, 0.0],
                        "bbox_max": [13.5, 1.5, 1.0],
                        "online_track_state": "confirmed",
                    },
                },
                "edges": [],
                "ground_truth_used": False,
            }
            online_path = mapping_dir / "fixture_scene_graph_latest.json"
            online_path.write_text(json.dumps(online_graph), encoding="utf-8")
            (mapping_dir / "run_summary.json").write_text(
                json.dumps({"abandoned_fixture_ids": ["desk_abandoned"]}),
                encoding="utf-8",
            )

            result = reconcile_online_fixture_outputs(
                scene_graph_dir=scene_graph_dir,
                online_fixture_graph_path=online_path,
                fixture_classes="bed,desk,nightstand,shelf,stand",
                semantic_rejection_ids={"shelf_explicit_semantic_rejection"},
                config=OnlineFixtureReconciliationConfig(
                    max_center_distance_m=1.0,
                    min_footprint_overlap_ratio=0.05,
                ),
            )

            with (scene_graph_dir / "scene_objects.pkl").open("rb") as handle:
                objects_pkl = pickle.load(handle)
            with (scene_graph_dir / "scene_graph.pkl").open("rb") as handle:
                graph_pkl = pickle.load(handle)
            objects_json = json.loads(
                (scene_graph_dir / "scene_objects.json").read_text(encoding="utf-8")
            )
            graph_json = json.loads(
                (scene_graph_dir / "scene_graph.json").read_text(encoding="utf-8")
            )

            expected_objects = {
                "bed_42",
                "desk_abandoned",
                "nightstand_9",
                "shelf_history",
                "stand_abandoned",
                "door_1",
                "television_1",
            }
            pkl_object_ids = {obj.object_id for obj in objects_pkl}
            json_object_ids = {obj["object_id"] for obj in objects_json["objects"]}
            self.assertEqual(expected_objects, pkl_object_ids)
            self.assertEqual(expected_objects, json_object_ids)
            self.assertEqual(expected_objects | {"floor_0"}, set(graph_pkl.nodes))
            self.assertEqual(expected_objects | {"floor_0"}, set(graph_json["nodes"]))
            self.assertNotIn("bed_fragment_1", graph_pkl.nodes)
            self.assertNotIn("bed_fragment_2", graph_pkl.nodes)

            by_id = {obj.object_id: obj for obj in objects_pkl}
            canonical_bed = by_id["bed_42"]
            self.assertEqual(6, canonical_bed.num_points)
            np.testing.assert_allclose(canonical_bed.feature_mean, [0.5, 0.5])
            np.testing.assert_allclose(canonical_bed.bbox_min, [-0.1, -0.1, 0.0])
            np.testing.assert_allclose(canonical_bed.bbox_max, [2.1, 1.1, 0.9])
            np.testing.assert_allclose(canonical_bed.center, [1.0, 0.5, 0.4])
            self.assertAlmostEqual(0.72, canonical_bed.support_surface_z)
            expected_envelope_min = [-0.2, -0.2, -0.05]
            expected_envelope_max = [2.2, 1.2, 0.95]
            object_envelope = canonical_bed.fine_support_envelope
            self.assertEqual(
                FINE_SUPPORT_ENVELOPE_SOURCE,
                object_envelope["source"],
            )
            np.testing.assert_allclose(
                expected_envelope_min,
                object_envelope["bbox_min"],
            )
            np.testing.assert_allclose(
                expected_envelope_max,
                object_envelope["bbox_max"],
            )
            self.assertTrue(object_envelope["validation"]["accepted"])
            self.assertEqual(8, by_id["nightstand_9"].num_points)
            self.assertAlmostEqual(0.58, by_id["nightstand_9"].support_surface_z)

            # Non-fixture batch objects survive without identity drift.
            self.assertEqual(3, by_id["door_1"].num_points)
            self.assertEqual(3, by_id["television_1"].num_points)
            self.assertEqual(expected_objects, set(graph_pkl.nodes["floor_0"].children))
            self.assertEqual(expected_objects, {edge.child_id for edge in graph_pkl.edges})

            # An online capture/fine record can now reuse its parent ID directly.
            fine_record = {"target_id": "bed_42"}
            self.assertIn(fine_record["target_id"], pkl_object_ids)
            self.assertIn(fine_record["target_id"], graph_pkl.nodes)
            self.assertEqual(
                "bed_42",
                graph_json["nodes"][fine_record["target_id"]]["object_id"],
            )
            self.assertAlmostEqual(
                0.72,
                graph_json["nodes"]["bed_42"]["support_surface_z"],
            )
            json_objects_by_id = {
                item["object_id"]: item for item in objects_json["objects"]
            }
            for persisted_envelope in (
                json_objects_by_id["bed_42"]["fine_support_envelope"],
                graph_json["nodes"]["bed_42"]["fine_support_envelope"],
                graph_pkl.nodes["bed_42"].fine_support_envelope,
            ):
                self.assertEqual(
                    FINE_SUPPORT_ENVELOPE_SOURCE,
                    persisted_envelope["source"],
                )
                np.testing.assert_allclose(
                    expected_envelope_max,
                    persisted_envelope["bbox_max"],
                )

            audit = json.loads(
                (scene_graph_dir / "online_fixture_reconciliation.json").read_text(
                    encoding="utf-8"
                )
            )
            self.assertEqual(
                "dream/online_fixture_reconciliation/v2",
                audit["schema_version"],
            )
            excluded = {
                item["object_id"]: item["reason"]
                for item in audit["online"]["excluded_fixture_nodes"]
            }
            self.assertEqual(
                "terminal_online_lifecycle_state",
                excluded["desk_rejected"],
            )
            self.assertEqual(
                "explicit_semantic_rejection_id",
                excluded["shelf_explicit_semantic_rejection"],
            )
            terminal_rejection = next(
                item
                for item in audit["online"]["semantic_rejections"]
                if item["object_id"] == "desk_rejected"
            )
            self.assertEqual("state", terminal_rejection["terminal_state_field"])
            self.assertEqual(
                "rejected",
                terminal_rejection["terminal_state_value"],
            )
            self.assertNotIn("desk_abandoned", excluded)
            self.assertNotIn("stand_abandoned", excluded)
            self.assertNotIn("shelf_history", excluded)
            self.assertEqual(
                [
                    "bed_42",
                    "desk_abandoned",
                    "nightstand_9",
                    "shelf_history",
                    "stand_abandoned",
                ],
                audit["online"]["accepted_fixture_ids"],
            )
            self.assertEqual(
                ["shelf_explicit_semantic_rejection"],
                audit["online"]["explicit_semantic_rejection_ids"],
            )
            self.assertFalse(
                audit["policy"][
                    "inspection_retry_abandonment_is_semantic_rejection"
                ]
            )
            self.assertFalse(audit["policy"]["neighboring_inspection_state_consulted"])
            self.assertFalse(
                audit["policy"]["coarse_bbox_replaced_by_association_bbox"]
            )
            self.assertEqual(
                ["bed_42"],
                audit["online"]["accepted_fine_support_envelope_ids"],
            )
            self.assertTrue(
                audit["online"][
                    "fine_support_envelope_validation_by_fixture_id"
                ]["bed_42"]["accepted"]
            )
            self.assertNotIn("abandoned_fixture_ids", audit["online"])
            self.assertNotIn("rejected_fixtures", audit["online"])
            self.assertEqual(
                ["bed_fragment_1", "bed_fragment_2"],
                audit["matched_batch_object_ids_by_online_id"]["bed_42"],
            )
            self.assertEqual(
                [
                    "desk_abandoned",
                    "nightstand_9",
                    "shelf_history",
                    "stand_abandoned",
                ],
                audit["online"]["unmatched_online_fixture_ids_constructed_from_bbox"],
            )
            self.assertEqual(
                [
                    "bed_42",
                    "desk_abandoned",
                    "nightstand_9",
                    "shelf_history",
                    "stand_abandoned",
                ],
                result["canonical_fixture_ids"],
            )
            self.assertEqual(
                ["bed_42"],
                result["fine_support_envelope_ids"],
            )

            summary = json.loads(
                (scene_graph_dir / "build_summary.json").read_text(encoding="utf-8")
            )
            self.assertEqual(7, summary["object_count"])
            self.assertEqual(8, summary["node_count"])
            self.assertEqual(7, summary["edge_count"])
            self.assertEqual(5, summary["online_fixture_reconciliation"]["canonical_fixture_count"])
            self.assertEqual(
                1,
                summary["online_fixture_reconciliation"][
                    "fine_support_envelope_count"
                ],
            )

    def test_saved_hotel_bed_association_bbox_is_a_bounded_envelope(self) -> None:
        current_min = [
            -2.3003907203674316,
            -2.832833766937256,
            -0.0037058882880955935,
        ]
        current_max = [
            -1.300878882408142,
            -1.1764837503433228,
            1.1513824462890625,
        ]
        association_min = [
            -2.3046367168426514,
            -3.6797733306884766,
            -0.0037058882880955935,
        ]
        association_max = [
            0.29707032442092896,
            -1.1764837503433228,
            1.5732529163360596,
        ]

        validation = validate_fine_support_envelope(
            current_min,
            current_max,
            association_min,
            association_max,
        )

        self.assertTrue(validation["accepted"])
        self.assertEqual(
            "bounded_temporal_association_envelope",
            validation["reason"],
        )
        self.assertAlmostEqual(
            0.29707032442092896,
            validation["envelope_bbox_max"][0],
        )
        self.assertLess(
            validation["horizontal_extent_scale"][0],
            validation["policy"]["max_horizontal_extent_scale"],
        )

    def test_malformed_and_overlarge_association_bboxes_are_rejected(self) -> None:
        current_min = [-2.30, -2.83, 0.0]
        current_max = [-1.30, -1.17, 1.15]
        cases = {
            "malformed": (
                ["not-a-number", -3.0, 0.0],
                [0.2, -1.0, 1.5],
                "invalid_association_bbox",
            ),
            "overlarge": (
                [-20.0, -20.0, -5.0],
                [20.0, 20.0, 5.0],
                "association_bbox_horizontal_expansion_exceeds_limit",
            ),
        }
        for name, (lower, upper, expected_reason) in cases.items():
            with self.subTest(name=name):
                validation = validate_fine_support_envelope(
                    current_min,
                    current_max,
                    lower,
                    upper,
                )
                self.assertFalse(validation["accepted"])
                self.assertEqual(expected_reason, validation["reason"])

    def test_full_runner_enables_reconciliation_once_but_prefix_does_not(self) -> None:
        runner = (ROOT / "tools/run_simulated_world_model_experiment.sh").read_text(
            encoding="utf-8"
        )
        self.assertEqual(1, runner.count("--reconcile-online-fixtures"))
        self.assertIn(
            '--online-fixture-graph "$SIM_MAPPING_DIR/fixture_scene_graph_latest.json"',
            runner,
        )
        self.assertIn('--online-fixture-classes "$SIM_FIXTURE_CLASSES"', runner)
        prefix_block = runner.split("PREFIX_GRAPH_ARGS=(", 1)[1].split(")", 1)[0]
        self.assertNotIn("reconcile-online", prefix_block)


if __name__ == "__main__":
    unittest.main()
