from __future__ import annotations

import unittest

from dream.scene_graph.fine_graph import (
    parent_support_horizontal_margin_m,
    refresh_global_parent_geometry,
    sanitize_fine_scene_graph,
)
from dream.scene_graph.online_fixture_reconciliation import (
    FINE_SUPPORT_ENVELOPE_SOURCE,
    validate_fine_support_envelope,
)


class FineGraphGeometryReconciliationTest(unittest.TestCase):
    @staticmethod
    def local_node(
        node_id: str,
        center: list[float],
        *,
        parent_id: str = "bed_2",
        class_name: str = "plastic bottle",
    ) -> dict[str, object]:
        return {
            "node_id": node_id,
            "object_id": node_id.rsplit("::", 1)[-1],
            "class_name": class_name,
            "parent_id": parent_id,
            "parent_relation": "on",
            "center": center,
            "source": "local_fine_grained_image",
            "evidence": {
                "projection": {
                    "method": "depth_sam2_mask_median_backprojection",
                },
                "attributes": {
                    "proposal_group": "inventory_confirmed",
                },
            },
        }

    @staticmethod
    def bed(
        bbox_min: list[float],
        bbox_max: list[float],
    ) -> dict[str, object]:
        return {
            "class_name": "bed",
            "bbox_min": bbox_min,
            "bbox_max": bbox_max,
            "support_surface_z": 0.50134,
            "children": [],
        }

    @staticmethod
    def add_fine_support_envelope(
        parent: dict[str, object],
        bbox_min: list[float],
        bbox_max: list[float],
    ) -> dict[str, object]:
        validation = validate_fine_support_envelope(
            parent["bbox_min"],
            parent["bbox_max"],
            bbox_min,
            bbox_max,
        )
        parent["fine_support_envelope"] = {
            "schema_version": "dream/fine_support_envelope/v1",
            "bbox_min": bbox_min,
            "bbox_max": bbox_max,
            "source": FINE_SUPPORT_ENVELOPE_SOURCE,
            "validation": validation,
            "ground_truth_used": False,
        }
        return parent

    def test_sanitizer_uses_same_bed_margin_as_initial_merge(self) -> None:
        node_id = "bed_1::local::capture_64::coffee_cup_1"
        bed = self.bed(
            [-2.302803, -1.060379, 0.085934],
            [-0.974256, 0.499444, 1.485987],
        )
        cup = self.local_node(
            node_id,
            [-0.708888, -0.370510, 0.560455],
            parent_id="bed_1",
            class_name="coffee cup",
        )
        graph = {
            "nodes": {"bed_1": bed, node_id: cup},
            "edges": [
                {"child_id": node_id, "parent_id": "bed_1", "relation": "on"}
            ],
        }

        cleaned, report = sanitize_fine_scene_graph(graph)

        self.assertAlmostEqual(0.35, parent_support_horizontal_margin_m(bed))
        self.assertIn(node_id, cleaned["nodes"])
        self.assertEqual(0, report["dropped_count"])

    def test_notebook_headboard_projection_is_above_physical_support_limit(
        self,
    ) -> None:
        false_id = "bed_2::local::capture::notebook_headboard"
        true_id = "bed_2::local::capture::notebook_surface"
        bed = self.bed(
            [-2.300391, -3.307136, 0.022842],
            [-1.227561, -1.295259, 1.139443],
        )
        bed["support_surface_z"] = 0.568618
        graph = {
            "nodes": {
                "bed_2": bed,
                # Saved-run headboard mask median: 0.312 m above the observed
                # mattress despite being labelled as a notebook.
                false_id: self.local_node(
                    false_id,
                    [-2.320497, -2.165648, 0.880297],
                    class_name="notebook",
                ),
                true_id: self.local_node(
                    true_id,
                    [-1.691673, -2.318126, 0.547115],
                    class_name="notebook",
                ),
            },
            "edges": [
                {"child_id": false_id, "parent_id": "bed_2", "relation": "on"},
                {"child_id": true_id, "parent_id": "bed_2", "relation": "on"},
            ],
        }

        cleaned, report = sanitize_fine_scene_graph(graph)

        self.assertNotIn(false_id, cleaned["nodes"])
        self.assertIn(true_id, cleaned["nodes"])
        self.assertEqual(1, report["dropped_count"])
        self.assertEqual(
            "object_center_above_class_support_limit",
            report["dropped"][0]["support_check"]["reason"],
        )
        support_check = report["dropped"][0]["support_check"]
        self.assertAlmostEqual(
            0.311679,
            support_check["vertical_delta_from_support_m"],
            places=5,
        )
        self.assertEqual(
            0.25,
            support_check["object_max_center_above_support_m"],
        )

    def test_pen_on_high_fixture_detail_is_above_physical_support_limit(
        self,
    ) -> None:
        true_id = "bed_1::local::capture::pen_surface"
        false_id = "bed_1::local::capture::pen_lamp_detail"
        bed = self.bed(
            [-2.304170, -1.082001, 0.078549],
            [-0.466602, 0.765928, 1.143810],
        )
        graph = {
            "nodes": {
                "bed_1": bed,
                true_id: self.local_node(
                    true_id,
                    [-1.542843, -0.246737, 0.502441],
                    parent_id="bed_1",
                    class_name="pen",
                ),
                false_id: self.local_node(
                    false_id,
                    [-2.102470, 0.611103, 1.012019],
                    parent_id="bed_1",
                    class_name="pen",
                ),
            },
            "edges": [
                {"child_id": true_id, "parent_id": "bed_1", "relation": "on"},
                {"child_id": false_id, "parent_id": "bed_1", "relation": "on"},
            ],
        }

        cleaned, report = sanitize_fine_scene_graph(graph)

        self.assertIn(true_id, cleaned["nodes"])
        self.assertNotIn(false_id, cleaned["nodes"])
        self.assertEqual(1, report["dropped_count"])
        support_check = report["dropped"][0]["support_check"]
        self.assertEqual(
            "object_center_above_class_support_limit",
            support_check["reason"],
        )
        self.assertEqual(
            0.20,
            support_check["object_max_center_above_support_m"],
        )

    def test_pending_verified_object_recovers_after_parent_bbox_matures(self) -> None:
        node_id = "bed_2::local::capture_122::plastic_bottle_1"
        bottle = self.local_node(
            node_id,
            [-0.694630, -2.574261, 0.642363],
        )
        pending = {
            "schema_version": "dream/pending_fine_geometry/v1",
            "node_id": node_id,
            "parent_id": "bed_2",
            "state": "awaiting_parent_geometry_update",
            "reevaluation_count": 0,
            "node": bottle,
            "edge": {
                "child_id": node_id,
                "parent_id": "bed_2",
                "relation": "on",
                "confidence": 0.87,
            },
        }
        early_graph = {
            "nodes": {
                "bed_2": self.bed(
                    [-2.302916, -3.478090, 0.340675],
                    [-1.239015, -1.228748, 1.396033],
                )
            },
            "edges": [],
            "pending_fine_objects": [pending],
        }

        still_early, early_report = sanitize_fine_scene_graph(early_graph)
        self.assertNotIn(node_id, still_early["nodes"])
        self.assertEqual(1, len(still_early["pending_fine_objects"]))
        self.assertEqual(
            "outside_parent_support_volume",
            early_report["pending_geometry"]["remaining"][0]["support_check"]["reason"],
        )

        mature_graph = {
            **still_early,
            "nodes": {
                "bed_2": self.bed(
                    [-2.305945, -3.785449, -0.003748],
                    [0.297559, -1.242643, 1.456591],
                )
            },
        }
        recovered, final_report = sanitize_fine_scene_graph(mature_graph)

        self.assertIn(node_id, recovered["nodes"])
        self.assertEqual([], recovered["pending_fine_objects"])
        self.assertEqual(1, final_report["pending_geometry"]["recovered_count"])
        self.assertEqual(
            "recovered_after_parent_geometry_update",
            recovered["nodes"][node_id]["evidence"]["geometry_reevaluation"]["state"],
        )
        self.assertTrue(
            any(edge.get("child_id") == node_id for edge in recovered["edges"])
        )
        self.assertIn(node_id, recovered["nodes"]["bed_2"]["children"])

    def test_finalized_coarse_geometry_is_explicitly_used_for_pending_recheck(
        self,
    ) -> None:
        node_id = "bed_2::local::capture_122::plastic_bottle_1"
        bottle = self.local_node(
            node_id,
            [-0.694630, -2.574261, 0.642363],
        )
        fine_graph = {
            "nodes": {
                "bed_2": self.bed(
                    [-2.302916, -3.478090, 0.340675],
                    [-1.239015, -1.228748, 1.396033],
                )
            },
            "edges": [],
            "pending_fine_objects": [
                {
                    "node_id": node_id,
                    "parent_id": "bed_2",
                    "node": bottle,
                    "edge": {
                        "child_id": node_id,
                        "parent_id": "bed_2",
                        "relation": "on",
                    },
                }
            ],
        }
        finalized_coarse = {
            "nodes": {
                "bed_2": self.bed(
                    [-2.305945, -3.785449, -0.003748],
                    [0.297559, -1.242643, 1.456591],
                )
            }
        }

        refreshed, refresh_report = refresh_global_parent_geometry(
            fine_graph,
            finalized_coarse,
        )
        cleaned, sanitization = sanitize_fine_scene_graph(refreshed)

        self.assertEqual(1, refresh_report["updated_parent_count"])
        self.assertEqual(
            [0.297559, -1.242643, 1.456591],
            refreshed["nodes"]["bed_2"]["bbox_max"],
        )
        self.assertIn(node_id, cleaned["nodes"])
        self.assertEqual(1, sanitization["pending_geometry"]["recovered_count"])

    def test_pending_object_cannot_be_stolen_from_neighboring_support(self) -> None:
        node_id = "bed_2::local::capture_122::plastic_bottle_1"
        bottle = self.local_node(
            node_id,
            [-0.694630, -2.574261, 0.642363],
        )
        graph = {
            "nodes": {
                # The point is only in bed_2's expanded margin.
                "bed_2": self.bed(
                    [-2.30, -3.50, 0.0],
                    [-0.90, -1.20, 1.40],
                ),
                # But it lies strictly inside this other mapped support.
                "nightstand_9": {
                    "class_name": "nightstand",
                    "bbox_min": [-0.80, -2.80, 0.0],
                    "bbox_max": [-0.50, -2.30, 0.80],
                    "support_surface_z": 0.50,
                    "children": [],
                },
            },
            "edges": [],
            "pending_fine_objects": [
                {
                    "node_id": node_id,
                    "parent_id": "bed_2",
                    "node": bottle,
                    "edge": {
                        "child_id": node_id,
                        "parent_id": "bed_2",
                        "relation": "on",
                    },
                }
            ],
        }

        cleaned, report = sanitize_fine_scene_graph(graph)

        self.assertNotIn(node_id, cleaned["nodes"])
        self.assertEqual(
            "blocked_by_competing_global_support",
            cleaned["pending_fine_objects"][0]["state"],
        )
        support_check = report["pending_geometry"]["remaining"][0]["support_check"]
        self.assertEqual("better_matching_global_support", support_check["reason"])
        self.assertEqual(
            "nightstand_9",
            support_check["competing_global_support"]["parent_id"],
        )

    def test_geometry_drop_keeps_explanatory_audit(self) -> None:
        node_id = "bed_2::local::capture::false_object"
        graph = {
            "nodes": {
                "bed_2": self.bed([-2.0, -3.0, 0.0], [-1.0, -1.0, 1.0]),
                node_id: self.local_node(node_id, [2.0, 2.0, 0.6]),
            },
            "edges": [
                {"child_id": node_id, "parent_id": "bed_2", "relation": "on"}
            ],
        }

        _cleaned, report = sanitize_fine_scene_graph(graph)

        self.assertEqual(1, report["dropped_count"])
        support_check = report["dropped"][0]["support_check"]
        self.assertEqual("outside_parent_support_volume", support_check["reason"])
        self.assertAlmostEqual(0.35, support_check["horizontal_margin_m"])

    def test_saved_hotel_bottle_uses_bounded_temporal_support_envelope(
        self,
    ) -> None:
        node_id = "bed_1::local::online_capture_000081_bed_1::drink_bottle_1"
        bed = self.add_fine_support_envelope(
            self.bed(
                [
                    -2.3003907203674316,
                    -2.832833766937256,
                    -0.0037058882880955935,
                ],
                [
                    -1.300878882408142,
                    -1.1764837503433228,
                    1.1513824462890625,
                ],
            ),
            [
                -2.3046367168426514,
                -3.6797733306884766,
                -0.0037058882880955935,
            ],
            [
                0.29707032442092896,
                -1.1764837503433228,
                1.5732529163360596,
            ],
        )
        bottle = self.local_node(
            node_id,
            [-0.7001650333404541, -2.5248019695281982, 0.6338474154472351],
            parent_id="bed_1",
            class_name="drink bottle",
        )
        graph = {
            "nodes": {"bed_1": bed, node_id: bottle},
            "edges": [
                {"child_id": node_id, "parent_id": "bed_1", "relation": "on"}
            ],
        }

        cleaned, report = sanitize_fine_scene_graph(graph)

        self.assertIn(node_id, cleaned["nodes"])
        self.assertEqual(0, report["dropped_count"])
        self.assertEqual(
            [-1.300878882408142, -1.1764837503433228, 1.1513824462890625],
            cleaned["nodes"]["bed_1"]["bbox_max"],
        )

        # Force the same pure support check through pending reevaluation so its
        # complete geometry-source audit is externally visible.
        pending_graph = {
            "nodes": {"bed_1": bed},
            "edges": [],
            "pending_fine_objects": [
                {
                    "node_id": node_id,
                    "parent_id": "bed_1",
                    "node": bottle,
                }
            ],
        }
        recovered, pending_report = sanitize_fine_scene_graph(pending_graph)
        self.assertIn(node_id, recovered["nodes"])
        support_audit = pending_report["pending_geometry"]["recovered"][0][
            "support_check"
        ]
        self.assertFalse(support_audit["strict_inside_xy"])
        self.assertFalse(support_audit["inside_current_margin_xy"])
        self.assertTrue(support_audit["inside_fine_support_envelope_xy"])
        self.assertEqual(
            "fine_support_envelope",
            support_audit["allowed_geometry_source"],
        )
        self.assertTrue(support_audit["fine_support_envelope"]["accepted"])

    def test_final_refresh_carries_envelope_without_widening_coarse_bbox(
        self,
    ) -> None:
        node_id = "bed_1::local::online_capture_000081_bed_1::drink_bottle_1"
        current_min = [-2.300391, -2.832834, -0.003706]
        current_max = [-1.300879, -1.176484, 1.151382]
        envelope_min = [-2.304637, -3.679773, -0.003706]
        envelope_max = [0.297070, -1.176484, 1.573253]
        bottle = self.local_node(
            node_id,
            [-0.700165, -2.524802, 0.633847],
            parent_id="bed_1",
            class_name="drink bottle",
        )
        fine_graph = {
            "nodes": {"bed_1": self.bed(current_min, current_max)},
            "edges": [],
            "pending_fine_objects": [
                {
                    "node_id": node_id,
                    "parent_id": "bed_1",
                    "node": bottle,
                }
            ],
        }
        finalized_parent = self.add_fine_support_envelope(
            self.bed(current_min, current_max),
            envelope_min,
            envelope_max,
        )

        refreshed, refresh_report = refresh_global_parent_geometry(
            fine_graph,
            {"nodes": {"bed_1": finalized_parent}},
        )
        cleaned, sanitization = sanitize_fine_scene_graph(refreshed)

        self.assertEqual(current_max, refreshed["nodes"]["bed_1"]["bbox_max"])
        self.assertEqual(
            envelope_max,
            refreshed["nodes"]["bed_1"]["fine_support_envelope"]["bbox_max"],
        )
        self.assertEqual(
            envelope_max,
            refresh_report["updated_parents"][0][
                "fine_support_envelope_final"
            ]["bbox_max"],
        )
        self.assertIn(node_id, cleaned["nodes"])
        self.assertEqual(1, sanitization["pending_geometry"]["recovered_count"])

    def test_wide_parent_envelope_cannot_claim_neighbor_bed_object(self) -> None:
        node_id = "bed_1::local::capture::neighbor_bottle"
        requested = self.add_fine_support_envelope(
            self.bed([-2.30, -2.83, 0.0], [-1.30, -1.17, 1.15]),
            [-2.31, -3.68, 0.0],
            [0.29, -1.17, 1.57],
        )
        neighbor = self.bed(
            [-0.90, -2.80, 0.0],
            [-0.50, -2.30, 1.0],
        )
        bottle = self.local_node(
            node_id,
            [-0.70, -2.52, 0.63],
            parent_id="bed_1",
        )
        graph = {
            "nodes": {
                "bed_1": requested,
                "bed_neighbor": neighbor,
                node_id: bottle,
            },
            "edges": [
                {"child_id": node_id, "parent_id": "bed_1", "relation": "on"}
            ],
        }

        cleaned, report = sanitize_fine_scene_graph(graph)

        self.assertNotIn(node_id, cleaned["nodes"])
        support_check = report["dropped"][0]["support_check"]
        self.assertEqual("better_matching_global_support", support_check["reason"])
        self.assertEqual(
            "bed_neighbor",
            support_check["competing_global_support"]["parent_id"],
        )
        self.assertEqual(
            "current_bbox",
            support_check["competing_global_support"]["match_source"],
        )

    def test_competing_support_trusted_envelope_also_blocks_claim(self) -> None:
        node_id = "bed_1::local::capture::ambiguous_bottle"
        requested = self.add_fine_support_envelope(
            self.bed([-2.30, -2.83, 0.0], [-1.30, -1.17, 1.15]),
            [-2.31, -3.68, 0.0],
            [0.29, -1.17, 1.57],
        )
        neighbor = self.add_fine_support_envelope(
            self.bed([-1.00, -2.30, 0.0], [-0.50, -1.80, 1.0]),
            [-1.10, -2.70, 0.0],
            [-0.40, -1.70, 1.2],
        )
        bottle = self.local_node(
            node_id,
            [-0.70, -2.52, 0.63],
            parent_id="bed_1",
        )
        graph = {
            "nodes": {
                "bed_1": requested,
                "bed_neighbor": neighbor,
                node_id: bottle,
            },
            "edges": [
                {"child_id": node_id, "parent_id": "bed_1", "relation": "on"}
            ],
        }

        _cleaned, report = sanitize_fine_scene_graph(graph)

        competing = report["dropped"][0]["support_check"][
            "competing_global_support"
        ]
        self.assertEqual("bed_neighbor", competing["parent_id"])
        self.assertEqual("fine_support_envelope", competing["match_source"])
        self.assertTrue(competing["fine_support_envelope"]["accepted"])

    def test_weaker_neighbor_envelope_cannot_steal_saved_edge_cup(self) -> None:
        node_id = "bed_1::local::online_capture_000131_bed_1::coffee_cup_1"
        requested = self.add_fine_support_envelope(
            self.bed(
                [-2.304208, -1.192622, 0.038882],
                [-0.981836, 0.498388, 1.047142],
            ),
            [-2.304208, -1.393944, -0.003847],
            [-0.119788, 0.916263, 1.549600],
        )
        neighbor = self.add_fine_support_envelope(
            self.bed(
                [-2.300391, -3.307136, 0.022842],
                [-1.227561, -1.295259, 1.139443],
            ),
            [-2.304917, -3.799901, -0.004101],
            [0.561414, 0.472238, 1.454505],
        )
        cup = self.local_node(
            node_id,
            [-0.718269, -0.343809, 0.555251],
            parent_id="bed_1",
            class_name="coffee cup",
        )
        graph = {
            "nodes": {
                "bed_1": requested,
                "bed_2": neighbor,
            },
            "edges": [],
            "pending_fine_objects": [
                {
                    "node_id": node_id,
                    "parent_id": "bed_1",
                    "node": cup,
                    "edge": {
                        "child_id": node_id,
                        "parent_id": "bed_1",
                        "relation": "on",
                    },
                }
            ],
        }

        cleaned, report = sanitize_fine_scene_graph(graph)

        self.assertIn(node_id, cleaned["nodes"])
        self.assertEqual(1, report["pending_geometry"]["recovered_count"])
        support_check = report["pending_geometry"]["recovered"][0][
            "support_check"
        ]
        self.assertEqual(
            "current_bbox_horizontal_margin",
            support_check["requested_support_match"]["match_source"],
        )
        self.assertEqual(
            2,
            support_check["requested_support_match"]["match_priority"],
        )
        self.assertIsNone(support_check["competing_global_support"])

    def test_untrusted_or_overlarge_envelope_does_not_expand_support(
        self,
    ) -> None:
        node_id = "bed_1::local::capture::outside_object"
        bottle = self.local_node(
            node_id,
            [-0.70, -2.52, 0.63],
            parent_id="bed_1",
        )
        cases = {
            "malformed": (
                ["bad", -3.7, 0.0],
                [0.3, -1.1, 1.5],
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
                bed = self.bed(
                    [-2.30, -2.83, 0.0],
                    [-1.30, -1.17, 1.15],
                )
                bed["fine_support_envelope"] = {
                    "bbox_min": lower,
                    "bbox_max": upper,
                    "source": FINE_SUPPORT_ENVELOPE_SOURCE,
                    # Simulate malformed external data claiming it was already
                    # validated. Runtime validation must still reject it.
                    "validation": {"accepted": True},
                    "ground_truth_used": False,
                }
                graph = {
                    "nodes": {"bed_1": bed, node_id: bottle},
                    "edges": [
                        {
                            "child_id": node_id,
                            "parent_id": "bed_1",
                            "relation": "on",
                        }
                    ],
                }

                cleaned, report = sanitize_fine_scene_graph(graph)

                self.assertNotIn(node_id, cleaned["nodes"])
                envelope_audit = report["dropped"][0]["support_check"][
                    "fine_support_envelope"
                ]
                self.assertFalse(envelope_audit["accepted"])
                self.assertEqual(expected_reason, envelope_audit["reason"])

    def test_persisted_same_capture_depth_corroboration_survives_resanitize(
        self,
    ) -> None:
        node_id = "table_3::local::capture_127::notebook_1"
        table = {
            "class_name": "table",
            "bbox_min": [-0.3, 5.6, 0.0],
            "bbox_max": [1.0, 6.8, 0.72],
            "support_surface_z": 0.44,
            "children": [],
        }
        notebook = self.local_node(
            node_id,
            [0.35, 6.07, 0.773],
            parent_id="table_3",
            class_name="notebook",
        )
        notebook["evidence"]["capture_dir"] = "/episode/capture_127"
        notebook["evidence"]["projection"]["parent_support_check"] = {
            "compatible": True,
            "strict_inside_xy": True,
            "vertical_ok": True,
            "reason": "capture_time_depth_geometry_corroboration",
            "online_capture_geometry_corroboration": {
                "accepted": True,
                "source": "online_runtime_immutable_rgbd_geometry",
                "center_delta_m": 0.0,
                "support_surface_drift_m": 0.117,
                "ground_truth_used": False,
            },
        }
        graph = {
            "nodes": {"table_3": table, node_id: notebook},
            "edges": [
                {"child_id": node_id, "parent_id": "table_3", "relation": "on"}
            ],
        }

        cleaned, report = sanitize_fine_scene_graph(graph)

        self.assertIn(node_id, cleaned["nodes"])
        self.assertEqual(0, report["dropped_count"])

    def test_persisted_corroboration_cannot_override_xy_mismatch(self) -> None:
        node_id = "table_3::local::capture_127::notebook_1"
        table = {
            "class_name": "table",
            "bbox_min": [-0.3, 5.6, 0.0],
            "bbox_max": [1.0, 6.8, 0.72],
            "support_surface_z": 0.44,
            "children": [],
        }
        notebook = self.local_node(
            node_id,
            [4.0, 6.07, 0.773],
            parent_id="table_3",
            class_name="notebook",
        )
        notebook["evidence"]["capture_dir"] = "/episode/capture_127"
        notebook["evidence"]["projection"]["parent_support_check"] = {
            "compatible": True,
            "strict_inside_xy": True,
            "vertical_ok": True,
            "reason": "capture_time_depth_geometry_corroboration",
            "online_capture_geometry_corroboration": {
                "accepted": True,
                "source": "online_runtime_immutable_rgbd_geometry",
                "center_delta_m": 0.0,
                "support_surface_drift_m": 0.117,
                "ground_truth_used": False,
            },
        }
        graph = {
            "nodes": {"table_3": table, node_id: notebook},
            "edges": [
                {"child_id": node_id, "parent_id": "table_3", "relation": "on"}
            ],
        }

        cleaned, report = sanitize_fine_scene_graph(graph)

        self.assertNotIn(node_id, cleaned["nodes"])
        self.assertEqual(1, report["dropped_count"])


if __name__ == "__main__":
    unittest.main()
