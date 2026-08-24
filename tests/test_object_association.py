from __future__ import annotations

import copy
import itertools
import unittest

import numpy as np

from dream.scene_graph.object_association import (
    ObjectAssociationConfig,
    associate_and_fuse_objects,
    association_similarity,
)
from dream.scene_graph.schema import DreamSceneObject


def _object(
    object_id: str,
    bbox_min: list[float],
    bbox_max: list[float],
    *,
    center: list[float] | None = None,
    num_points: int = 2,
    feature: list[float] | None = None,
    bridge_source: str | None = None,
    class_name: str = "bed",
) -> DreamSceneObject:
    minimum = np.asarray(bbox_min, dtype=np.float32)
    maximum = np.asarray(bbox_max, dtype=np.float32)
    weights = np.linspace(0.0, 1.0, num_points, dtype=np.float32).reshape((-1, 1))
    points = minimum.reshape((1, 3)) + weights * (maximum - minimum).reshape((1, 3))
    geometry_stats = {}
    if bridge_source is not None:
        geometry_stats["bridge_split"] = {
            "source_cluster": bridge_source,
            "segment_count": 2,
        }
    return DreamSceneObject(
        object_id=object_id,
        class_name=class_name,
        points=points,
        bbox_min=minimum,
        bbox_max=maximum,
        center=np.asarray(center, dtype=np.float32) if center is not None else (minimum + maximum) / 2.0,
        feature_mean=np.asarray(feature or [1.0, 0.0], dtype=np.float32),
        confidence=0.9,
        source_obs_ids=[int(object_id.rsplit("_", 1)[-1])],
        geometry_stats=geometry_stats,
    )


def _config(**overrides: object) -> ObjectAssociationConfig:
    values = {
        "enabled": True,
        "large_object_long_range": True,
        "max_center_distance": 0.8,
        "min_iou": 0.05,
        "large_object_max_center_distance": 1.6,
        "large_object_min_visual_similarity": 0.82,
        "large_object_min_vertical_overlap": 0.55,
        "large_object_min_extent_similarity": 0.45,
        "fragment_merge_enabled": True,
        "fragment_merge_classes": ("bed",),
    }
    values.update(overrides)
    return ObjectAssociationConfig(**values)


class ObjectAssociationTest(unittest.TestCase):
    def test_exact_hotel_bridge_siblings_merge_beyond_center_gate(self) -> None:
        # Exact final robust boxes and centers from
        # hotel_full_final_seed007_20260722_214100. These are complementary
        # pieces of bed:0, but their centers are 1.768 m apart and therefore
        # exceeded the run's 1.6 m large-object gate.
        first = _object(
            "bed_1",
            [-2.299414, -2.872019, -0.000309],
            [-1.085554, -1.437120, 1.138178],
            center=[-1.945584, -2.030117, 0.476926],
            num_points=205,
            bridge_source="bed:0",
        )
        second = _object(
            "bed_2",
            [-0.884258, -3.231352, -0.003630],
            [0.370575, -1.752066, 0.501607],
            center=[-0.234685, -2.471766, 0.412662],
            num_points=228,
            feature=[0.956000, 0.293366],
            bridge_source="bed:0",
        )

        evidence = association_similarity(first, second, _config())

        self.assertAlmostEqual(1.768151, evidence["center_distance"], places=5)
        self.assertFalse(evidence["long_range_large_candidate"])
        self.assertTrue(evidence["same_bridge_split_source"])
        self.assertGreater(evidence["extent_similarity"], 0.79)
        self.assertLess(evidence["x_gap_normalized"], 0.17)
        self.assertGreater(evidence["y_overlap"], 0.77)
        self.assertTrue(evidence["shared_bridge_fragment_candidate"])
        self.assertTrue(evidence["shared_bridge_fragment_spatial_support"])
        self.assertTrue(evidence["shared_bridge_fragment_match"])
        self.assertTrue(evidence["eligible"])
        self.assertEqual("shared_bridge_fragment_association", evidence["reason"])

        fused, report = associate_and_fuse_objects([first, second], _config())
        self.assertEqual(1, len(fused))
        self.assertEqual(1, report["merge_count"])
        self.assertEqual(
            "shared_bridge_fragment_association",
            report["merges"][0]["evidence"]["reason"],
        )

    def test_real_adjacent_hotel_bed_clusters_do_not_use_fragment_fallback(self) -> None:
        # Exact robust boxes, centers, and cluster sizes from
        # hotel_e2e_vlm_seed007_20260722_153803.  Both clusters independently
        # clear the configured 100-point bed threshold.
        first = _object(
            "bed_1",
            [-2.300391, -3.205799, 0.207471],
            [-0.141864, -1.515763, 0.786302],
            center=[-1.544637, -2.066631, 0.493282],
            num_points=299,
        )
        second = _object(
            "bed_2",
            [-2.197432, -1.138196, 0.176311],
            [-1.148223, 0.032111, 0.638507],
            center=[-1.896618, -0.719189, 0.459031],
            num_points=137,
            feature=[0.980514, 0.196451],
        )

        evidence = association_similarity(first, second, _config())

        self.assertTrue(evidence["long_range_large_candidate"])
        self.assertFalse(evidence["long_range_spatial_support"])
        self.assertTrue(evidence["fragment_candidate"])
        self.assertFalse(evidence["fragment_spatial_support"])
        self.assertFalse(evidence["same_bridge_split_source"])
        self.assertEqual(0.0, evidence["iou_3d"])
        self.assertFalse(evidence["eligible"])

        fused, report = associate_and_fuse_objects([first, second], _config())
        self.assertEqual(2, len(fused))
        self.assertEqual(0, report["merge_count"])

    def test_adjacent_complete_beds_do_not_merge_even_with_shared_bridge_source(self) -> None:
        # Use the same exact adjacent hotel-bed geometry as above, but emulate
        # an upstream DBSCAN bridge assigning one source ID to both. Strict
        # sibling-fragment geometry must still reject the two complete beds.
        first = _object(
            "bed_1",
            [-2.300391, -3.205799, 0.207471],
            [-0.141864, -1.515763, 0.786302],
            center=[-1.544637, -2.066631, 0.493282],
            num_points=299,
            bridge_source="bed:0",
        )
        second = _object(
            "bed_2",
            [-2.197432, -1.138196, 0.176311],
            [-1.148223, 0.032111, 0.638507],
            center=[-1.896618, -0.719189, 0.459031],
            num_points=137,
            feature=[0.980514, 0.196451],
            bridge_source="bed:0",
        )

        evidence = association_similarity(first, second, _config())

        self.assertTrue(evidence["same_bridge_split_source"])
        self.assertTrue(evidence["long_range_large_candidate"])
        self.assertLess(evidence["extent_similarity"], 0.66)
        self.assertGreater(evidence["y_gap_normalized"], 0.32)
        self.assertFalse(evidence["shared_bridge_fragment_candidate"])
        self.assertFalse(evidence["shared_bridge_fragment_spatial_support"])
        self.assertFalse(evidence["long_range_spatial_support"])
        self.assertFalse(evidence["eligible"])

        fused, report = associate_and_fuse_objects([first, second], _config())
        self.assertEqual(2, len(fused))
        self.assertEqual(0, report["merge_count"])

    def test_zero_overlap_fragments_with_shared_bridge_source_still_merge(self) -> None:
        # Exact pair retained in hotel_fine_fix_smoke_seed007_20260722.
        first = _object(
            "bed_1",
            [-2.284841, -3.422184, 0.219121],
            [-0.939707, -1.750056, 0.545631],
            center=[-1.806786, -2.372843, 0.468677],
            num_points=309,
            bridge_source="bed:0",
        )
        second = _object(
            "bed_2",
            [-0.751982, -3.243302, -0.003312],
            [0.370068, -1.746095, 0.500240],
            center=[-0.264034, -2.337684, 0.416371],
            num_points=149,
            feature=[0.949302, 0.314366],
            bridge_source="bed:0",
        )

        evidence = association_similarity(first, second, _config())

        self.assertEqual(0.0, evidence["iou_3d"])
        self.assertTrue(evidence["same_bridge_split_source"])
        self.assertTrue(evidence["long_range_spatial_support"])
        self.assertTrue(evidence["eligible"])
        self.assertEqual("large_object_visual_association", evidence["reason"])

    def test_nearby_same_fixture_fragments_keep_fragment_merge_path(self) -> None:
        # Exact overlapping no-source pair retained in the same successful
        # episode; its IoU (about 0.022) is below normal local association but
        # supplies real spatial evidence for the fragment path.
        first = _object(
            "bed_3",
            [-2.199626, -1.055882, 0.398754],
            [-1.433008, 0.019356, 0.611955],
            center=[-1.961350, -0.703788, 0.502932],
            num_points=136,
        )
        second = _object(
            "bed_4",
            [-1.756188, -0.977890, -0.002153],
            [-0.069492, 0.610694, 0.500579],
            center=[-0.546464, -0.027709, 0.375295],
            num_points=132,
            feature=[0.976115, 0.217255],
        )

        evidence = association_similarity(
            first,
            second,
            _config(),
        )

        self.assertFalse(evidence["long_range_large_candidate"])
        self.assertTrue(evidence["long_range_spatial_support"])
        self.assertTrue(evidence["fragment_candidate"])
        self.assertTrue(evidence["fragment_spatial_support"])
        self.assertAlmostEqual(0.022025, evidence["iou_3d"], places=5)
        self.assertTrue(evidence["eligible"])
        self.assertEqual("same_fixture_fragment_association", evidence["reason"])

        fused, report = associate_and_fuse_objects([first, second], _config())
        self.assertEqual(1, len(fused))
        self.assertEqual(1, report["merge_count"])

    def test_three_desk_fragments_reach_fixed_point_for_every_input_order(self) -> None:
        # A is disjoint from B and C independently. B and C overlap; once they
        # fuse, their union box overlaps A and makes the second association
        # eligible. The old single greedy scan stopped after B+C and left A.
        desk_a = _object(
            "desk_1",
            [0.0, 0.0, 0.0],
            [1.0, 1.0, 1.0],
            num_points=300,
            class_name="desk",
        )
        desk_b = _object(
            "desk_2",
            [0.8, 1.1, 0.0],
            [1.8, 2.1, 1.0],
            num_points=200,
            class_name="desk",
        )
        desk_c = _object(
            "desk_3",
            [1.1, 0.8, 0.0],
            [2.1, 1.8, 1.0],
            num_points=100,
            class_name="desk",
        )
        config = _config(fragment_merge_classes=("bed",))
        audit_signatures: set[tuple[tuple[str, str, str], ...]] = set()

        for permutation in itertools.permutations([desk_a, desk_b, desk_c]):
            fused, report = associate_and_fuse_objects(
                copy.deepcopy(list(permutation)),
                config,
            )

            self.assertEqual(1, len(fused))
            self.assertEqual(2, report["merge_count"])
            self.assertEqual(1, report["initial_merge_count"])
            self.assertEqual(1, report["fixed_point_merge_count"])
            self.assertTrue(report["converged"])
            self.assertTrue(report["association_passes"][-1]["converged"])
            self.assertEqual(2, len(fused[0].geometry_stats["object_association"]))
            audit_signatures.add(
                tuple(
                    (
                        item["target_object_id_before_renumber"],
                        item["merged_object_id"],
                        item["stage"],
                    )
                    for item in report["merges"]
                )
            )

        self.assertEqual(1, len(audit_signatures))


if __name__ == "__main__":
    unittest.main()
