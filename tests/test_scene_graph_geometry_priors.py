from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

import cv2
import numpy as np
import torch

from dream.scene_graph.door_sensor_fusion import annotate_door_sensor_fusion
from dream.scene_graph.instance_extractor import (
    ObjectExtractionConfig,
    estimate_horizontal_support_surface_z,
    extract_scene_objects,
    horizontal_slab_geometry_evidence,
    make_object,
    oriented_bbox_xy,
    split_cluster_indices_by_horizontal_gaps,
    vertical_panel_geometry_evidence,
)
from dream.navigation.viewpoint import fixture_inspection_samples


class SceneGraphGeometryPriorTest(unittest.TestCase):
    @staticmethod
    def slab_evidence(
        points: np.ndarray,
        *,
        source_obs_ids: np.ndarray | None = None,
    ) -> dict:
        return horizontal_slab_geometry_evidence(
            points,
            normal_min_points=30,
            dbscan_min_samples=8,
            min_horizontal_span_m=0.50,
            min_horizontal_minor_span_m=0.18,
            mean_score_margin=0.02,
            configured_min_score_margin=0.005,
            source_obs_ids=(
                source_obs_ids
                if source_obs_ids is not None
                else np.resize(np.asarray([10, 20]), len(points))
            ),
        )

    def test_horizontal_slab_prior_accepts_elevated_multi_view_shelf_board(self) -> None:
        grid_x, grid_y = np.meshgrid(
            np.linspace(0.0, 0.45, 6),
            np.linspace(0.0, 0.24, 4),
        )
        shelf = np.column_stack(
            (
                grid_x.reshape(-1),
                grid_y.reshape(-1),
                np.full(grid_x.size, 0.28),
            )
        )

        evidence = self.slab_evidence(shelf)

        self.assertTrue(evidence["passed"], evidence)
        self.assertEqual(24, evidence["metrics"]["num_points"])
        self.assertTrue(
            evidence["conditions"]["horizontal_principal_plane"]
        )

    def test_direction_aware_vertical_panel_accepts_rotated_door(self) -> None:
        major_values, height_values = np.meshgrid(
            np.linspace(-0.55, 0.55, 8),
            np.linspace(0.0, 2.0, 7),
        )
        yaw = np.deg2rad(35.0)
        major_axis = np.asarray([np.cos(yaw), np.sin(yaw)])
        minor_axis = np.asarray([-major_axis[1], major_axis[0]])
        xy = (
            major_values.reshape(-1, 1) * major_axis.reshape(1, 2)
            + np.resize(
                np.asarray([-0.025, 0.025]),
                major_values.size,
            ).reshape(-1, 1)
            * minor_axis.reshape(1, 2)
        )
        points = np.column_stack((xy, height_values.reshape(-1)))
        evidence = vertical_panel_geometry_evidence(
            points,
            min_height_m=1.2,
            min_horizontal_span_m=0.45,
            mean_score_margin=0.02,
            configured_min_score_margin=0.005,
            source_obs_ids=np.resize(
                np.asarray([10, 20]),
                len(points),
            ),
        )

        self.assertTrue(evidence["passed"], evidence)
        self.assertGreater(evidence["metrics"]["major_extent_m"], 1.0)
        self.assertLess(evidence["metrics"]["minor_extent_m"], 0.10)
        self.assertTrue(evidence["conditions"]["multi_view"])
        obb = oriented_bbox_xy(points)
        self.assertAlmostEqual(
            abs(float(np.dot(obb["major_axis_xy"], major_axis))),
            1.0,
            places=2,
        )

    def test_vertical_panel_rejects_wide_furniture_block(self) -> None:
        x, y, z = np.meshgrid(
            np.linspace(-0.6, 0.6, 5),
            np.linspace(-0.6, 0.6, 5),
            np.linspace(0.0, 1.8, 5),
        )
        points = np.column_stack((x.reshape(-1), y.reshape(-1), z.reshape(-1)))
        evidence = vertical_panel_geometry_evidence(
            points,
            min_height_m=1.2,
            min_horizontal_span_m=0.45,
            mean_score_margin=0.02,
            configured_min_score_margin=0.005,
            source_obs_ids=np.resize(
                np.asarray([10, 20]),
                len(points),
            ),
        )

        self.assertFalse(evidence["passed"])
        self.assertFalse(evidence["conditions"]["thin_panel"])

    def test_door_sensor_fusion_records_lidar_opening_support(self) -> None:
        major, height = np.meshgrid(
            np.linspace(-0.5, 0.5, 8),
            np.linspace(0.0, 2.0, 7),
        )
        points = np.column_stack(
            (
                5.0 + major.reshape(-1),
                np.full(major.size, 5.0),
                height.reshape(-1),
            )
        ).astype(np.float32)
        door = make_object(
            class_name="door",
            object_id="door_1",
            points=points,
            point_indices=np.arange(len(points), dtype=np.int64),
            scores=np.full(len(points), 0.7, dtype=np.float32),
            colors=None,
            features=None,
            obs_ids=np.resize(np.asarray([10, 20]), len(points)),
            is_part=False,
            config=ObjectExtractionConfig(robust_bbox_percentile=0.0),
        )
        door.geometry_stats["vertical_panel_prior"] = {"passed": True}

        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            occupancy = np.full((100, 100), 205, dtype=np.uint8)
            # World-y increases upward, whereas the saved occupancy is flipped.
            for world_y in np.linspace(4.25, 5.75, 13):
                row = 99 - int(round(world_y / 0.1))
                occupancy[row, 50] = 254
            occupancy[49, 45] = 0
            occupancy[49, 55] = 0
            image_path = root / "lidar.png"
            metadata_path = root / "lidar.json"
            cv2.imwrite(str(image_path), occupancy)
            metadata_path.write_text(
                json.dumps(
                    {
                        "resolution_m": 0.1,
                        "origin_xy": [0.0, 0.0],
                        "width": 100,
                        "height": 100,
                    }
                ),
                encoding="utf-8",
            )

            report = annotate_door_sensor_fusion(
                [door],
                occupancy_image_path=image_path,
                occupancy_metadata_path=metadata_path,
            )

        self.assertTrue(report["available"])
        self.assertEqual(1, report["opening_supported_count"])
        evidence = door.geometry_stats["door_sensor_fusion"]
        self.assertEqual(
            "retained_multimodal_support",
            evidence["fusion_decision"],
        )
        self.assertTrue(
            evidence["lidar_opening_evidence"]["opening_supported"]
        )

    def test_horizontal_slab_prior_rejects_floor_door_and_bed_surfaces(self) -> None:
        floor_x, floor_y = np.meshgrid(
            np.linspace(0.0, 0.45, 6),
            np.linspace(0.0, 0.24, 4),
        )
        floor = np.column_stack(
            (
                floor_x.reshape(-1),
                floor_y.reshape(-1),
                np.full(floor_x.size, 0.02),
            )
        )
        door_y, door_z = np.meshgrid(
            np.linspace(0.0, 0.45, 6),
            np.linspace(0.15, 1.45, 5),
        )
        door = np.column_stack(
            (
                np.zeros(door_y.size),
                door_y.reshape(-1),
                door_z.reshape(-1),
            )
        )
        bed_x, bed_y = np.meshgrid(
            np.linspace(0.0, 1.80, 7),
            np.linspace(0.0, 1.00, 5),
        )
        bed = np.column_stack(
            (
                bed_x.reshape(-1),
                bed_y.reshape(-1),
                np.full(bed_x.size, 0.50),
            )
        )

        floor_evidence = self.slab_evidence(floor)
        door_evidence = self.slab_evidence(door)
        bed_evidence = self.slab_evidence(bed)

        self.assertFalse(floor_evidence["passed"])
        self.assertFalse(floor_evidence["conditions"]["elevated_support"])
        self.assertFalse(door_evidence["passed"])
        self.assertFalse(door_evidence["conditions"]["support_minor_span"])
        self.assertFalse(bed_evidence["passed"])
        self.assertFalse(
            bed_evidence["conditions"]["not_bed_sized_short_axis"]
        )

    def test_opt_in_horizontal_slab_branch_recovers_subthreshold_shelf(self) -> None:
        class FakeEncoder:
            @staticmethod
            def encode_batch_text(texts: list[str]) -> torch.Tensor:
                return torch.tensor(
                    [[1.0, 0.0] for _ in texts],
                    dtype=torch.float32,
                )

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
        semantic_map = {
            "combined_xyz": points,
            "combined_feats": np.tile(
                np.asarray([[1.0, 0.0]], dtype=np.float32),
                (len(points), 1),
            ),
            "combined_rgb": np.zeros((len(points), 3), dtype=np.uint8),
            "obs_id": np.resize(
                np.asarray([10, 20], dtype=np.int64),
                len(points),
            ),
        }
        common = dict(
            competitive_class_assignment=True,
            min_similarity=0.1,
            min_score_margin=0.005,
            dbscan_eps=0.15,
            dbscan_min_samples=8,
            min_points_per_object=30,
            class_min_height_m={"shelf": 0.50},
            class_min_horizontal_span_m={"shelf": 0.50},
            class_min_horizontal_minor_span_m={"shelf": 0.18},
        )

        without_slab = extract_scene_objects(
            semantic_map=semantic_map,
            class_names=["shelf"],
            competition_class_names=[],
            part_class_names=set(),
            encoder=FakeEncoder(),
            config=ObjectExtractionConfig(**common),
            progress=None,
        )
        with_slab = extract_scene_objects(
            semantic_map=semantic_map,
            class_names=["shelf"],
            competition_class_names=[],
            part_class_names=set(),
            encoder=FakeEncoder(),
            config=ObjectExtractionConfig(
                **common,
                horizontal_slab_classes=("shelf",),
            ),
            progress=None,
        )

        self.assertEqual([], without_slab)
        self.assertEqual(["shelf"], [item.class_name for item in with_slab])
        self.assertTrue(
            with_slab[0]
            .geometry_stats["horizontal_slab_prior"]["passed"]
        )

    def test_competition_only_background_label_suppresses_false_fixture(self) -> None:
        class FakeEncoder:
            @staticmethod
            def encode_batch_text(texts: list[str]) -> torch.Tensor:
                vectors = {
                    "shelf": [0.6, 0.8],
                    "wall": [0.0, 1.0],
                }
                return torch.tensor([vectors[name] for name in texts], dtype=torch.float32)

        xy = np.asarray(
            [[x, y, 0.8] for x in (0.0, 0.02, 0.04) for y in (0.0, 0.02, 0.04)],
            dtype=np.float32,
        )
        semantic_map = {
            "combined_xyz": xy,
            "combined_feats": np.tile(np.asarray([[0.0, 1.0]], dtype=np.float32), (len(xy), 1)),
            "combined_rgb": np.zeros((len(xy), 3), dtype=np.uint8),
            "obs_id": np.zeros(len(xy), dtype=np.int64),
        }
        config = ObjectExtractionConfig(
            competitive_class_assignment=True,
            min_similarity=0.1,
            dbscan_eps=0.08,
            dbscan_min_samples=2,
            min_points_per_object=4,
        )

        without_background = extract_scene_objects(
            semantic_map=semantic_map,
            class_names=["shelf"],
            competition_class_names=[],
            part_class_names=set(),
            encoder=FakeEncoder(),
            config=config,
            progress=None,
        )
        with_background = extract_scene_objects(
            semantic_map=semantic_map,
            class_names=["shelf"],
            competition_class_names=["wall"],
            part_class_names=set(),
            encoder=FakeEncoder(),
            config=config,
            progress=None,
        )

        self.assertEqual(["shelf"], [obj.class_name for obj in without_background])
        self.assertEqual([], with_background)

    def test_prompt_ensemble_recovers_canonical_table_in_batch_extractor(self) -> None:
        class FakeEncoder:
            @staticmethod
            def encode_batch_text(texts: list[str]) -> torch.Tensor:
                vectors = {
                    "table": [0.6, 0.8],
                    "cafe table": [1.0, 0.0],
                    "grocery shelf": [0.8, 0.6],
                }
                return torch.tensor(
                    [vectors[name] for name in texts],
                    dtype=torch.float32,
                )

        points = np.asarray(
            [[0.02 * row, 0.02 * col, 0.75] for row in range(3) for col in range(3)],
            dtype=np.float32,
        )
        semantic_map = {
            "combined_xyz": points,
            "combined_feats": np.tile(
                np.asarray([[1.0, 0.0]], dtype=np.float32),
                (len(points), 1),
            ),
            "combined_rgb": np.zeros((len(points), 3), dtype=np.uint8),
            "obs_id": np.zeros(len(points), dtype=np.int64),
        }
        common = dict(
            competitive_class_assignment=True,
            min_similarity=0.1,
            dbscan_eps=0.08,
            dbscan_min_samples=2,
            min_points_per_object=4,
        )

        without_alias = extract_scene_objects(
            semantic_map=semantic_map,
            class_names=["table"],
            competition_class_names=["grocery shelf"],
            part_class_names=set(),
            encoder=FakeEncoder(),
            config=ObjectExtractionConfig(**common),
            progress=None,
        )
        with_alias = extract_scene_objects(
            semantic_map=semantic_map,
            class_names=["table"],
            competition_class_names=["grocery shelf"],
            part_class_names=set(),
            encoder=FakeEncoder(),
            config=ObjectExtractionConfig(
                **common,
                class_prompt_aliases={"table": ("cafe table",)},
            ),
            progress=None,
        )

        self.assertEqual([], without_alias)
        self.assertEqual(["table"], [obj.class_name for obj in with_alias])

    def test_support_surface_estimator_ignores_legs_floor_clutter_and_high_outlier(self) -> None:
        grid_x, grid_y = np.meshgrid(
            np.linspace(-0.6, 0.6, 13),
            np.linspace(-0.4, 0.4, 9),
        )
        tabletop = np.column_stack(
            (grid_x.reshape(-1), grid_y.reshape(-1), np.full(grid_x.size, 0.76))
        )
        leg_points = []
        for x, y in [(-0.55, -0.35), (-0.55, 0.35), (0.55, -0.35), (0.55, 0.35)]:
            leg_points.append(
                np.column_stack(
                    (
                        np.full(40, x),
                        np.full(40, y),
                        np.linspace(0.02, 0.74, 40),
                    )
                )
            )
        rng = np.random.default_rng(9)
        floor_clutter = np.column_stack(
            (
                rng.uniform(-0.8, 0.8, 35),
                rng.uniform(-0.6, 0.6, 35),
                rng.uniform(0.0, 0.04, 35),
            )
        )
        high_outlier = np.asarray([[0.13, 0.17, 2.8]])
        points = np.concatenate([tabletop, *leg_points, floor_clutter, high_outlier], axis=0)

        support_z = estimate_horizontal_support_surface_z(points)

        self.assertAlmostEqual(0.76, support_z, delta=0.04)

    def test_horizontal_support_uses_observed_surface_height(self) -> None:
        points, surface_name = fixture_inspection_samples(
            {
                "class_name": "bed",
                "bbox_min": [-2.0, -1.0, 0.0],
                "bbox_max": [0.0, 1.0, 1.5],
                "support_surface_z": 0.5,
            }
        )
        self.assertEqual("top_surface", surface_name)
        self.assertTrue(np.allclose(points[:, 2], 0.5))

    def test_support_object_serializes_observed_surface_height(self) -> None:
        grid_x, grid_y = np.meshgrid(
            np.linspace(-0.6, 0.6, 13),
            np.linspace(-0.4, 0.4, 9),
        )
        mattress = np.column_stack(
            (grid_x.reshape(-1), grid_y.reshape(-1), np.full(grid_x.size, 0.50))
        ).astype(np.float32)
        headboard = np.column_stack(
            (
                np.full(12, -0.6),
                np.linspace(-0.4, 0.4, 12),
                np.linspace(0.55, 1.10, 12),
            )
        ).astype(np.float32)
        points = np.concatenate([mattress, headboard], axis=0)
        obj = make_object(
            class_name="platform bed",
            object_id="platform_bed_1",
            points=points,
            point_indices=np.arange(points.shape[0]),
            scores=np.full(points.shape[0], 0.5, dtype=np.float32),
            colors=None,
            features=None,
            obs_ids=None,
            is_part=False,
            config=ObjectExtractionConfig(),
        )
        self.assertAlmostEqual(0.50, obj.geometry_stats["support_surface_z"], delta=0.04)

    def test_compound_table_class_is_treated_as_horizontal_support(self) -> None:
        points, surface_name = fixture_inspection_samples(
            {
                "class_name": "pedestal table",
                "bbox_min": [-0.5, -0.4, 0.0],
                "bbox_max": [0.5, 0.4, 0.8],
                "support_surface_z": 0.72,
            }
        )
        self.assertEqual("top_surface", surface_name)
        self.assertTrue(np.allclose(points[:, 2], 0.72))

    def test_cabinet_uses_observed_top_support_for_inspection(self) -> None:
        points, surface_name = fixture_inspection_samples(
            {
                "class_name": "cabinet",
                "bbox_min": [-0.6, -0.3, 0.0],
                "bbox_max": [0.6, 0.3, 1.1],
                "support_surface_z": 0.92,
            }
        )
        self.assertEqual("top_surface", surface_name)
        self.assertTrue(np.allclose(points[:, 2], 0.92))

    def test_low_density_bridge_between_adjacent_fixtures_is_split(self) -> None:
        rng = np.random.default_rng(7)
        first = rng.normal([-1.0, -1.0, 0.5], [0.2, 0.25, 0.05], size=(160, 3))
        second = rng.normal([-1.0, 1.0, 0.5], [0.2, 0.25, 0.05], size=(160, 3))
        bridge = np.stack(
            [
                np.full(8, -1.0),
                np.linspace(-0.45, 0.45, 8),
                np.full(8, 0.5),
            ],
            axis=1,
        )
        points = np.concatenate([first, bridge, second], axis=0).astype(np.float32)
        groups = split_cluster_indices_by_horizontal_gaps(
            points,
            min_points=100,
            max_horizontal_span_m=1.5,
            min_gap_m=0.35,
        )
        self.assertEqual(2, len(groups))
        self.assertTrue(all(len(group) >= 100 for group in groups))

    def test_split_ignores_invalid_largest_gap_to_semantic_outlier(self) -> None:
        rng = np.random.default_rng(11)
        first = rng.normal([0.0, -1.0, 0.5], [0.18, 0.16, 0.04], size=(120, 3))
        second = rng.normal([0.0, 1.0, 0.5], [0.18, 0.16, 0.04], size=(120, 3))
        remote_outlier = np.asarray([[0.0, 5.0, 0.5]], dtype=np.float64)
        points = np.concatenate([first, second, remote_outlier], axis=0).astype(np.float32)

        groups = split_cluster_indices_by_horizontal_gaps(
            points,
            min_points=100,
            max_horizontal_span_m=1.5,
            min_gap_m=0.35,
        )

        self.assertEqual(2, len(groups))
        self.assertEqual([120, 121], sorted(len(group) for group in groups))

    def test_support_planes_split_tables_connected_by_dense_floor_leakage(self) -> None:
        rng = np.random.default_rng(19)
        first_top = np.column_stack(
            [
                rng.uniform(-1.35, -0.65, 120),
                rng.uniform(-0.35, 0.35, 120),
                rng.normal(0.70, 0.015, 120),
            ]
        )
        second_top = np.column_stack(
            [
                rng.uniform(0.65, 1.35, 120),
                rng.uniform(-0.35, 0.35, 120),
                rng.normal(0.70, 0.015, 120),
            ]
        )
        dense_floor_bridge = np.column_stack(
            [
                rng.uniform(-1.65, 1.65, 360),
                rng.uniform(-0.55, 0.55, 360),
                rng.normal(0.01, 0.005, 360),
            ]
        )
        points = np.concatenate(
            [first_top, second_top, dense_floor_bridge],
            axis=0,
        ).astype(np.float32)

        groups = split_cluster_indices_by_horizontal_gaps(
            points,
            min_points=60,
            max_horizontal_span_m=1.4,
            min_gap_m=0.35,
        )

        self.assertEqual(2, len(groups))
        centers_x = sorted(float(points[group, 0].mean()) for group in groups)
        self.assertLess(centers_x[0], -0.5)
        self.assertGreater(centers_x[1], 0.5)
        self.assertTrue(
            all(float(np.ptp(points[group, :2], axis=0).max()) <= 1.4 for group in groups)
        )


if __name__ == "__main__":
    unittest.main()
