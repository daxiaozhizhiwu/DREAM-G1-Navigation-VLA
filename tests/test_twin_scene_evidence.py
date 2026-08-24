from __future__ import annotations

import struct

import numpy as np
import pytest

from dream.twin.scene_bootstrap import (
    round_table_scene_object_configs,
    table_bbox_center_m,
    table_scene_object_configs,
)
from dream.twin.scene_evidence import (
    decode_scene_evidence,
    encode_scene_evidence,
    load_point_cloud_evidence,
    transform_cloud,
    voxel_downsample_indices,
)


def _binary_pcd(points: np.ndarray) -> bytes:
    header = (
        "# test fixture\n"
        "VERSION .7\n"
        "FIELDS x y z intensity\n"
        "SIZE 4 4 4 4\n"
        "TYPE F F F F\n"
        "COUNT 1 1 1 1\n"
        f"WIDTH {len(points)}\n"
        "HEIGHT 1\n"
        f"POINTS {len(points)}\n"
        "DATA binary\n"
    ).encode("ascii")
    return header + b"".join(struct.pack("<ffff", *row) for row in points)


def test_binary_pcd_filter_voxel_transform_and_color(tmp_path) -> None:
    path = tmp_path / "map.pcd"
    raw = np.asarray(
        [
            [0.01, 0.01, 0.10, 1.0],
            [0.02, 0.02, 0.11, 2.0],
            [0.21, 0.00, 0.20, 5.0],
            [2.00, 0.00, 0.20, 8.0],
        ],
        dtype=np.float32,
    )
    path.write_bytes(_binary_pcd(raw))
    transform = np.eye(4)
    transform[:3, 3] = [1.0, 2.0, 3.0]
    evidence = load_point_cloud_evidence(
        path,
        voxel_size_m=0.10,
        maximum_xyz_m=(1.0, 1.0, 1.0),
        transform=transform,
        z_offset_m=0.25,
    )
    assert evidence.source_point_count == 4
    assert evidence.filtered_point_count == 3
    assert evidence.points_m.shape == (2, 3)
    assert evidence.colors_rgb.shape == (2, 3)
    assert evidence.points_m[0].tolist() == pytest.approx([1.01, 2.01, 3.35])
    assert len(evidence.source_sha256) == 64


def test_voxel_and_transform_helpers_are_deterministic() -> None:
    points = np.asarray([[0.01, 0.01, 0.0], [0.02, 0.02, 0.0], [0.2, 0.0, 0.0]])
    assert voxel_downsample_indices(points, 0.1).tolist() == [0, 2]
    transform = np.eye(4)
    transform[0, 3] = 2.0
    assert transform_cloud(points[:1], transform)[0].tolist() == pytest.approx([2.01, 0.01, 0.0])


def test_scene_evidence_stream_round_trip() -> None:
    points = np.asarray([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]], dtype=np.float32)
    colors = np.asarray([[10, 20, 30], [40, 50, 60]], dtype=np.uint8)
    encoded = encode_scene_evidence(points, colors, {"seq": 7, "frame_id": "map"})
    header, decoded_points, decoded_colors = decode_scene_evidence(encoded)
    assert header["seq"] == 7
    assert header["frame_id"] == "map"
    assert np.array_equal(decoded_points, points)
    assert np.array_equal(decoded_colors, colors)


def test_table_uses_dataset_visual_and_hidden_collision_boxes() -> None:
    configs = table_scene_object_configs(center_xy_m=(0.8, -0.2), top_z_m=0.74)
    assert len(configs) == 6
    visual = configs[0]
    assert visual["type"] == "DatasetObject"
    assert visual["category"] == "breakfast_table"
    assert visual["model"] == "nvoqyl"
    assert visual["visual_only"] is True
    assert all(config["visual_only"] is False for config in configs[1:])
    assert all(config["visible"] is False for config in configs[1:])
    assert table_bbox_center_m((0.8, -0.2), 0.74, (1.2, 0.76, 0.74)).tolist() == pytest.approx(
        [0.8, -0.2, 0.37]
    )


def test_round_demo_table_is_visual_only_top_stem_and_base() -> None:
    configs = round_table_scene_object_configs(
        center_xy_m=(-0.735, -0.02), top_z_m=0.79, radius_m=0.45
    )
    assert [item["name"] for item in configs] == [
        "g1_demo_round_table_top",
        "g1_demo_round_table_stem",
        "g1_demo_round_table_base",
    ]
    assert all(item["primitive_type"] == "Cylinder" for item in configs)
    assert all(item["visual_only"] is True for item in configs)
    assert configs[0]["radius"] == pytest.approx(0.45)
    assert configs[0]["position"][2] < 0.79


def test_round_table_accepts_reviewed_name_prefix() -> None:
    configs = round_table_scene_object_configs(
        center_xy_m=(1.5, 0.75),
        top_z_m=0.79,
        radius_m=0.44,
        name_prefix="reviewed_table_2_round",
    )
    assert [item["name"] for item in configs] == [
        "reviewed_table_2_round_top",
        "reviewed_table_2_round_stem",
        "reviewed_table_2_round_base",
    ]
