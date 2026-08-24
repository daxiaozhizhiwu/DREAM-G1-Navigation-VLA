from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pytest


ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from dream.twin.identical_pose_validation_demo import (  # noqa: E402
    IDENTICAL_COLOR_RGB,
    IDENTICAL_SEMANTIC_CLASS,
    TRACK_IDS,
    DepthInstanceProposal,
    associate_tracks,
    bootstrap_track_assignment,
    decode_identity_free_rgbd,
    depth_instance_proposals,
    encode_identity_free_rgbd,
    identical_primitive_object_configs,
)


def _proposal(x: float) -> DepthInstanceProposal:
    return DepthInstanceProposal(
        mask=np.ones((2, 2), dtype=bool),
        centroid_camera_m=(x, 0.0, 1.0),
        centroid_world_m=(x, 0.04, 0.9),
        bbox_xywh=(0, 0, 2, 2),
        pixels=4,
    )


def test_all_three_instances_have_identical_render_and_semantic_configuration() -> None:
    configs = identical_primitive_object_configs(TRACK_IDS, include_table=False)
    assert len(configs) % 3 == 0
    parts_per_instance = len(configs) // 3
    groups = [configs[i * parts_per_instance : (i + 1) * parts_per_instance] for i in range(3)]
    canonical = [
        {
            key: value
            for key, value in part.items()
            if key not in {"name", "position"}
        }
        for part in groups[0]
    ]
    for group in groups[1:]:
        comparable = [
            {
                key: value
                for key, value in part.items()
                if key not in {"name", "position"}
            }
            for part in group
        ]
        assert comparable == canonical
    assert {part["category"] for part in configs} == {IDENTICAL_SEMANTIC_CLASS}
    expected_body_rgb = [channel / 255.0 for channel in IDENTICAL_COLOR_RGB]
    assert configs[0]["rgba"][:3] == pytest.approx(expected_body_rgb)


def test_identity_free_rgbd_round_trip_and_forbidden_fields() -> None:
    rgb = np.zeros((24, 32, 3), dtype=np.uint8)
    rgb[5:10, 7:15] = (20, 100, 220)
    depth = np.full((24, 32), 1.25, dtype=np.float32)
    header = {
        "message_type": "FRAME",
        "seq": 9,
        "stamp_ns": 123,
        "camera_K": np.eye(3).tolist(),
        "world_T_camera": np.eye(4).tolist(),
    }
    parts = encode_identity_free_rgbd(header, rgb, depth)
    assert len(parts) == 3
    decoded_header, decoded_rgb, decoded_depth = decode_identity_free_rgbd(parts)
    assert decoded_header["object_identity_in_payload"] is False
    assert decoded_header["instance_mask_in_payload"] is False
    assert decoded_header["object_pose_in_payload"] is False
    assert decoded_rgb.shape == rgb.shape
    assert decoded_depth == pytest.approx(depth, abs=0.001)

    for key in ("active_object_id", "object_id", "world_T_object", "instance_mask"):
        with pytest.raises(ValueError, match="forbidden"):
            encode_identity_free_rgbd({**header, key: "oracle"}, rgb, depth)
        tampered = json.loads(parts[0])
        tampered[key] = "oracle"
        with pytest.raises(ValueError, match="forbidden"):
            decode_identity_free_rgbd(
                [json.dumps(tampered).encode("utf-8"), parts[1], parts[2]]
            )


def test_depth_proposals_are_recovered_without_instance_labels() -> None:
    height, width = 100, 140
    depth = np.zeros((height, width), dtype=np.float32)
    for left in (12, 58, 104):
        depth[42:62, left : left + 18] = 0.90
    K = np.array([[100.0, 0.0, 70.0], [0.0, 100.0, 50.0], [0.0, 0.0, 1.0]])
    proposals = depth_instance_proposals(depth, K, np.eye(4), min_pixels=100)
    assert len(proposals) == 3
    assert [item.centroid_world_m[0] for item in proposals] == sorted(
        item.centroid_world_m[0] for item in proposals
    )
    assert all(item.pixels >= 100 for item in proposals)


def test_depth_proposals_accept_surveyed_support_geometry() -> None:
    height, width = 100, 140
    depth = np.zeros((height, width), dtype=np.float32)
    depth[42:62, 58:76] = 1.40
    K = np.array([[100.0, 0.0, 70.0], [0.0, 100.0, 50.0], [0.0, 0.0, 1.0]])
    proposals = depth_instance_proposals(
        depth,
        K,
        np.eye(4),
        min_pixels=100,
        support_center_xy_m=(0.0, 0.0),
        support_size_xy_m=(0.8, 0.8),
        support_surface_z_m=1.20,
        maximum_height_above_support_m=0.50,
    )
    assert len(proposals) == 1
    assert proposals[0].centroid_world_m[2] == pytest.approx(1.40)

    assert not depth_instance_proposals(
        depth,
        K,
        np.eye(4),
        min_pixels=100,
        support_center_xy_m=(0.0, 0.0),
        support_size_xy_m=(0.8, 0.8),
        support_surface_z_m=1.45,
    )


def test_depth_proposals_use_circular_table_footprint() -> None:
    height, width = 100, 140
    depth = np.zeros((height, width), dtype=np.float32)
    depth[42:62, 58:76] = 1.40
    K = np.array([[100.0, 0.0, 70.0], [0.0, 100.0, 50.0], [0.0, 0.0, 1.0]])
    proposals = depth_instance_proposals(
        depth,
        K,
        np.eye(4),
        min_pixels=100,
        support_center_xy_m=(0.0, 0.0),
        support_size_xy_m=(0.30, 0.30),
        support_footprint_shape="circle",
        support_radius_m=0.15,
        support_surface_z_m=1.20,
        maximum_height_above_support_m=0.50,
    )
    assert len(proposals) == 1


def test_bootstrap_and_hungarian_use_geometry_not_source_identity() -> None:
    proposals = [_proposal(0.31), _proposal(-0.33), _proposal(0.01)]
    bootstrap = bootstrap_track_assignment(proposals)
    assert proposals[bootstrap[TRACK_IDS[0]]].centroid_world_m[0] == pytest.approx(-0.33)
    assert proposals[bootstrap[TRACK_IDS[1]]].centroid_world_m[0] == pytest.approx(0.01)
    assert proposals[bootstrap[TRACK_IDS[2]]].centroid_world_m[0] == pytest.approx(0.31)

    assignment, distances = associate_tracks(
        {
            TRACK_IDS[0]: (-0.30, 0.04, 0.90),
            TRACK_IDS[1]: (0.02, 0.04, 0.90),
            TRACK_IDS[2]: (0.34, 0.04, 0.90),
        },
        proposals,
    )
    assert proposals[assignment[TRACK_IDS[0]]].centroid_world_m[0] == pytest.approx(-0.33)
    assert proposals[assignment[TRACK_IDS[1]]].centroid_world_m[0] == pytest.approx(0.01)
    assert proposals[assignment[TRACK_IDS[2]]].centroid_world_m[0] == pytest.approx(0.31)
    assert max(distances.values()) < 0.04


def test_estimator_has_no_ground_truth_transport_argument_or_import() -> None:
    service = (ROOT / "tools/run_foundationpose_identical_multiobject_service.py").read_text(
        encoding="utf-8"
    )
    assert "ground-truth-subscribe" not in service
    assert "identical_scenario_state" not in service
    assert "SOURCE_TRUTH_IDS" not in service
    assert "ground_truth_socket" not in service
