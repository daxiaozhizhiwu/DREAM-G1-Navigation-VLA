from __future__ import annotations

import json
import math
import os
import subprocess
import time
from datetime import datetime, timedelta
from pathlib import Path

import cv2
import numpy as np
import pytest
import yaml

from dream.navigation.session_branch import (
    PlanarTransform,
    build_session_navigation_contract,
)


ROOT = Path(__file__).resolve().parents[1]
BUNDLE = ROOT / "configs/demo/g1_reviewed_coarse_20260812_rev0002.json"


def prepare_fixture(tmp_path: Path) -> Path:
    subprocess.run(
        [
            "/home/dream/miniforge3/envs/dream/bin/python",
            str(ROOT / "tools/prepare_g1_session_navigation_fixture.py"),
            "--output-dir",
            str(tmp_path),
        ],
        check=True,
        capture_output=True,
        text=True,
    )
    return tmp_path


def build(tmp_path: Path, **kwargs: object) -> dict:
    fixture = prepare_fixture(tmp_path / "fixture")
    return build_session_navigation_contract(
        bundle_path=BUNDLE,
        lidar_yaml_path=fixture / "lidar_nav_map_latest.yaml",
        lidar_pgm_path=fixture / "lidar_nav_map_latest.pgm",
        lidar_metadata_path=fixture / "lidar_nav_map_latest.json",
        relocalization_path=fixture / "relocalization_result.json",
        keepouts_path=fixture / "keepouts.yaml",
        output_dir=tmp_path / "output",
        session_id="pytest",
        object_order=("table_1", "table_2"),
        **kwargs,
    )


def test_planar_transform_round_trip() -> None:
    reviewed_from_session = PlanarTransform(1.2, -0.7, math.radians(27.0))
    pose = [2.3, -4.5, math.radians(-12.0)]
    restored = reviewed_from_session.inverse().xyt(reviewed_from_session.xyt(pose))
    assert np.allclose(restored[:2], pose[:2], atol=1.0e-9)
    assert abs(math.atan2(math.sin(restored[2] - pose[2]), math.cos(restored[2] - pose[2]))) < 1.0e-9


def test_builds_ordered_default_one_plus_one_queue_without_motion_transport(tmp_path: Path) -> None:
    contract = build(tmp_path, robot_radius_m=0.30)
    assert contract["ok"] is True
    assert contract["motion_command_published"] is False
    assert contract["direct_g1_connection"] is False
    queue = contract["inspection_queue"]["queue"]
    assert [item["object_id"] for item in queue] == [
        "table_1",
        "table_2",
    ]
    assert all(item["known_free_route_verified"] for item in queue)
    assert all(item["goal_frame_semantics"] == "transient_fast_lio_session_N" for item in queue)
    assert contract["map"]["unknown_promoted_to_free_cells"] == 0
    assert contract["map_id"].endswith(
        contract["map"]["content_sha256"][:12]
    )


def test_operator_reviewed_fixed_poses_replace_automatic_view_search(
    tmp_path: Path,
) -> None:
    fixture = prepare_fixture(tmp_path / "fixture")
    automatic = build_session_navigation_contract(
        bundle_path=BUNDLE,
        lidar_yaml_path=fixture / "lidar_nav_map_latest.yaml",
        lidar_pgm_path=fixture / "lidar_nav_map_latest.pgm",
        lidar_metadata_path=fixture / "lidar_nav_map_latest.json",
        relocalization_path=fixture / "relocalization_result.json",
        keepouts_path=fixture / "keepouts.yaml",
        output_dir=tmp_path / "automatic",
        session_id="automatic-source",
        object_order=("table_1", "table_2"),
        object_view_counts={"table_1": 2, "table_2": 1},
        robot_radius_m=0.30,
    )
    grouped: dict[str, list[dict]] = {"table_1": [], "table_2": []}
    for item in automatic["inspection_queue"]["queue"]:
        grouped[item["object_id"]].append(item)
    viewpoints = {
        "schema_version": "dream/reviewed-inspection-viewpoints/v1",
        "frame_id": "reviewed_map",
        "bundle_id": "g1_reviewed_coarse_20260812_rev0002",
        "requirements": {"table_1": 2, "table_2": 1},
        "operator_reviewed": True,
        "viewpoints": {
            object_id: [
                {
                    "viewpoint_id": f"{object_id}::reviewed_fixed_{index:02d}",
                    "reviewed_goal_xyt": item["reviewed_goal_xyt"],
                    "fixed_orientation": True,
                }
                for index, item in enumerate(items, start=1)
            ]
            for object_id, items in grouped.items()
        },
    }
    viewpoint_path = tmp_path / "reviewed_viewpoints.yaml"
    viewpoint_path.write_text(yaml.safe_dump(viewpoints, sort_keys=False))
    fixed = build_session_navigation_contract(
        bundle_path=BUNDLE,
        lidar_yaml_path=fixture / "lidar_nav_map_latest.yaml",
        lidar_pgm_path=fixture / "lidar_nav_map_latest.pgm",
        lidar_metadata_path=fixture / "lidar_nav_map_latest.json",
        relocalization_path=fixture / "relocalization_result.json",
        keepouts_path=fixture / "keepouts.yaml",
        reviewed_viewpoints_path=viewpoint_path,
        output_dir=tmp_path / "fixed",
        session_id="fixed-source",
        object_order=("table_1", "table_2"),
        object_view_counts={"table_1": 2, "table_2": 1},
        robot_radius_m=0.30,
    )
    assert fixed["ok"] is True
    assert fixed["reviewed_inspection_viewpoints"]["mode"] == "operator_reviewed_fixed_pose"
    queue = fixed["inspection_queue"]["queue"]
    assert [item["viewpoint_id"] for item in queue] == [
        "table_1::reviewed_fixed_01",
        "table_1::reviewed_fixed_02",
        "table_2::reviewed_fixed_01",
    ]
    assert all(item["fixed_orientation"] is True for item in queue)
    assert all(item["viewpoint_source"] == "operator_reviewed_fixed_pose" for item in queue)
    expected = [
        item["reviewed_goal_xyt"]
        for object_id in ("table_1", "table_2")
        for item in grouped[object_id]
    ]
    assert np.allclose([item["reviewed_goal_xyt"] for item in queue], expected)


def test_navigation_map_bound_fixed_poses_bypass_semantic_coordinate_projection(
    tmp_path: Path,
) -> None:
    fixture = prepare_fixture(tmp_path / "fixture")
    automatic = build_session_navigation_contract(
        bundle_path=BUNDLE,
        lidar_yaml_path=fixture / "lidar_nav_map_latest.yaml",
        lidar_pgm_path=fixture / "lidar_nav_map_latest.pgm",
        lidar_metadata_path=fixture / "lidar_nav_map_latest.json",
        relocalization_path=fixture / "relocalization_result.json",
        keepouts_path=fixture / "keepouts.yaml",
        output_dir=tmp_path / "automatic",
        session_id="navigation-map-source",
        object_order=("table_1", "table_2"),
        object_view_counts={"table_1": 2, "table_2": 1},
        robot_radius_m=0.30,
    )
    grouped: dict[str, list[dict]] = {"table_1": [], "table_2": []}
    for item in automatic["inspection_queue"]["queue"]:
        grouped[item["object_id"]].append(item)
    viewpoints = {
        "schema_version": "dream/navigation-map-inspection-viewpoints/v2",
        "frame_id": "navigation_map",
        "bundle_id": "g1_reviewed_coarse_20260812_rev0002",
        "navigation_map": {
            "map_id": automatic["map_id"],
            "content_sha256": automatic["map"]["content_sha256"],
            "frame_id": "map",
        },
        "requirements": {"table_1": 2, "table_2": 1},
        "operator_reviewed": True,
        "viewpoints": {
            object_id: [
                {
                    "viewpoint_id": f"{object_id}::navigation_fixed_{index:02d}",
                    "navigation_goal_xyt": item["goal_xyt"],
                    "fixed_orientation": True,
                }
                for index, item in enumerate(items, start=1)
            ]
            for object_id, items in grouped.items()
        },
    }
    viewpoint_path = tmp_path / "navigation_map_viewpoints.yaml"
    viewpoint_path.write_text(yaml.safe_dump(viewpoints, sort_keys=False))
    fixed = build_session_navigation_contract(
        bundle_path=BUNDLE,
        lidar_yaml_path=fixture / "lidar_nav_map_latest.yaml",
        lidar_pgm_path=fixture / "lidar_nav_map_latest.pgm",
        lidar_metadata_path=fixture / "lidar_nav_map_latest.json",
        relocalization_path=fixture / "relocalization_result.json",
        keepouts_path=fixture / "keepouts.yaml",
        reviewed_viewpoints_path=viewpoint_path,
        output_dir=tmp_path / "fixed",
        session_id="navigation-map-fixed",
        object_order=("table_1", "table_2"),
        object_view_counts={"table_1": 2, "table_2": 1},
        robot_radius_m=0.30,
    )
    assert fixed["ok"] is True
    assert fixed["reviewed_inspection_viewpoints"]["mode"] == (
        "operator_reviewed_navigation_map_fixed_pose"
    )
    expected = [
        item["goal_xyt"]
        for object_id in ("table_1", "table_2")
        for item in grouped[object_id]
    ]
    assert np.allclose(
        [item["goal_xyt"] for item in fixed["inspection_queue"]["queue"]],
        expected,
    )


def test_navigation_map_bound_fixed_poses_reject_a_different_map(
    tmp_path: Path,
) -> None:
    fixture = prepare_fixture(tmp_path / "fixture")
    viewpoints = {
        "schema_version": "dream/navigation-map-inspection-viewpoints/v2",
        "frame_id": "navigation_map",
        "bundle_id": "g1_reviewed_coarse_20260812_rev0002",
        "navigation_map": {
            "map_id": "old-map",
            "content_sha256": "0" * 64,
            "frame_id": "map",
        },
        "requirements": {"table_1": 2, "table_2": 1},
        "operator_reviewed": True,
        "viewpoints": {
            "table_1": [
                {
                    "viewpoint_id": f"table_1::navigation_fixed_{index:02d}",
                    "navigation_goal_xyt": [-13.0 + index, -2.0, 0.0],
                    "fixed_orientation": True,
                }
                for index in (1, 2)
            ],
            "table_2": [
                {
                    "viewpoint_id": "table_2::navigation_fixed_01",
                    "navigation_goal_xyt": [1.0, 2.0, 0.0],
                    "fixed_orientation": True,
                }
            ],
        },
    }
    viewpoint_path = tmp_path / "wrong_map.yaml"
    viewpoint_path.write_text(yaml.safe_dump(viewpoints, sort_keys=False))
    contract = build_session_navigation_contract(
        bundle_path=BUNDLE,
        lidar_yaml_path=fixture / "lidar_nav_map_latest.yaml",
        lidar_pgm_path=fixture / "lidar_nav_map_latest.pgm",
        lidar_metadata_path=fixture / "lidar_nav_map_latest.json",
        relocalization_path=fixture / "relocalization_result.json",
        keepouts_path=fixture / "keepouts.yaml",
        reviewed_viewpoints_path=viewpoint_path,
        output_dir=tmp_path / "wrong-map-output",
        session_id="wrong-map",
        object_order=("table_1", "table_2"),
        object_view_counts={"table_1": 2, "table_2": 1},
        robot_radius_m=0.30,
    )
    assert contract["ok"] is False
    assert contract["gates"]["fixed_viewpoints_navigation_map_matches"] is False
    assert any(
        item.get("reason")
        == "operator_viewpoints_bound_to_different_navigation_map"
        for item in contract["inspection_queue"]["blocked_objects"]
    )


def test_uncommitted_fixed_pose_review_is_rejected(tmp_path: Path) -> None:
    fixture = prepare_fixture(tmp_path / "fixture")
    viewpoint_path = tmp_path / "uncommitted.yaml"
    viewpoint_path.write_text(
        yaml.safe_dump(
            {
                "schema_version": "dream/reviewed-inspection-viewpoints/v1",
                "frame_id": "reviewed_map",
                "bundle_id": "g1_reviewed_coarse_20260812_rev0002",
                "requirements": {"table_1": 2, "table_2": 1},
                "operator_reviewed": False,
                "viewpoints": {"table_1": [], "table_2": []},
            }
        )
    )
    with pytest.raises(ValueError, match="operator_reviewed is not true"):
        build_session_navigation_contract(
            bundle_path=BUNDLE,
            lidar_yaml_path=fixture / "lidar_nav_map_latest.yaml",
            lidar_pgm_path=fixture / "lidar_nav_map_latest.pgm",
            lidar_metadata_path=fixture / "lidar_nav_map_latest.json",
            relocalization_path=fixture / "relocalization_result.json",
            keepouts_path=fixture / "keepouts.yaml",
            reviewed_viewpoints_path=viewpoint_path,
            output_dir=tmp_path / "blocked",
            session_id="uncommitted-fixed-source",
            object_order=("table_1", "table_2"),
            object_view_counts={"table_1": 2, "table_2": 1},
            robot_radius_m=0.30,
        )


def test_unknown_cells_are_never_promoted_to_free(tmp_path: Path) -> None:
    fixture = prepare_fixture(tmp_path / "fixture")
    image = cv2.imread(str(fixture / "lidar_nav_map_latest.pgm"), cv2.IMREAD_GRAYSCALE)
    image[20:35, 20:35] = 205
    cv2.imwrite(str(fixture / "lidar_nav_map_latest.pgm"), image)
    contract = build_session_navigation_contract(
        bundle_path=BUNDLE,
        lidar_yaml_path=fixture / "lidar_nav_map_latest.yaml",
        lidar_pgm_path=fixture / "lidar_nav_map_latest.pgm",
        lidar_metadata_path=fixture / "lidar_nav_map_latest.json",
        relocalization_path=fixture / "relocalization_result.json",
        keepouts_path=fixture / "keepouts.yaml",
        output_dir=tmp_path / "output",
        session_id="unknown-test",
        robot_radius_m=0.30,
    )
    result = cv2.imread(
        str(tmp_path / "output/session_navigation_map.pgm"), cv2.IMREAD_GRAYSCALE
    )
    assert np.all(result[20:35, 20:35] == 205)
    assert contract["map"]["unknown_promoted_to_free_cells"] == 0


def test_real_snapshot_staleness_is_rejected_before_restamping(tmp_path: Path) -> None:
    fixture = prepare_fixture(tmp_path / "fixture")
    metadata_path = fixture / "lidar_nav_map_latest.json"
    metadata = json.loads(metadata_path.read_text())
    metadata.pop("synthetic", None)
    metadata.update(
        {
            "pose_age_sec": 0.05,
            "map_updated_at": datetime.now().astimezone().isoformat(),
        }
    )
    metadata_path.write_text(json.dumps(metadata))
    stale = time.time() - 10.0
    os.utime(metadata_path, (stale, stale))
    with pytest.raises(ValueError, match="snapshot is stale"):
        build_session_navigation_contract(
            bundle_path=BUNDLE,
            lidar_yaml_path=fixture / "lidar_nav_map_latest.yaml",
            lidar_pgm_path=fixture / "lidar_nav_map_latest.pgm",
            lidar_metadata_path=metadata_path,
            relocalization_path=fixture / "relocalization_result.json",
            keepouts_path=fixture / "keepouts.yaml",
            output_dir=tmp_path / "output",
            session_id="stale-source-test",
            robot_radius_m=0.30,
        )


def test_stationary_map_geometry_timestamp_does_not_expire_live_pose(
    tmp_path: Path,
) -> None:
    fixture = prepare_fixture(tmp_path / "fixture")
    metadata_path = fixture / "lidar_nav_map_latest.json"
    metadata = json.loads(metadata_path.read_text())
    metadata.pop("synthetic", None)
    metadata.update(
        {
            "pose_age_sec": 0.05,
            # The exporter changes this only when map geometry changes.  A
            # stationary robot can therefore have a current pose with an old
            # geometry timestamp, which must not tear down the live mission.
            "map_updated_at": (
                datetime.now().astimezone() - timedelta(minutes=5)
            ).isoformat(),
        }
    )
    metadata_path.write_text(json.dumps(metadata))
    contract = build_session_navigation_contract(
        bundle_path=BUNDLE,
        lidar_yaml_path=fixture / "lidar_nav_map_latest.yaml",
        lidar_pgm_path=fixture / "lidar_nav_map_latest.pgm",
        lidar_metadata_path=metadata_path,
        relocalization_path=fixture / "relocalization_result.json",
        keepouts_path=fixture / "keepouts.yaml",
        output_dir=tmp_path / "output",
        session_id="stationary-live-pose-test",
        robot_radius_m=0.30,
    )
    freshness = contract["map"]["source_freshness"]
    assert freshness["ok"] is True
    assert freshness["map_geometry_changed_age_sec"] > 250.0
    assert freshness["map_geometry_timestamp_is_liveness_authority"] is False


def test_target_outside_session_map_blocks_strict_order(tmp_path: Path) -> None:
    fixture = prepare_fixture(tmp_path / "fixture")
    image = np.full((100, 100), 254, dtype=np.uint8)
    image[[0, -1], :] = 0
    image[:, [0, -1]] = 0
    cv2.imwrite(str(fixture / "lidar_nav_map_latest.pgm"), image)
    metadata = json.loads((fixture / "lidar_nav_map_latest.json").read_text())
    metadata.update({"width": 100, "height": 100, "origin": [-4.0, -4.0, 0.0], "robot_xyt": [-3.0, -3.0, 0.0]})
    (fixture / "lidar_nav_map_latest.json").write_text(json.dumps(metadata))
    (fixture / "lidar_nav_map_latest.yaml").write_text(
        yaml.safe_dump(
            {
                "image": "lidar_nav_map_latest.pgm",
                "resolution": 0.05,
                "origin": [-4.0, -4.0, 0.0],
            }
        )
    )
    contract = build_session_navigation_contract(
        bundle_path=BUNDLE,
        lidar_yaml_path=fixture / "lidar_nav_map_latest.yaml",
        lidar_pgm_path=fixture / "lidar_nav_map_latest.pgm",
        lidar_metadata_path=fixture / "lidar_nav_map_latest.json",
        relocalization_path=fixture / "relocalization_result.json",
        keepouts_path=fixture / "keepouts.yaml",
        output_dir=tmp_path / "output",
        session_id="outside-test",
        robot_radius_m=0.20,
    )
    assert contract["ok"] is False
    blocked = contract["inspection_queue"]["blocked_objects"]
    assert {item["object_id"] for item in blocked} >= {"table_1", "table_2"}
    assert contract["gates"]["all_ordered_targets_have_routes"] is False


def test_consumer_goal_advances_from_big_table_to_small_table(tmp_path: Path) -> None:
    fixture = prepare_fixture(tmp_path / "fixture")
    output = tmp_path / "output"
    consumer = tmp_path / "consumer"
    command = [
        "/home/dream/miniforge3/envs/dream/bin/python",
        str(ROOT / "tools/g1_reviewed_session_navigation_bridge.py"),
        "--bundle", str(BUNDLE),
        "--lidar-map-yaml", str(fixture / "lidar_nav_map_latest.yaml"),
        "--lidar-map-pgm", str(fixture / "lidar_nav_map_latest.pgm"),
        "--lidar-map-json", str(fixture / "lidar_nav_map_latest.json"),
        "--relocalization-result", str(fixture / "relocalization_result.json"),
        "--keepouts", str(fixture / "keepouts.yaml"),
        "--output-dir", str(output),
        "--consumer-output-dir", str(consumer),
        "--session-id", "consumer-test",
        "--robot-radius-m", "0.30",
    ]
    subprocess.run(command, check=True, capture_output=True, text=True)
    first = json.loads((consumer / "session_navigation_goal_latest.json").read_text())
    assert first["target_object"]["object_id"] == "table_1"
    assert first["multiview_inspection"]["viewpoint_id"].endswith("01")
    (consumer / "inspection_multiview_progress.json").write_text(
        json.dumps(
            {
                "schema_version": "dream/multiview-inspection-progress/v1",
                "fixtures": {
                    "table_1": {
                        "completed_viewpoint_ids": ["table_1::session_view_01"],
                    }
                },
            }
        )
    )
    subprocess.run(command, check=True, capture_output=True, text=True)
    second = json.loads((consumer / "session_navigation_goal_latest.json").read_text())
    assert second["target_object"]["object_id"] == "table_2"
    assert second["multiview_inspection"]["viewpoint_id"].endswith("01")


def test_watch_keeps_one_immutable_mission_map_while_queue_advances(
    tmp_path: Path,
) -> None:
    fixture = prepare_fixture(tmp_path / "fixture")
    output = tmp_path / "output"
    consumer = tmp_path / "consumer"
    command = [
        "/home/dream/miniforge3/envs/dream/bin/python",
        str(ROOT / "tools/g1_reviewed_session_navigation_bridge.py"),
        "--bundle", str(BUNDLE),
        "--lidar-map-yaml", str(fixture / "lidar_nav_map_latest.yaml"),
        "--lidar-map-pgm", str(fixture / "lidar_nav_map_latest.pgm"),
        "--lidar-map-json", str(fixture / "lidar_nav_map_latest.json"),
        "--relocalization-result", str(fixture / "relocalization_result.json"),
        "--keepouts", str(fixture / "keepouts.yaml"),
        "--output-dir", str(output),
        "--consumer-output-dir", str(consumer),
        "--session-id", "immutable-watch",
        "--robot-radius-m", "0.30",
        "--transport-mode", "contract-only",
        "--watch",
        "--watch-interval-sec", "0.1",
        "--duration-sec", "1.2",
    ]
    process = subprocess.Popen(command, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
    deadline = time.monotonic() + 5.0
    while time.monotonic() < deadline and not (
        output / "perception_navigation_contract.json"
    ).is_file():
        time.sleep(0.05)
    initial = json.loads(
        (output / "perception_navigation_contract.json").read_text()
    )
    original_hash = initial["map"]["content_sha256"]
    image = cv2.imread(str(fixture / "lidar_nav_map_latest.pgm"), cv2.IMREAD_GRAYSCALE)
    image[10:15, 10:15] = 0
    cv2.imwrite(str(fixture / "lidar_nav_map_latest.pgm"), image)
    process.communicate(timeout=5.0)
    assert process.returncode == 0
    final = json.loads(
        (output / "perception_navigation_contract.json").read_text()
    )
    status = json.loads((output / "transport_summary.json").read_text())
    assert final["map"]["content_sha256"] == original_hash
    assert status["mission_map_rebuilds"] == 0
    assert status["live_pose_refreshes"] >= 1
