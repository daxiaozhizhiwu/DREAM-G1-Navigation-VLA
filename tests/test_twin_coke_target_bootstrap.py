from __future__ import annotations

import json
import importlib.util
from pathlib import Path
import subprocess
import sys

import cv2
import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from dream.twin.coke_target_bootstrap import (
    BOOTSTRAP_FRAME_SCHEMA_VERSION,
    CokeBootstrapCandidate,
    array_sha256,
    exclude_masks_from_depth,
    load_bootstrap_frame,
    projected_mesh_mask,
    validate_coke_bootstrap,
)
from dream.twin.coke_can_validation_demo import coke_can_object_configs


ROOT = Path(__file__).resolve().parents[1]

SOURCE_SPEC = importlib.util.spec_from_file_location(
    "operation_rgbd_source_for_test",
    ROOT / "tools" / "run_identical_bottle_rgbd_source.py",
)
assert SOURCE_SPEC is not None and SOURCE_SPEC.loader is not None
SOURCE_MODULE = importlib.util.module_from_spec(SOURCE_SPEC)
SOURCE_SPEC.loader.exec_module(SOURCE_MODULE)

SERVICE_SPEC = importlib.util.spec_from_file_location(
    "g1_foundationpose_service_for_test",
    ROOT / "tools" / "run_g1_foundationpose_operation_service.py",
)
assert SERVICE_SPEC is not None and SERVICE_SPEC.loader is not None
SERVICE_MODULE = importlib.util.module_from_spec(SERVICE_SPEC)
SERVICE_SPEC.loader.exec_module(SERVICE_MODULE)

SUPPORT_SPEC = importlib.util.spec_from_file_location(
    "g1_visual_support_service_for_test",
    ROOT / "tools" / "run_g1_visual_support_surface_service.py",
)
assert SUPPORT_SPEC is not None and SUPPORT_SPEC.loader is not None
SUPPORT_MODULE = importlib.util.module_from_spec(SUPPORT_SPEC)
SUPPORT_SPEC.loader.exec_module(SUPPORT_MODULE)


def test_many_targets_are_scheduled_fairly_without_unbounded_frame_work() -> None:
    targets = [
        ({"object_id": f"can_{index:02d}"}, np.zeros((1, 1), dtype=bool))
        for index in range(12)
    ]
    cursor = 0
    seen: list[str] = []
    for _ in range(4):
        selected, cursor = SERVICE_MODULE.select_round_robin_targets(
            targets,
            cursor=cursor,
            maximum_per_frame=3,
        )
        assert len(selected) == 3
        seen.extend(str(target["object_id"]) for target, _mask in selected)
    assert seen == [f"can_{index:02d}" for index in range(12)]
    assert cursor == 0


def test_human_hand_recovery_rejects_merged_large_depth_component() -> None:
    from dream.twin.identical_pose_validation_demo import DepthInstanceProposal

    proposal = DepthInstanceProposal(
        mask=np.ones((360, 640), dtype=bool),
        centroid_camera_m=(0.0, 0.0, 1.0),
        centroid_world_m=(0.0, 0.0, 0.9),
        bbox_xywh=(0, 15, 496, 262),
        pixels=78828,
        world_extent_m=(0.72, 0.38, 0.44),
    )
    rejection = SERVICE_MODULE.recovery_proposal_rejection(
        proposal,
        image_width=640,
        image_height=360,
        maximum_area_ratio=0.08,
        maximum_width_ratio=0.30,
        maximum_height_ratio=0.55,
        maximum_world_span_m=0.24,
    )
    assert rejection == "proposal_image_area_too_large"


def test_human_hand_recovery_accepts_can_sized_depth_component() -> None:
    from dream.twin.identical_pose_validation_demo import DepthInstanceProposal

    proposal = DepthInstanceProposal(
        mask=np.ones((45, 28), dtype=bool),
        centroid_camera_m=(0.0, 0.0, 1.0),
        centroid_world_m=(0.0, 0.0, 0.9),
        bbox_xywh=(210, 120, 28, 45),
        pixels=910,
        world_extent_m=(0.065, 0.061, 0.105),
    )
    assert (
        SERVICE_MODULE.recovery_proposal_rejection(
            proposal,
            image_width=640,
            image_height=360,
            maximum_area_ratio=0.08,
            maximum_width_ratio=0.30,
            maximum_height_ratio=0.55,
            maximum_world_span_m=0.24,
        )
        is None
    )


def test_camera_depth_gate_accepts_pose_on_current_can_depth() -> None:
    depth = np.full((360, 640), 1.4, dtype=np.float32)
    depth[165:196, 305:336] = 0.67
    K = np.asarray([[600.0, 0.0, 320.0], [0.0, 600.0, 180.0], [0.0, 0.0, 1.0]])
    camera_T_object = np.eye(4, dtype=np.float64)
    camera_T_object[:3, 3] = [0.0, 0.0, 0.62]
    rejection, details = SERVICE_MODULE.camera_pose_depth_rejection(
        camera_T_object,
        np.asarray([0.0, 0.0, 0.05]),
        K,
        depth,
        maximum_depth_residual_m=0.10,
        patch_radius_px=8,
    )
    assert rejection is None
    assert details["depth_residual_m"] == pytest.approx(0.0, abs=1.0e-5)


def test_camera_depth_gate_rejects_smooth_tracker_drift_and_negative_depth() -> None:
    depth = np.full((360, 640), 0.70, dtype=np.float32)
    K = np.asarray([[600.0, 0.0, 320.0], [0.0, 600.0, 180.0], [0.0, 0.0, 1.0]])
    drifted = np.eye(4, dtype=np.float64)
    drifted[:3, 3] = [0.0, 0.0, 1.25]
    rejection, details = SERVICE_MODULE.camera_pose_depth_rejection(
        drifted, np.asarray([0.0, 0.0, 0.05]), K, depth
    )
    assert rejection == "projected_pose_depth_inconsistent"
    assert details["depth_residual_m"] > 0.5

    behind = np.eye(4, dtype=np.float64)
    behind[:3, 3] = [0.0, 0.0, -0.4]
    rejection, _ = SERVICE_MODULE.camera_pose_depth_rejection(
        behind, np.asarray([0.0, 0.0, 0.05]), K, depth
    )
    assert rejection == "predicted_object_behind_or_outside_rgbd_range"


def test_red_coke_recovery_finds_two_current_instances_and_ignores_speckles() -> None:
    rgb = np.zeros((360, 640, 3), dtype=np.uint8)
    rgb[80:175, 180:238] = [210, 20, 20]
    rgb[65:160, 330:390] = [220, 25, 25]
    rgb[10:14, 10:14] = [255, 0, 0]
    depth = np.full((360, 640), 0.75, dtype=np.float32)
    proposals = SERVICE_MODULE.red_coke_instance_masks(rgb, depth)
    assert len(proposals) == 2
    centers = sorted(item["centroid_uv"][0] for item in proposals)
    assert centers[0] == pytest.approx(208.5, abs=2.0)
    assert centers[1] == pytest.approx(359.5, abs=2.0)


def test_color_instance_assignment_follows_previous_projection_not_id_order() -> None:
    proposals = [
        {"centroid_uv": [105.0, 140.0]},
        {"centroid_uv": [315.0, 145.0]},
    ]
    assignment, distances = SERVICE_MODULE.associate_color_proposals(
        ["can_left_at_bootstrap", "can_right_at_bootstrap"],
        {
            # The cans crossed in image space. Persistent identity must follow
            # its previous projected pose instead of the original ID order.
            "can_left_at_bootstrap": np.asarray([310.0, 145.0]),
            "can_right_at_bootstrap": np.asarray([110.0, 140.0]),
        },
        proposals,
        maximum_distance_px=70.0,
    )
    assert assignment == {
        "can_left_at_bootstrap": 1,
        "can_right_at_bootstrap": 0,
    }
    assert max(distances.values()) == pytest.approx(5.0)


def test_current_red_bootstrap_assigns_two_ids_once_left_to_right() -> None:
    proposals = [
        {"centroid_uv": [350.0, 150.0]},
        {"centroid_uv": [180.0, 145.0]},
    ]
    assignment, _distances = SERVICE_MODULE.associate_color_proposals(
        ["coke_can_001", "coke_can_002"],
        {},
        proposals,
        maximum_distance_px=70.0,
        ordered_bootstrap_object_ids=["coke_can_001", "coke_can_002"],
    )
    assert assignment == {"coke_can_001": 1, "coke_can_002": 0}


def test_current_red_bootstrap_waits_for_three_complete_separated_frames() -> None:
    proposals = [
        {"centroid_uv": [200.0, 130.0]},
        {"centroid_uv": [420.0, 132.0]},
    ]
    previous = None
    streak = 0
    for expected_ready in (False, False, True):
        ready, streak, previous, rejection = (
            SERVICE_MODULE.advance_current_red_bootstrap_confirmation(
                proposals,
                expected_instances=2,
                previous_centroids=previous,
                current_streak=streak,
                minimum_separation_px=100.0,
                maximum_centroid_jitter_px=20.0,
                required_frames=3,
            )
        )
        assert ready is expected_ready
        assert rejection is None


def test_current_red_bootstrap_rejects_split_regions_from_one_can() -> None:
    ready, streak, previous, rejection = (
        SERVICE_MODULE.advance_current_red_bootstrap_confirmation(
            [
                {"centroid_uv": [415.0, 150.0]},
                {"centroid_uv": [455.0, 145.0]},
            ],
            expected_instances=2,
            previous_centroids=None,
            current_streak=0,
            minimum_separation_px=100.0,
            maximum_centroid_jitter_px=20.0,
            required_frames=3,
        )
    )
    assert not ready
    assert streak == 0
    assert previous is None
    assert rejection == "bootstrap_instances_too_close"


def test_non_vlm_tracking_overlay_records_live_masks(tmp_path: Path) -> None:
    rgb = np.zeros((120, 200, 3), dtype=np.uint8)
    mask = np.zeros((120, 200), dtype=bool)
    mask[30:90, 70:110] = True
    output = tmp_path / "tracking_overlay_latest.png"
    SERVICE_MODULE.write_red_tracking_overlay(
        rgb,
        [
            {
                "mask": mask,
                "bbox_xywh": [70, 30, 40, 60],
                "median_depth_m": 0.75,
                "centroid_uv": [89.5, 59.5],
            }
        ],
        {"coke_can_001": 0},
        output,
    )
    image = cv2.imread(str(output))
    assert image is not None
    assert image.shape == rgb.shape
    assert np.count_nonzero(image) > 0


def test_color_assignment_never_reuses_one_proposal_for_two_tracks() -> None:
    assignment, _distances = SERVICE_MODULE.associate_color_proposals(
        ["can_1", "can_2"],
        {"can_1": np.asarray([200.0, 100.0]), "can_2": np.asarray([201.0, 100.0])},
        [{"centroid_uv": [200.5, 100.0]}],
        maximum_distance_px=70.0,
    )
    assert len(assignment) == 1
    assert len(set(assignment.values())) == 1


def test_metric_mask_axis_corrects_sideways_pose_without_forcing_world_upright() -> None:
    depth = np.full((360, 640), 0.72, dtype=np.float32)
    mask = np.zeros_like(depth, dtype=bool)
    mask[80:190, 300:338] = True
    K = np.asarray(
        [[600.0, 0.0, 320.0], [0.0, 600.0, 180.0], [0.0, 0.0, 1.0]],
        dtype=np.float64,
    )
    measured_axis, report = SERVICE_MODULE.mask_principal_axis_camera(mask, depth, K)
    sideways = np.eye(4, dtype=np.float64)
    sideways[:3, :3] = np.asarray(
        [[0.0, 0.0, 1.0], [0.0, 1.0, 0.0], [-1.0, 0.0, 0.0]],
        dtype=np.float64,
    )
    corrected, correction_deg = SERVICE_MODULE.align_object_z_to_measured_axis(
        sideways, measured_axis
    )
    assert report["principal_to_secondary_ratio"] > 1.6
    assert abs(float(np.dot(corrected[:3, 2], measured_axis))) > 0.999
    assert correction_deg > 45.0
    # The measured axis is camera-relative and tilted; the helper does not
    # force it to a hard-coded world vertical direction.
    assert abs(float(measured_axis[2])) < 0.25


def test_bootstrap_axis_sign_uses_gravity_once_and_preserves_mesh_center() -> None:
    inverted = np.eye(4, dtype=np.float64)
    inverted[:3, :3] = np.diag([1.0, -1.0, -1.0])
    inverted[:3, 3] = [0.0, 0.0, 0.80]
    model_center = np.asarray([0.0, 0.0, 0.048])
    original_center = inverted[:3, :3] @ model_center + inverted[:3, 3]

    corrected, _angle = SERVICE_MODULE.align_object_z_to_measured_axis(
        inverted,
        np.asarray([0.0, 0.0, -1.0]),
        preferred_axis_camera=np.asarray([0.0, 0.0, 1.0]),
        model_center_m=model_center,
    )

    corrected_center = corrected[:3, :3] @ model_center + corrected[:3, 3]
    assert corrected[2, 2] > 0.999
    assert np.allclose(corrected_center, original_center)
    assert corrected[2, 3] == pytest.approx(0.704)


def test_axis_continuity_can_retain_a_real_upside_down_pose() -> None:
    inverted = np.eye(4, dtype=np.float64)
    inverted[:3, :3] = np.diag([1.0, -1.0, -1.0])
    corrected, _angle = SERVICE_MODULE.align_object_z_to_measured_axis(
        inverted,
        np.asarray([0.0, 0.0, 1.0]),
        preferred_axis_camera=np.asarray([0.0, 0.0, -1.0]),
        model_center_m=np.asarray([0.0, 0.0, 0.048]),
    )
    assert corrected[2, 2] < -0.999


def test_bootstrap_origin_contact_is_fixed_local_transform_not_z_clamp() -> None:
    initial = np.eye(4, dtype=np.float64)
    initial[:3, 3] = [-0.7, 0.1, 0.838]
    offset = SERVICE_MODULE.bootstrap_local_z_origin_offset(
        initial, support_z_m=0.79, maximum_correction_m=0.12
    )
    assert offset == pytest.approx(-0.048)
    placed = SERVICE_MODULE.apply_local_z_origin_offset(initial, offset)
    assert placed[2, 3] == pytest.approx(0.79)

    sideways = np.eye(4, dtype=np.float64)
    sideways[:3, :3] = np.asarray(
        [[0.0, 0.0, 1.0], [0.0, 1.0, 0.0], [-1.0, 0.0, 0.0]]
    )
    sideways[:3, 3] = [-0.6, 0.1, 1.05]
    moved = SERVICE_MODULE.apply_local_z_origin_offset(sideways, offset)
    # The fixed correction rotates with the can: it shifts X when sideways and
    # leaves measured Z=1.05 untouched. This is not support-plane snapping.
    assert moved[0, 3] == pytest.approx(-0.648)
    assert moved[2, 3] == pytest.approx(1.05)


def test_support_contact_confirms_stationary_can_then_releases_on_lift() -> None:
    gate = SERVICE_MODULE.SupportContactStabilizer(
        support_z_m=0.79,
        center_xy_m=(-0.735, -0.02),
        radius_m=0.45,
        confirmation_frames=3,
    )
    bounds = np.asarray([[-0.029, -0.029, 0.0], [0.029, 0.029, 0.096]])
    pose = np.eye(4)
    pose[:3, 3] = [-0.70, 0.0, 0.805]
    for expected in (
        "support_contact_candidate",
        "support_contact_candidate",
        "on_support_contact_confirmed",
    ):
        corrected, state, _lowest, _correction = gate.update(pose, bounds)
        assert state == expected
    assert corrected[2, 3] == pytest.approx(0.79)

    lifted = pose.copy()
    lifted[2, 3] = 0.84
    corrected, state, _lowest, correction = gate.update(lifted, bounds)
    assert state == "airborne_or_off_support"
    assert correction == 0.0
    assert corrected[2, 3] == pytest.approx(0.84)


def test_support_contact_uses_lowest_mesh_point_for_sideways_can() -> None:
    gate = SERVICE_MODULE.SupportContactStabilizer(
        support_z_m=0.79,
        center_xy_m=(-0.735, -0.02),
        radius_m=0.45,
        confirmation_frames=2,
    )
    bounds = np.asarray([[-0.029, -0.029, 0.0], [0.029, 0.029, 0.096]])
    sideways = np.eye(4)
    sideways[:3, :3] = np.asarray(
        [[0.0, 0.0, 1.0], [0.0, 1.0, 0.0], [-1.0, 0.0, 0.0]]
    )
    sideways[:3, 3] = [-0.70, 0.0, 0.815]
    gate.update(sideways, bounds)
    corrected, state, _lowest, _correction = gate.update(sideways, bounds)
    assert state == "on_support_contact_confirmed"
    assert SERVICE_MODULE.SupportContactStabilizer.transformed_lowest_z(
        corrected, bounds
    ) == pytest.approx(0.79)


def test_rgbd_mask_contact_can_recover_from_foundationpose_height_drift() -> None:
    gate = SERVICE_MODULE.SupportContactStabilizer(
        support_z_m=0.79,
        center_xy_m=(-0.735, -0.02),
        radius_m=0.45,
        confirmation_frames=3,
    )
    bounds = np.asarray([[-0.029, -0.029, 0.0], [0.029, 0.029, 0.096]])
    drifted = np.eye(4)
    drifted[:3, 3] = [-0.70, 0.0, 0.845]
    for _ in range(3):
        corrected, state, _raw, _correction = gate.update(
            drifted, bounds, observed_lowest_z_m=0.800
        )
    assert state == "on_support_contact_confirmed"
    corrected, state, _raw, _correction = gate.update(
        drifted, bounds, observed_lowest_z_m=0.800
    )
    assert corrected[2, 3] == pytest.approx(0.79)

    corrected, state, _raw, correction = gate.update(
        drifted, bounds, observed_lowest_z_m=0.87
    )
    assert state == "airborne_or_off_support"
    assert correction == 0.0


def test_observed_mask_lowest_height_uses_aligned_metric_depth() -> None:
    depth = np.full((60, 80), 0.79, dtype=np.float32)
    mask = np.zeros((60, 80), dtype=bool)
    mask[10:50, 20:60] = True
    K = np.asarray([[100.0, 0.0, 40.0], [0.0, 100.0, 30.0], [0.0, 0.0, 1.0]])
    assert SERVICE_MODULE.observed_mask_lowest_map_z(
        mask, depth, K, np.eye(4)
    ) == pytest.approx(0.79)


def test_static_supported_pose_latches_upright_on_table() -> None:
    candidate = np.eye(4, dtype=np.float64)
    candidate[:3, :3] = np.asarray(
        [[0.0, -1.0, 0.0], [0.0, 0.0, -1.0], [1.0, 0.0, 0.0]],
        dtype=np.float64,
    )
    candidate[:3, 3] = [-0.65, -0.14, 0.94]
    surface = {
        "center_xy_m": [-0.77, -0.04],
        "footprint_shape": "circle",
        "radius_m": 0.33,
        "size_xy_m": [0.66, 0.66],
        "surface_z_m": 0.80,
    }
    latched, correction, policy = SERVICE_MODULE.stabilize_static_supported_pose(
        candidate, surface, None
    )
    assert np.allclose(latched[:3, :3], np.eye(3))
    assert np.allclose(latched[:2, 3], candidate[:2, 3])
    assert latched[2, 3] == pytest.approx(0.80)
    assert correction == pytest.approx(0.14)
    assert policy == "latched_on_support_upright_axial"

    jumped = candidate.copy()
    jumped[:3, 3] = [3.47, -2.93, -0.20]
    held, displacement, policy = SERVICE_MODULE.stabilize_static_supported_pose(
        jumped, surface, latched
    )
    assert np.allclose(held, latched)
    assert displacement > 4.0
    assert policy == "held_static_latch"


def test_static_supported_pose_rejects_bad_first_location() -> None:
    candidate = np.eye(4, dtype=np.float64)
    candidate[:3, 3] = [3.0, 2.0, 0.8]
    surface = {
        "center_xy_m": [0.0, 0.0],
        "footprint_shape": "rectangle",
        "size_xy_m": [0.6, 0.6],
        "surface_z_m": 0.8,
    }
    with pytest.raises(ValueError, match="outside_support_footprint"):
        SERVICE_MODULE.stabilize_static_supported_pose(candidate, surface, None)


def test_static_map_latch_is_reexpressed_in_current_camera_frame() -> None:
    map_T_camera = np.eye(4, dtype=np.float64)
    map_T_camera[:3, 3] = [1.0, -2.0, 0.5]
    map_T_object = np.eye(4, dtype=np.float64)
    map_T_object[:3, 3] = [1.4, -1.8, 0.8]

    camera_T_object = SERVICE_MODULE.static_camera_pose_from_map_latch(
        map_T_camera, map_T_object
    )

    assert np.allclose(map_T_camera @ camera_T_object, map_T_object)
    assert np.allclose(camera_T_object[:3, 3], [0.4, 0.2, 0.3])


def test_live_fine_inspection_waits_for_first_map_object_state() -> None:
    inspection = (ROOT / "tools/run_g1_local_inspection.py").read_text(
        encoding="utf-8"
    )
    service = (
        ROOT / "tools/run_g1_foundationpose_operation_service.py"
    ).read_text(encoding="utf-8")
    launcher = (ROOT / "tools/run_g1_fine_inspection_demo.sh").read_text(
        encoding="utf-8"
    )
    assert "wait_foundationpose_initial_state(" in inspection
    assert "map_state_estimates_by_object" in service
    assert "--require-foundationpose-initial-state" in launcher
    assert (
        "sustained_current_tracking_published_before_viewpoint_release"
        in inspection
    )
    assert "foundationpose_initial_health_ready" in inspection


def test_dynamic_hand_profile_does_not_force_support_pose() -> None:
    launcher = (ROOT / "tools/run_g1_active_object_twin.sh").read_text(
        encoding="utf-8"
    )
    dynamic_block = launcher.split(
        'if [[ "${HUMAN_HAND_OBJECT_MOTION:-0}" == 1 ]]', 1
    )[1].split(
        'if [[ "${STATIC_SUPPORTED_OBJECTS:-0}" == 1 ]]', 1
    )[0]
    assert "--human-hand-object-motion" in dynamic_block
    assert "--hold-tracked-pose-on-recovery-rejection" in dynamic_block
    assert "--clamp-bottom-origin-to-support" not in dynamic_block


def test_fast_two_coke_profile_uses_current_live_masks_and_no_scene_pose_clamp() -> None:
    launcher = (ROOT / "tools/run_g1_two_coke_pose_sync_fast.sh").read_text(
        encoding="utf-8"
    )
    assert "FOUNDATIONPOSE_CURRENT_RED_BOOTSTRAP=1" in launcher
    assert "ENABLE_FOUNDATIONPOSE_DEPTH_RECOVERY=0" in launcher
    assert "CLAMP_BOTTOM_ORIGIN_TO_SUPPORT=0" in launcher
    assert "SNAP_BOTTOM_ORIGIN_TO_SUPPORT=0" in launcher
    assert "STATIC_SUPPORTED_OBJECTS=0" in launcher
    assert "FOUNDATIONPOSE_STATE_MAXIMUM_UPRIGHT_TILT_DEG=0" in launcher
    assert "FOUNDATIONPOSE_STATE_SYMMETRY_EQUIVALENCE=axial_z" in launcher
    assert "FOUNDATIONPOSE_BOOTSTRAP_LEVEL_CAMERA_FROM_RED_AXES=1" in launcher
    assert "ADD_ROUND_TABLE_DEMO=1" in launcher
    assert "TABLE_TOP_Z_DEFAULT=0.787648" in launcher
    assert "FOUNDATIONPOSE_PARENT_ID_OVERRIDE=table_2" in launcher
    assert "-1 0 0 0 0 -1 0 0 0 0 1 0.8" in launcher
    assert 'DIAGNOSTIC_ROOT_PRESENTATION_YAW_VALUE=0' in launcher
    assert 'RGBD_OPERATION_FPS="${RGBD_OPERATION_FPS:-15}"' in launcher
    assert 'VIEWER_CAMERA_POSITION_Y_M="${VIEWER_CAMERA_POSITION_Y_M:-2.20}"' in launcher
    assert 'FOUNDATIONPOSE_TRACKING_ITERATIONS="${FOUNDATIONPOSE_TRACKING_ITERATIONS:-2}"' in launcher
    assert "FOUNDATIONPOSE_SUPPORT_CONTACT_SURFACE_Z_M" in launcher
    assert "FOUNDATIONPOSE_SUPPORT_CONTACT_RELEASE_HEIGHT_M:-0.02" in launcher
    assert "FOUNDATIONPOSE_SUPPORT_CONTACT_RELEASE_RISE_M:-0.004" in launcher
    assert "G1_BASE_TO_ARTICULATION_ROOT_MATRIX" not in launcher
    assert 'G1_TWO_COKE_POSE_MODE="${G1_TWO_COKE_POSE_MODE:-session_odom}"' in launcher
    assert "FOUNDATIONPOSE_ANCHOR_REFERENCE_TO_FIRST_POSE" in launcher
    assert "FOUNDATIONPOSE_ANCHOR_REFERENCE_PLANAR_ONLY" in launcher
    assert "FOUNDATIONPOSE_RUN_LOCAL_RGBD_VISUAL_ODOMETRY" in launcher
    assert 'RGBD_RECENT_FRAME_COUNT="${RGBD_RECENT_FRAME_COUNT:-1200}"' in launcher
    assert 'SAVE_RGBD_FRAMES="${SAVE_RGBD_FRAMES:-0}"' in launcher
    assert 'RGBD_RECEIVER_QUEUE_SIZE="${RGBD_RECEIVER_QUEUE_SIZE:-2}"' in launcher
    assert 'FOUNDATIONPOSE_TRACKING_OVERLAY_EVERY_FRAMES="${FOUNDATIONPOSE_TRACKING_OVERLAY_EVERY_FRAMES:-5}"' in launcher
    assert 'VIEWER_RENDER_HZ="${VIEWER_RENDER_HZ:-24}"' in launcher
    assert "DIAGNOSTIC_ANCHOR_ROOT_PLANAR_TO_FIRST_SAMPLE" in launcher
    assert "session_T_first_reference" not in launcher
    assert "/lidar_odometry/pose_fixed" in launcher
    assert "stationary_robot_base_T_camera_no_odom" not in launcher
    assert 'COLOR_RECOVERY_CONFIRMATION_FRAMES="${COLOR_RECOVERY_CONFIRMATION_FRAMES:-3}"' in launcher
    assert 'COLOR_RECOVERY_MAXIMUM_ASSOCIATION_PX="${COLOR_RECOVERY_MAXIMUM_ASSOCIATION_PX:-90}"' in launcher


def test_auto_recording_waits_for_two_meshes_then_records_one_minute() -> None:
    source = (ROOT / "tools/run_g1_two_coke_auto_recording.py").read_text(
        encoding="utf-8"
    )
    shared = (ROOT / "tools/run_g1_vlm_coke_demo_recording.py").read_text(
        encoding="utf-8"
    )
    shell = (ROOT / "tools/run_g1_two_coke_auto_recording.sh").read_text(
        encoding="utf-8"
    )
    assert "wait_for_mesh_sync(" in source
    assert "minimum_object_z_m" in source
    assert "final_pre_recording_sync" in source
    assert "current_tracking_verified" in shared
    assert "stream_progressed" in shared
    assert "rgbd_visual_odometry_accepted" in shared
    assert 'default=60.0' in source
    assert 'default=20.0' in source
    assert 'vlm_invoked\": False' in source
    assert "motion_command_published\": False" in source
    assert 'environment.setdefault("G1_TWO_COKE_POSE_MODE", "session_odom")' in source
    assert "g1_two_coke_recording_last.env" in source
    assert "RECORD_DURATION_SEC:-60" in shell
    assert "PREPARE_DELAY_SEC:-20" in shell


def test_bootstrap_camera_level_correction_persists_after_registration() -> None:
    service = (
        ROOT / "tools/run_g1_foundationpose_operation_service.py"
    ).read_text(encoding="utf-8")
    persistent = service.split(
        "# This is a one-time estimate of the camera/world orientation,", 1
    )[1].split('record: dict[str, Any] = {', 1)[0]
    assert "bootstrap_camera_level_rotation" in persistent
    assert "@ map_T_camera[:3, :3]" in persistent
    assert "args.anchor_reference_to_first_pose" in persistent


def test_planar_run_local_pose_discards_gait_tilt_and_height() -> None:
    yaw = np.deg2rad(37.0)
    pose = np.eye(4, dtype=np.float64)
    pose[:3, :3] = Rotation.from_euler(
        "xyz", [12.0, -8.0, 37.0], degrees=True
    ).as_matrix()
    pose[:3, 3] = [1.2, -0.7, 0.68]
    planar = SERVICE_MODULE.planar_reference_T_base(pose)
    assert np.allclose(planar[:2, 3], [1.2, -0.7])
    assert planar[2, 3] == pytest.approx(0.0)
    assert np.allclose(planar[2, :3], [0.0, 0.0, 1.0])
    assert np.arctan2(planar[1, 0], planar[0, 0]) == pytest.approx(yaw)


def test_rgbd_visual_odometry_accepts_static_textured_frame() -> None:
    rng = np.random.default_rng(4)
    texture = rng.integers(0, 256, size=(360, 640), dtype=np.uint8)
    rgb = np.repeat(texture[..., None], 3, axis=2)
    depth = np.full((360, 640), 1.4, dtype=np.float32)
    K = np.asarray(
        [[520.0, 0.0, 320.0], [0.0, 520.0, 180.0], [0.0, 0.0, 1.0]]
    )
    tracker = SERVICE_MODULE.RgbdVisualOdometry()
    first, initial = tracker.update(rgb, depth, K, np.eye(4))
    second, tracked = tracker.update(rgb, depth, K, np.eye(4))
    assert initial["status"] == "initialized"
    assert tracked["status"] == "accepted"
    assert tracked["inliers"] >= 25
    assert np.allclose(first, np.eye(4))
    assert np.allclose(second, np.eye(4), atol=1.0e-4)


def test_support_contact_learns_visible_surface_bias_without_chatter() -> None:
    gate = SERVICE_MODULE.SupportContactStabilizer(
        support_z_m=0.79,
        center_xy_m=(0.0, 0.0),
        radius_m=0.5,
        acquire_tolerance_m=0.04,
        release_height_m=0.02,
        release_rise_m=0.004,
        confirmation_frames=3,
    )
    pose = np.eye(4, dtype=np.float64)
    pose[2, 3] = 0.79
    bounds = np.asarray([[-0.03, -0.03, 0.0], [0.03, 0.03, 0.096]])
    states = [
        gate.update(pose, bounds, observed_lowest_z_m=0.812)[1]
        for _ in range(8)
    ]
    assert states[-1] == "on_support_contact_confirmed"
    assert states[-4:] == ["on_support_contact_confirmed"] * 4
    assert gate.observed_support_bias_m == pytest.approx(0.022)


def test_support_contact_relearns_bias_after_lift_and_replacement() -> None:
    gate = SERVICE_MODULE.SupportContactStabilizer(
        support_z_m=0.79,
        center_xy_m=(0.0, 0.0),
        radius_m=0.5,
        acquire_tolerance_m=0.04,
        release_height_m=0.02,
        release_rise_m=0.004,
        confirmation_frames=3,
    )
    pose = np.eye(4, dtype=np.float64)
    pose[2, 3] = 0.79
    bounds = np.asarray([[-0.03, -0.03, 0.0], [0.03, 0.03, 0.096]])
    for _ in range(4):
        gate.update(pose, bounds, observed_lowest_z_m=0.812)
    assert gate.contact is True
    assert gate.observed_support_bias_m == pytest.approx(0.022)
    _, lifted, _, _ = gate.update(
        pose, bounds, observed_lowest_z_m=0.86
    )
    assert lifted == "airborne_or_off_support"
    replacement_states = [
        gate.update(pose, bounds, observed_lowest_z_m=0.847)[1]
        for _ in range(4)
    ]
    assert replacement_states[-1] == "on_support_contact_confirmed"
    assert gate.observed_support_bias_m == pytest.approx(0.057)
    assert (
        gate.update(pose, bounds, observed_lowest_z_m=0.847)[1]
        == "on_support_contact_confirmed"
    )


def test_visibility_loss_publishes_explicit_last_pose_state() -> None:
    source = (
        ROOT / "tools/run_g1_foundationpose_operation_service.py"
    ).read_text(encoding="utf-8")
    assert "TrackingState.OCCLUDED" in source
    assert "TrackingState.LOST" in source
    assert "foundationpose_g1_rgbd_last_pose_hold" in source
    assert "pose_held_due_to_visibility_loss" in source


def test_omnigibson_pool_materializes_all_twelve_unknown_count_cans(
    tmp_path: Path,
) -> None:
    asset = tmp_path / "coke.usda"
    asset.write_text("#usda 1.0\n", encoding="utf-8")
    object_ids = [f"can_{index:02d}" for index in range(12)]
    configs = coke_can_object_configs(object_ids, asset, include_table=False)
    assert [item["name"] for item in configs] == object_ids


def candidate(name: str, x1: int, x2: int, *, y1: int = 100, y2: int = 220):
    mask = np.zeros((360, 640), dtype=bool)
    mask[y1:y2, x1:x2] = True
    return CokeBootstrapCandidate(
        source_id=name,
        class_name="coca cola can",
        confidence=0.9,
        bbox_xyxy=(x1, y1, x2 - 1, y2 - 1),
        mask=mask,
    )


def test_bootstrap_quality_gate_accepts_three_disjoint_complete_instances() -> None:
    depth = np.full((360, 640), 900, dtype=np.uint16)
    report = validate_coke_bootstrap(
        [candidate("a", 90, 130), candidate("b", 290, 330), candidate("c", 490, 530)],
        depth,
    )
    assert report["status"] == "PASS"
    assert report["ground_truth_consumed"] is False
    assert report["candidate_count"] == 3


def test_bootstrap_quality_gate_accepts_dynamic_single_instance() -> None:
    depth = np.full((360, 640), 900, dtype=np.uint16)
    report = validate_coke_bootstrap([candidate("only", 290, 330)], depth)
    assert report["status"] == "PASS"
    assert report["expected_object_count"] == [1, 32]


def test_bootstrap_quality_gate_rejects_clipped_and_overlapping_instances() -> None:
    depth = np.full((360, 640), 900, dtype=np.uint16)
    clipped = candidate("clipped", 0, 40)
    overlap_a = candidate("a", 200, 260)
    overlap_b = candidate("b", 220, 280)
    report = validate_coke_bootstrap([clipped, overlap_a, overlap_b], depth)
    assert report["status"] == "FAIL"
    assert any("frame margin" in reason for reason in report["failure_reasons"])
    assert any("overlap" in reason for reason in report["failure_reasons"])


def test_projected_mesh_mask_and_depth_exclusion_preserve_raw_depth() -> None:
    vertices = np.array(
        [
            [-0.029, -0.029, -0.048],
            [0.029, -0.029, -0.048],
            [0.029, 0.029, -0.048],
            [-0.029, 0.029, -0.048],
            [-0.029, -0.029, 0.048],
            [0.029, -0.029, 0.048],
            [0.029, 0.029, 0.048],
            [-0.029, 0.029, 0.048],
        ],
        dtype=np.float64,
    )
    camera_T_object = np.eye(4)
    camera_T_object[:3, 3] = (0.0, 0.0, 0.8)
    camera_K = np.array([[500.0, 0.0, 320.0], [0.0, 500.0, 180.0], [0.0, 0.0, 1.0]])
    mask = projected_mesh_mask(vertices, camera_T_object, camera_K, (360, 640))
    assert 500 < int(mask.sum()) < 20_000
    raw = np.full((360, 640), 800, dtype=np.uint16)
    filtered, metrics = exclude_masks_from_depth(raw, [mask])
    assert np.all(raw == 800)
    assert np.all(filtered[mask] == 0)
    assert metrics["removed_valid_depth_pixels"] == int(mask.sum())


def test_exact_bootstrap_frame_hash_is_enforced(tmp_path: Path) -> None:
    rgb_bgr = np.zeros((360, 640, 3), dtype=np.uint8)
    rgb_bgr[:, :, 1] = 80
    rgb_rgb = cv2.cvtColor(rgb_bgr, cv2.COLOR_BGR2RGB)
    depth = np.full((360, 640), 1000, dtype=np.uint16)
    intrinsics = np.array([[500.0, 0.0, 320.0], [0.0, 500.0, 180.0], [0.0, 0.0, 1.0]])
    rgb_path = tmp_path / "rgb.png"
    depth_path = tmp_path / "depth.png"
    intrinsics_path = tmp_path / "K.npy"
    assert cv2.imwrite(str(rgb_path), rgb_bgr)
    assert cv2.imwrite(str(depth_path), depth)
    np.save(intrinsics_path, intrinsics)
    config = tmp_path / "targets.json"
    config.write_text(
        json.dumps(
            {
                "initialization_frame": {
                    "schema_version": BOOTSTRAP_FRAME_SCHEMA_VERSION,
                    "rgb_path": rgb_path.name,
                    "depth_path": depth_path.name,
                    "intrinsics_path": intrinsics_path.name,
                    "rgb_array_sha256": array_sha256(rgb_rgb),
                    "depth_array_sha256": array_sha256(depth),
                }
            }
        ),
        encoding="utf-8",
    )
    loaded = load_bootstrap_frame(config, expected_width=640, expected_height=360)
    assert loaded is not None
    assert loaded[1].shape == (360, 640, 3)
    depth[0, 0] = 999
    assert cv2.imwrite(str(depth_path), depth)
    with pytest.raises(ValueError, match="depth_array_sha256 mismatch"):
        load_bootstrap_frame(config, expected_width=640, expected_height=360)


def test_simulated_operation_frame_uses_atomic_live_receiver_layout(tmp_path: Path) -> None:
    rgb = np.zeros((360, 640, 3), dtype=np.uint8)
    rgb[:, :, 0] = 180
    depth_m = np.full((360, 640), 0.9, dtype=np.float32)
    camera_K = np.array(
        [[500.0, 0.0, 320.0], [0.0, 500.0, 180.0], [0.0, 0.0, 1.0]],
        dtype=np.float64,
    )
    world_T_camera = np.eye(4, dtype=np.float64)

    result = SOURCE_MODULE.save_atomic_operation_frame(
        tmp_path,
        seq=17,
        stamp_ns=CHANGE_ME789,
        rgb=rgb,
        depth_m=depth_m,
        camera_K=camera_K,
        world_T_camera=world_T_camera,
    )

    latest = json.loads((tmp_path / "relay_recent/latest.json").read_text())
    frame = Path(latest["frame_dir"])
    assert latest["seq"] == 17
    assert frame == Path(result["frame_dir"])
    assert cv2.imread(str(frame / "rgb.png"), cv2.IMREAD_COLOR).shape == (360, 640, 3)
    saved_depth = cv2.imread(str(frame / "depth.png"), cv2.IMREAD_UNCHANGED)
    assert saved_depth.dtype == np.uint16
    assert np.all(saved_depth == 900)
    assert np.allclose(np.load(frame / "intrinsics.npy"), camera_K)
    metadata = json.loads((frame / "meta.json").read_text())
    assert metadata["frame_contains_object_id"] is False
    assert metadata["frame_contains_instance_mask"] is False
    assert metadata["frame_contains_object_pose"] is False


def test_simulated_stream_matches_g1_operation_boundary_without_object_oracles() -> None:
    intrinsics = np.array(
        [[420.0, 0.0, 320.0], [0.0, 420.0, 180.0], [0.0, 0.0, 1.0]],
        dtype=np.float64,
    )
    map_T_camera = np.eye(4, dtype=np.float64)
    map_T_camera[:3, 3] = (0.4, -0.2, 1.55)
    header = SOURCE_MODULE.production_shaped_operation_header(
        seq=9,
        stamp_ns=1_765_000_000_123_456_789,
        sequence_elapsed_sec=2.0,
        source_wall_elapsed_sec=47.0,
        camera_K=intrinsics,
        world_T_camera=map_T_camera,
        width=640,
        height=360,
    )
    assert header["magic"] == "G1RGBD_COMPRESSED_V1"
    assert header["capture_mode"] == "manipulation_stream"
    assert header["base_pose_frame_id"] == "map"
    assert np.allclose(header["base_pose_matrix"], map_T_camera)
    assert np.allclose(np.asarray(header["camera_info"]["k"]).reshape(3, 3), intrinsics)
    assert header["synthetic"] is True
    forbidden = {"active_object_id", "object_id", "world_T_object", "instance_mask"}
    assert forbidden.isdisjoint(header)


def test_depth_recovery_support_surface_is_fail_closed(tmp_path: Path) -> None:
    diagnostic = tmp_path / "diagnostic.json"
    diagnostic.write_text(
        json.dumps(
            {
                "schema_version": "dream/support-surface/v1",
                "surface_id": "table",
                "frame_id": "map",
                "center_xy_m": [0.0, 0.0],
                "size_xy_m": [1.2, 0.8],
                "surface_z_m": 0.75,
                "readiness": "diagnostic_fixture",
            }
        ),
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="diagnostic support surface rejected"):
        SERVICE_MODULE.load_support_surface(diagnostic, allow_diagnostic=False)
    loaded = SERVICE_MODULE.load_support_surface(diagnostic, allow_diagnostic=True)
    assert loaded["frame_id"] == "map"
    assert loaded["readiness"] == "diagnostic_fixture"

    surveyed = json.loads(diagnostic.read_text(encoding="utf-8"))
    surveyed["readiness"] = "surveyed"
    surveyed_path = tmp_path / "surveyed.json"
    surveyed_path.write_text(json.dumps(surveyed), encoding="utf-8")
    assert SERVICE_MODULE.load_support_surface(
        surveyed_path, allow_diagnostic=False
    )["readiness"] == "surveyed"

    surveyed["size_xy_m"] = [50.0, 0.8]
    unbounded_path = tmp_path / "unbounded.json"
    unbounded_path.write_text(json.dumps(surveyed), encoding="utf-8")
    with pytest.raises(ValueError, match="within"):
        SERVICE_MODULE.load_support_surface(unbounded_path, allow_diagnostic=False)


def test_depth_recovery_accepts_circular_support_surface(tmp_path: Path) -> None:
    support = tmp_path / "round_table.json"
    support.write_text(
        json.dumps(
            {
                "schema_version": "dream/support-surface/v1",
                "surface_id": "round_table_1",
                "frame_id": "map",
                "center_xy_m": [1.0, 2.0],
                "footprint_shape": "circle",
                "radius_m": 0.55,
                "surface_z_m": 0.74,
                "readiness": "surveyed",
            }
        ),
        encoding="utf-8",
    )
    loaded = SERVICE_MODULE.load_support_surface(
        support, allow_diagnostic=False
    )
    assert loaded["footprint_shape"] == "circle"
    assert loaded["radius_m"] == pytest.approx(0.55)
    assert loaded["size_xy_m"] == pytest.approx([1.1, 1.1])


def test_target_specific_vlm_support_replaces_wrong_coarse_table(tmp_path: Path) -> None:
    capture = (
        ROOT
        / "debug/g1_prebuilt_relocalize_reviewed_queue_20260819_145351"
        / "fine_inspection/local_captures/20260819_145635_841487_table_2"
    )
    if not capture.is_dir():
        pytest.skip("saved real VLM/SAM2 support evidence is unavailable")

    payload = SUPPORT_MODULE.visual_support_payload(
        capture,
        target_id="table_2",
        sequence=1,
        shape="circle",
        maximum_height_m=0.5,
    )

    assert payload["source_object_id"] == "table_2"
    assert payload["geometry_source"] == "target_specific_vlm_sam2_rgbd"
    assert payload["surface_z_m"] == pytest.approx(0.71853, abs=0.01)
    assert payload["center_xy_m"] == pytest.approx([1.6145, 1.0080], abs=0.03)
    assert Path(payload["support_mask"]).name == "rgb_000_table.png"
    assert payload["support_plane_fraction"] > 0.95
    assert SUPPORT_MODULE.latest_fine_capture(
        capture.parents[1], "table_2"
    ) == capture
    output = tmp_path / "support.json"
    output.write_text(json.dumps(payload), encoding="utf-8")
    loaded = SERVICE_MODULE.load_support_surface(
        output, allow_diagnostic=False, allow_online=True
    )
    assert SERVICE_MODULE.support_surface_matches_target(
        loaded, {"parent_id": "table_2"}
    )
    assert not SERVICE_MODULE.support_surface_matches_target(
        loaded, {"parent_id": "table_1"}
    )


def test_prepare_tool_assigns_ids_once_from_detector_evidence(tmp_path: Path) -> None:
    rgb = np.zeros((360, 640, 3), dtype=np.uint8)
    depth = np.full((360, 640), 900, dtype=np.uint16)
    rgb_path = tmp_path / "rgb.png"
    depth_path = tmp_path / "depth.png"
    intrinsics_path = tmp_path / "K.npy"
    assert cv2.imwrite(str(rgb_path), rgb)
    assert cv2.imwrite(str(depth_path), depth)
    np.save(intrinsics_path, np.array([[500.0, 0, 320.0], [0, 500.0, 180.0], [0, 0, 1.0]]))
    objects = []
    for source_id, x1 in (("det_right", 480), ("det_left", 80), ("det_middle", 280)):
        mask = np.zeros((360, 640), dtype=np.uint8)
        mask[100:220, x1 : x1 + 40] = 255
        mask_path = tmp_path / f"{source_id}.png"
        assert cv2.imwrite(str(mask_path), mask)
        objects.append(
            {
                "object_id": source_id,
                "class_name": "coca cola can",
                "confidence": 0.9,
                "bbox_xyxy": [x1, 100, x1 + 39, 219],
                "source": "groundingdino_sam2_local",
                "attributes": {"mask_path": str(mask_path)},
            }
        )
    graph = tmp_path / "local_scene_graph.json"
    graph.write_text(json.dumps({"objects": objects}), encoding="utf-8")
    output = tmp_path / "bundle"
    completed = subprocess.run(
        [
            sys.executable,
            str(ROOT / "tools/prepare_g1_coke_targets_from_rgbd.py"),
            "--rgb",
            str(rgb_path),
            "--depth",
            str(depth_path),
            "--intrinsics",
            str(intrinsics_path),
            "--local-scene-graph",
            str(graph),
            "--output-dir",
            str(output),
        ],
        cwd=ROOT,
        check=False,
        capture_output=True,
        text=True,
    )
    assert completed.returncode == 0, completed.stdout + completed.stderr
    config = json.loads((output / "g1_coke_targets.json").read_text(encoding="utf-8"))
    assert [target["object_id"] for target in config["targets"]] == [
        "coke_can_001",
        "coke_can_002",
        "coke_can_003",
    ]
    assert config["ground_truth_consumed"] is False
    assert config["initialization_frame"]["registration_policy"].startswith("register_from_this_exact")
