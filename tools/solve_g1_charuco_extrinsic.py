#!/usr/bin/env python3
"""Solve a G1 camera candidate from fixed-wall ChArUco and floor depth.

The fixed target and synchronized map poses constrain camera x/y/yaw through
hand-eye calibration. Registered depth of the floor independently refines the
gravity-aligned roll/pitch and camera z. The source config is never modified.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path
import shutil
import subprocess
import sys
from typing import Any

import cv2
import numpy as np
import yaml


ROOT = Path(__file__).resolve().parents[1]


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def inverse(matrix: np.ndarray) -> np.ndarray:
    result = np.eye(4, dtype=np.float64)
    result[:3, :3] = matrix[:3, :3].T
    result[:3, 3] = -result[:3, :3] @ matrix[:3, 3]
    return result


def rotation_angle_deg(rotation: np.ndarray) -> float:
    cosine = np.clip((np.trace(rotation) - 1.0) * 0.5, -1.0, 1.0)
    return float(math.degrees(math.acos(float(cosine))))


def matrix_rpy_deg(matrix: np.ndarray) -> list[float]:
    rotation = matrix[:3, :3]
    pitch = math.asin(float(np.clip(-rotation[2, 0], -1.0, 1.0)))
    return [
        float(math.degrees(math.atan2(rotation[2, 1], rotation[2, 2]))),
        float(math.degrees(pitch)),
        float(math.degrees(math.atan2(rotation[1, 0], rotation[0, 0]))),
    ]


def handeye(
    map_t_base: list[np.ndarray],
    camera_t_board: list[np.ndarray],
    method: int,
) -> np.ndarray:
    rotation, translation = cv2.calibrateHandEye(
        [value[:3, :3] for value in map_t_base],
        [value[:3, 3] for value in map_t_base],
        [value[:3, :3] for value in camera_t_board],
        [value[:3, 3] for value in camera_t_board],
        method=method,
    )
    result = np.eye(4, dtype=np.float64)
    result[:3, :3] = rotation
    result[:3, 3] = np.asarray(translation).reshape(3)
    if not np.all(np.isfinite(result)):
        raise ValueError("hand-eye returned non-finite values")
    return result


def board_consistency(
    map_t_base: list[np.ndarray],
    base_t_camera: np.ndarray,
    camera_t_board: list[np.ndarray],
) -> dict[str, float]:
    values = [
        map_t_base[index] @ base_t_camera @ camera_t_board[index]
        for index in range(len(map_t_base))
    ]
    translation_errors = [
        float(np.linalg.norm(values[first][:3, 3] - values[second][:3, 3]))
        for first in range(len(values))
        for second in range(first)
    ]
    rotation_errors = [
        rotation_angle_deg(values[first][:3, :3].T @ values[second][:3, :3])
        for first in range(len(values))
        for second in range(first)
    ]
    return {
        "pairwise_translation_median_m": float(np.median(translation_errors)),
        "pairwise_translation_max_m": float(max(translation_errors)),
        "pairwise_rotation_median_deg": float(np.median(rotation_errors)),
        "pairwise_rotation_max_deg": float(max(rotation_errors)),
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--capture-dir", required=True, type=Path)
    parser.add_argument("--source-config", required=True, type=Path)
    parser.add_argument("--output-config", required=True, type=Path)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    capture = args.capture_dir.expanduser().resolve()
    source_config = args.source_config.expanduser().resolve()
    output_config = args.output_config.expanduser().resolve()
    if output_config.exists():
        raise FileExistsError(f"refusing to overwrite output config: {output_config}")
    report_path = capture / "capture_report.json"
    capture_report = json.loads(report_path.read_text(encoding="utf-8"))
    samples = [
        json.loads(path.read_text(encoding="utf-8"))
        for path in sorted((capture / "samples").glob("sample_*/sample.json"))
    ]
    if capture_report.get("status") != "CAPTURE_COMPLETE" or len(samples) < 8:
        raise RuntimeError("capture is incomplete; at least eight accepted samples are required")
    if float(capture_report.get("translation_span_xy_m") or 0.0) < 0.50:
        raise RuntimeError("translation span is below 0.50 m")
    if float(capture_report.get("yaw_span_deg") or 0.0) < 45.0:
        raise RuntimeError("yaw span is below 45 degrees")
    if max(float(value["reprojection_rms_px"]) for value in samples) > 1.0:
        raise RuntimeError("a ChArUco observation exceeds 1 px reprojection RMS")
    if max(float(value["rgb_odom_delta_sec"]) for value in samples) > 0.25:
        raise RuntimeError("an RGB/pose synchronization delta exceeds 0.25 s")

    map_t_base = [np.asarray(value["base_pose_matrix"], dtype=np.float64) for value in samples]
    camera_t_board = [np.asarray(value["camera_T_board"], dtype=np.float64) for value in samples]
    methods = {
        "PARK": cv2.CALIB_HAND_EYE_PARK,
        "HORAUD": cv2.CALIB_HAND_EYE_HORAUD,
        "TSAI": cv2.CALIB_HAND_EYE_TSAI,
    }
    candidates: dict[str, np.ndarray] = {
        name: handeye(map_t_base, camera_t_board, method)
        for name, method in methods.items()
    }
    primary = candidates["PARK"]
    consensus = {
        name: {
            "base_to_camera_matrix": value.tolist(),
            "xyz_m": value[:3, 3].tolist(),
            "rpy_deg": matrix_rpy_deg(value),
            "rotation_delta_from_park_deg": rotation_angle_deg(
                primary[:3, :3].T @ value[:3, :3]
            ),
            "xy_delta_from_park_m": float(
                np.linalg.norm(primary[:2, 3] - value[:2, 3])
            ),
            "fixed_board_consistency": board_consistency(
                map_t_base, value, camera_t_board
            ),
        }
        for name, value in candidates.items()
    }
    if consensus["HORAUD"]["rotation_delta_from_park_deg"] > 0.5:
        raise RuntimeError("PARK/HORAUD rotation consensus gate failed")
    if consensus["HORAUD"]["xy_delta_from_park_m"] > 0.02:
        raise RuntimeError("PARK/HORAUD XY consensus gate failed")
    park_consistency = consensus["PARK"]["fixed_board_consistency"]
    if park_consistency["pairwise_translation_max_m"] > 0.12:
        raise RuntimeError("fixed-board translation consistency exceeds 0.12 m")
    if park_consistency["pairwise_rotation_max_deg"] > 2.0:
        raise RuntimeError("fixed-board rotation consistency exceeds 2 degrees")

    leave_one_out: list[dict[str, Any]] = []
    for omitted in range(len(samples)):
        indices = [index for index in range(len(samples)) if index != omitted]
        value = handeye(
            [map_t_base[index] for index in indices],
            [camera_t_board[index] for index in indices],
            cv2.CALIB_HAND_EYE_PARK,
        )
        leave_one_out.append(
            {
                "omitted_sample": omitted + 1,
                "x_m": float(value[0, 3]),
                "y_m": float(value[1, 3]),
                "yaw_deg": matrix_rpy_deg(value)[2],
            }
        )
    loo_array = np.asarray(
        [[value["x_m"], value["y_m"], value["yaw_deg"]] for value in leave_one_out]
    )
    loo_summary = {
        "samples": leave_one_out,
        "x_std_m": float(np.std(loo_array[:, 0])),
        "y_std_m": float(np.std(loo_array[:, 1])),
        "yaw_std_deg": float(np.std(loo_array[:, 2])),
        "x_span_m": float(np.ptp(loo_array[:, 0])),
        "y_span_m": float(np.ptp(loo_array[:, 1])),
        "yaw_span_deg": float(np.ptp(loo_array[:, 2])),
    }

    solution_dir = capture / "solution"
    if solution_dir.exists():
        raise FileExistsError(f"refusing existing solution directory: {solution_dir}")
    staging = solution_dir / "ground_input"
    for name in ("depth", "intrinsics", "rgb", "base_pose"):
        (staging / name).mkdir(parents=True, exist_ok=True)
    for index, sample_dir in enumerate(sorted((capture / "samples").glob("sample_*")), 1):
        stem = f"frame_{index:03d}"
        shutil.copy2(sample_dir / "depth.png", staging / "depth" / f"{stem}.png")
        shutil.copy2(sample_dir / "intrinsics.npy", staging / "intrinsics" / f"{stem}.npy")
        shutil.copy2(sample_dir / "rgb.png", staging / "rgb" / f"{stem}.png")
        shutil.copy2(
            sample_dir / "base_pose_matrix.npy",
            staging / "base_pose" / f"{stem}.npy",
        )

    source_payload = yaml.safe_load(source_config.read_text(encoding="utf-8")) or {}
    nominal_payload = dict(source_payload)
    nominal_payload["calibration"] = {
        "status": "charuco_handeye_nominal_for_floor_refinement",
        "physically_validated_complete_6dof": False,
    }
    nominal_payload.setdefault("extrinsics", {}).setdefault("base_to_camera", {})[
        "matrix"
    ] = primary.tolist()
    nominal_path = solution_dir / "charuco_handeye_nominal.yaml"
    nominal_path.write_text(
        yaml.safe_dump(nominal_payload, sort_keys=False, allow_unicode=True),
        encoding="utf-8",
    )

    ground_output = solution_dir / "ground_refinement"
    command = [
        sys.executable,
        str(ROOT / "tools" / "calibrate_g1_rgbd_ground_extrinsic.py"),
        "--out",
        str(staging),
        "--source",
        "mapping",
        "--robot-config",
        str(nominal_path),
        "--output-dir",
        str(ground_output),
        "--max-frames",
        "8",
        "--validation-every",
        "4",
        "--minimum-fit-frames",
        "3",
        "--minimum-fit-frames-per-run",
        "3",
        "--minimum-validation-frames",
        "2",
        "--maximum-normal-prior-deviation-deg",
        "35",
        "--minimum-pose-clusters",
        "3",
    ]
    completed = subprocess.run(
        command,
        cwd=ROOT,
        text=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        check=False,
    )
    (solution_dir / "ground_refinement.log").write_text(
        completed.stdout or "", encoding="utf-8"
    )
    if completed.returncode != 0:
        raise RuntimeError("ground refinement failed:\n" + (completed.stdout or "")[-3000:])
    ground_audit_path = ground_output / "g1_ground_extrinsic_audit.json"
    ground_candidate_path = ground_output / "g1_ground_extrinsic_candidate.yaml"
    ground_audit = json.loads(ground_audit_path.read_text(encoding="utf-8"))
    ground_candidate = yaml.safe_load(ground_candidate_path.read_text(encoding="utf-8")) or {}
    if ground_audit.get("decision") != "offline_validated_candidate_not_applied":
        raise RuntimeError("held-out ground validation rejected the candidate")
    final_matrix = np.asarray(
        ground_candidate["candidate"]["base_to_camera_matrix"], dtype=np.float64
    )

    audit = {
        "schema_version": "dream/g1-charuco-ground-extrinsic-audit/v1",
        "decision": "field_validated_candidate_not_formal_survey",
        "input": {
            "capture_report": str(report_path),
            "capture_report_sha256": sha256(report_path),
            "source_config": str(source_config),
            "source_config_sha256": sha256(source_config),
            "samples": len(samples),
        },
        "capture_quality": {
            "translation_span_xy_m": capture_report["translation_span_xy_m"],
            "yaw_span_deg": capture_report["yaw_span_deg"],
            "reprojection_rms_px_max": max(
                float(value["reprojection_rms_px"]) for value in samples
            ),
            "rgb_pose_delta_sec_max": max(
                float(value["rgb_odom_delta_sec"]) for value in samples
            ),
        },
        "handeye": {
            "primary_method": "PARK",
            "methods": consensus,
            "leave_one_out": loo_summary,
            "observable_values_retained": [
                "base_to_camera_translation_x",
                "base_to_camera_translation_y",
                "yaw_about_gravity",
            ],
        },
        "ground_refinement": {
            "audit": str(ground_audit_path),
            "audit_sha256": sha256(ground_audit_path),
            "decision": ground_audit["decision"],
            "training_robust_frames": ground_audit["training"]["robust_frame_count"],
            "held_out_frames": ground_audit["validation"]["accepted_frame_count"],
            "held_out_normal_error_p95_deg": ground_audit["validation"][
                "normal_error_deg_p95"
            ],
            "held_out_height_error_p95_m": ground_audit["validation"][
                "height_error_m_p95"
            ],
            "held_out_ground_rms_median_m": ground_audit["validation"][
                "ground_z_rms_m_median"
            ],
            "observed_camera_height_m": ground_audit["training"][
                "aggregate_observed_camera_height_above_map_ground_m"
            ],
        },
        "candidate": {
            "base_to_camera_matrix": final_matrix.tolist(),
            "xyz_m": final_matrix[:3, 3].tolist(),
            "rpy_deg": matrix_rpy_deg(final_matrix),
        },
        "limitations": [
            "the paper board dimensions use their printed nominal values and were not metrologically surveyed",
            "the wall-board pose was not independently measured in base/map coordinates",
            "planar locomotion leaves greater yaw/XY uncertainty than a non-planar robot arm hand-eye trajectory",
            "only three robust floor training frames and two held-out floor frames were available",
            "the result is eligible for a no-motion mapping smoke test, not formal metrology or autonomous-motion acceptance",
        ],
    }
    audit_path = solution_dir / "charuco_ground_extrinsic_audit.json"
    audit_path.write_text(
        json.dumps(audit, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )

    output_payload = yaml.safe_load(source_config.read_text(encoding="utf-8")) or {}
    output_payload["calibration"] = {
        "status": "field_validated_charuco_handeye_plus_ground_candidate",
        "application_scope": "fresh_empty_map_no_motion_smoke_then_manual_teleop_mapping",
        "source_run": capture.parent.name,
        "source_data": str(capture),
        "audit": str(audit_path),
        "board": capture_report["board"],
        "acquisition": {
            "accepted_samples": len(samples),
            "translation_span_xy_m": capture_report["translation_span_xy_m"],
            "yaw_span_deg": capture_report["yaw_span_deg"],
            "reprojection_rms_px_max": audit["capture_quality"][
                "reprojection_rms_px_max"
            ],
            "rgb_pose_delta_sec_max": audit["capture_quality"][
                "rgb_pose_delta_sec_max"
            ],
        },
        "handeye": {
            "method": "PARK_with_HORAUD_consensus",
            "fixed_board_translation_max_m": park_consistency[
                "pairwise_translation_max_m"
            ],
            "fixed_board_rotation_max_deg": park_consistency[
                "pairwise_rotation_max_deg"
            ],
            "leave_one_out_x_std_m": loo_summary["x_std_m"],
            "leave_one_out_y_std_m": loo_summary["y_std_m"],
            "leave_one_out_yaw_std_deg": loo_summary["yaw_std_deg"],
        },
        "ground_validation": audit["ground_refinement"],
        "physically_validated_complete_6dof": False,
        "formal_acceptance_blocker": (
            "no independent surveyed base_T_board or camera optical-center measurement"
        ),
        "runtime_pose_contract": {
            "source_topic": "/localization/odom",
            "source_frame_id": "map",
            "source_reported_child_frame_id": "torso_link",
            "source_numeric_frame_id": "dummy",
            "published_child_frame_id": "base_footprint",
            "projection": "full_6dof_source_pose_preserved",
        },
    }
    output_payload.setdefault("extrinsics", {}).setdefault("base_to_camera", {})[
        "matrix"
    ] = final_matrix.tolist()
    output_config.parent.mkdir(parents=True, exist_ok=True)
    output_config.write_text(
        yaml.safe_dump(output_payload, sort_keys=False, allow_unicode=True),
        encoding="utf-8",
    )
    print(
        json.dumps(
            {
                "status": "FIELD_VALIDATED_CANDIDATE",
                "output_config": str(output_config),
                "audit": str(audit_path),
                "base_to_camera_matrix": final_matrix.tolist(),
                "xyz_m": final_matrix[:3, 3].tolist(),
                "rpy_deg": matrix_rpy_deg(final_matrix),
            },
            ensure_ascii=False,
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
