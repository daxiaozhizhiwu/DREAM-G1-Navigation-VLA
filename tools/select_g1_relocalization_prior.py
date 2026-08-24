#!/usr/bin/env python3
"""Select a LiDAR-audited planar relocalization prior.

RGB-D ICP can produce a locally convincing but globally wrong alignment in a
repetitive meeting room.  This helper never contacts ROS or the robot.  It
accepts an older transform only when the LiDAR evidence establishes a complete
chain to the frozen reviewed occupancy map.  A separately acknowledged
stationary FAST-LIO reset may use old-base == current-base as a bridge between
two odometry sessions; the live mapper still verifies the result against fresh
RGB-D before publishing map_T_base.
"""

from __future__ import annotations

import argparse
import json
import math
import os
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import yaml


def load_grid(pgm_path: Path, yaml_path: Path) -> tuple[np.ndarray, float, list[float]]:
    image = cv2.imread(str(pgm_path), cv2.IMREAD_GRAYSCALE)
    if image is None or image.size == 0:
        raise ValueError(f"unreadable PGM: {pgm_path}")
    metadata = yaml.safe_load(yaml_path.read_text(encoding="utf-8")) or {}
    origin = [float(value) for value in metadata.get("origin", [])]
    if len(origin) < 3:
        raise ValueError(f"invalid map origin: {yaml_path}")
    return image, float(metadata["resolution"]), origin


def occupied_world_xy(
    image: np.ndarray, resolution: float, origin: list[float]
) -> np.ndarray:
    rows, cols = np.where(image < 50)
    x = float(origin[0]) + (cols.astype(np.float64) + 0.5) * resolution
    y = float(origin[1]) + (
        image.shape[0] - 1 - rows.astype(np.float64) + 0.5
    ) * resolution
    return np.column_stack((x, y))


def planar_transform(value: Any) -> np.ndarray:
    source = np.asarray(value, dtype=np.float64).reshape(4, 4)
    if not np.isfinite(source).all():
        raise ValueError("non-finite transform")
    yaw = math.atan2(float(source[1, 0]), float(source[0, 0]))
    cosine, sine = math.cos(yaw), math.sin(yaw)
    result = np.eye(4, dtype=np.float64)
    result[:2, :2] = [[cosine, -sine], [sine, cosine]]
    result[:2, 3] = source[:2, 3]
    return result


def xyt_transform(value: Any) -> np.ndarray:
    values = [float(item) for item in value]
    if len(values) != 3 or not np.isfinite(values).all():
        raise ValueError("robot_xyt must contain three finite values")
    x, y, yaw = values
    cosine, sine = math.cos(yaw), math.sin(yaw)
    result = np.eye(4, dtype=np.float64)
    result[:2, :2] = [[cosine, -sine], [sine, cosine]]
    result[:2, 3] = [x, y]
    return result


def alignment_score(
    source_xy: np.ndarray,
    target: tuple[np.ndarray, float, list[float]],
    transform: np.ndarray,
    *,
    threshold_m: float,
) -> dict[str, Any]:
    image, resolution, origin = target
    distance = cv2.distanceTransform(
        (image >= 50).astype(np.uint8), cv2.DIST_L2, 5
    ) * resolution
    transformed = source_xy @ transform[:2, :2].T + transform[:2, 3]
    cols = np.floor((transformed[:, 0] - origin[0]) / resolution).astype(int)
    bottom_rows = np.floor(
        (transformed[:, 1] - origin[1]) / resolution
    ).astype(int)
    rows = image.shape[0] - 1 - bottom_rows
    valid = (
        (rows >= 0)
        & (rows < image.shape[0])
        & (cols >= 0)
        & (cols < image.shape[1])
    )
    distances = np.full(source_xy.shape[0], np.inf, dtype=np.float64)
    distances[valid] = distance[rows[valid], cols[valid]]
    inliers = distances <= float(threshold_m)
    finite_inliers = distances[inliers]
    return {
        "source_points": int(source_xy.shape[0]),
        "valid_ratio": float(np.mean(valid)) if valid.size else 0.0,
        "fitness": float(np.mean(inliers)) if inliers.size else 0.0,
        "inlier_rmse_m": (
            float(np.sqrt(np.mean(np.square(finite_inliers))))
            if finite_inliers.size
            else None
        ),
        "threshold_m": float(threshold_m),
    }


def candidate_transform(payload: dict[str, Any]) -> np.ndarray:
    value = payload.get("map_from_odom")
    if value is None:
        value = payload.get("candidate_transform")
    if value is None and isinstance(payload.get("result"), dict):
        value = payload["result"].get("transform")
    if value is None:
        raise ValueError("candidate has no transform")
    if payload.get("state") not in {None, "committed"}:
        raise ValueError("candidate is not committed")
    return planar_transform(value)


def atomic_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    temporary.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    os.replace(temporary, path)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--current-lidar-pgm", required=True, type=Path)
    parser.add_argument("--current-lidar-yaml", required=True, type=Path)
    parser.add_argument("--current-lidar-json", type=Path)
    parser.add_argument("--reviewed-map-pgm", required=True, type=Path)
    parser.add_argument("--reviewed-map-yaml", required=True, type=Path)
    parser.add_argument("--search-root", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--minimum-session-continuity", type=float, default=0.75)
    parser.add_argument("--minimum-reviewed-overlap", type=float, default=0.28)
    parser.add_argument("--maximum-candidates", type=int, default=30)
    parser.add_argument(
        "--allow-stationary-session-reset-bridge", action="store_true"
    )
    parser.add_argument("--minimum-reset-bridge-overlap", type=float, default=0.45)
    parser.add_argument("--minimum-historical-session-overlap", type=float, default=0.45)
    args = parser.parse_args()

    current_grid = load_grid(args.current_lidar_pgm, args.current_lidar_yaml)
    reviewed_grid = load_grid(args.reviewed_map_pgm, args.reviewed_map_yaml)
    current_xy = occupied_world_xy(*current_grid)
    identity = np.eye(4, dtype=np.float64)
    paths = sorted(
        args.search_root.glob(
            "g1_reviewed_navigation_all_*/complete_stack/semantic/complete_stack/"
            "relocalization_result.json"
        ),
        key=lambda path: path.stat().st_mtime,
        reverse=True,
    )[: max(1, int(args.maximum_candidates))]
    audits: list[dict[str, Any]] = []
    accepted: list[tuple[tuple[float, float, float], dict[str, Any], np.ndarray]] = []
    records: list[dict[str, Any]] = []
    for path in paths:
        audit: dict[str, Any] = {"candidate": str(path), "accepted": False}
        try:
            source_dir = path.parent
            old_pgm = source_dir / "lidar_nav_map_latest.pgm"
            old_yaml = source_dir / "lidar_nav_map_latest.yaml"
            old_grid = load_grid(old_pgm, old_yaml)
            old_xy = occupied_world_xy(*old_grid)
            old_json = source_dir / "lidar_nav_map_latest.json"
            old_metadata = (
                json.loads(old_json.read_text(encoding="utf-8"))
                if old_json.is_file()
                else {}
            )
            payload = json.loads(path.read_text(encoding="utf-8"))
            transform = candidate_transform(payload)
            records.append(
                {
                    "path": path,
                    "grid": old_grid,
                    "xy": old_xy,
                    "metadata": old_metadata,
                    "payload": payload,
                    "transform": transform,
                }
            )
            continuity = alignment_score(
                old_xy, current_grid, identity, threshold_m=0.12
            )
            audit["session_continuity"] = continuity
            if continuity["fitness"] < float(args.minimum_session_continuity):
                audit["reason"] = "different_or_insufficient_fast_lio_session"
                audits.append(audit)
                continue
            reviewed = alignment_score(
                current_xy, reviewed_grid, transform, threshold_m=0.20
            )
            audit["reviewed_map_overlap"] = reviewed
            if reviewed["fitness"] < float(args.minimum_reviewed_overlap):
                audit["reason"] = "current_lidar_does_not_support_transform"
                audits.append(audit)
                continue
            audit["accepted"] = True
            audit["reason"] = "same_session_and_reviewed_map_supported"
            audits.append(audit)
            rmse = float(reviewed["inlier_rmse_m"] or 999.0)
            accepted.append(
                (
                    (
                        float(reviewed["fitness"]),
                        float(continuity["fitness"]),
                        -rmse,
                    ),
                    audit,
                    transform,
                )
            )
        except Exception as exc:
            audit["reason"] = "candidate_unreadable"
            audit["error"] = repr(exc)
            audits.append(audit)

    reset_accepted: list[
        tuple[tuple[float, float, float, float], dict[str, Any], np.ndarray]
    ] = []
    reset_audits: list[dict[str, Any]] = []
    if not accepted and args.allow_stationary_session_reset_bridge:
        if args.current_lidar_json is None or not args.current_lidar_json.is_file():
            reset_audits.append(
                {"accepted": False, "reason": "current_lidar_metadata_missing"}
            )
        else:
            current_metadata = json.loads(
                args.current_lidar_json.read_text(encoding="utf-8")
            )
            current_base = xyt_transform(current_metadata.get("robot_xyt"))
            for bridge in records:
                bridge_audit: dict[str, Any] = {
                    "bridge_map": str(bridge["path"]),
                    "accepted": False,
                }
                try:
                    old_base = xyt_transform(
                        bridge["metadata"].get("robot_xyt")
                    )
                    old_from_current = old_base @ np.linalg.inv(current_base)
                    reset_continuity = alignment_score(
                        current_xy,
                        bridge["grid"],
                        old_from_current,
                        threshold_m=0.20,
                    )
                    bridge_audit["stationary_reset_continuity"] = reset_continuity
                    bridge_audit["old_from_current"] = old_from_current.tolist()
                    if (
                        reset_continuity["fitness"]
                        < float(args.minimum_reset_bridge_overlap)
                        or reset_continuity["valid_ratio"] < 0.85
                    ):
                        bridge_audit["reason"] = "stationary_reset_bridge_not_supported"
                        reset_audits.append(bridge_audit)
                        continue
                    anchor_audits: list[dict[str, Any]] = []
                    for anchor in records:
                        anchor_audit: dict[str, Any] = {
                            "anchor": str(anchor["path"]),
                            "accepted": False,
                        }
                        anchor_to_bridge = alignment_score(
                            anchor["xy"],
                            bridge["grid"],
                            identity,
                            threshold_m=0.12,
                        )
                        bridge_to_anchor = alignment_score(
                            bridge["xy"],
                            anchor["grid"],
                            identity,
                            threshold_m=0.12,
                        )
                        historical_overlap = max(
                            float(anchor_to_bridge["fitness"]),
                            float(bridge_to_anchor["fitness"]),
                        )
                        anchor_audit.update(
                            {
                                "anchor_to_bridge": anchor_to_bridge,
                                "bridge_to_anchor": bridge_to_anchor,
                                "bidirectional_session_overlap": historical_overlap,
                            }
                        )
                        if historical_overlap < float(
                            args.minimum_historical_session_overlap
                        ):
                            anchor_audit["reason"] = "anchor_not_in_bridge_session"
                            anchor_audits.append(anchor_audit)
                            continue
                        bridge_reviewed = alignment_score(
                            bridge["xy"],
                            reviewed_grid,
                            anchor["transform"],
                            threshold_m=0.20,
                        )
                        anchor_audit["bridge_reviewed_overlap"] = bridge_reviewed
                        if bridge_reviewed["fitness"] < float(
                            args.minimum_reviewed_overlap
                        ):
                            anchor_audit["reason"] = "anchor_not_supported_by_bridge_map"
                            anchor_audits.append(anchor_audit)
                            continue
                        composed = anchor["transform"] @ old_from_current
                        direct_reviewed = alignment_score(
                            current_xy,
                            reviewed_grid,
                            composed,
                            threshold_m=0.20,
                        )
                        anchor_audit["current_reviewed_overlap_diagnostic"] = (
                            direct_reviewed
                        )
                        anchor_audit["accepted"] = True
                        anchor_audit["reason"] = (
                            "stationary_reset_plus_historical_lidar_chain_supported"
                        )
                        anchor_audits.append(anchor_audit)
                        reset_accepted.append(
                            (
                                (
                                    float(bridge_reviewed["fitness"]),
                                    float(reset_continuity["fitness"]),
                                    historical_overlap,
                                    -float(bridge_reviewed["inlier_rmse_m"] or 999.0),
                                ),
                                {
                                    **bridge_audit,
                                    "anchor": anchor_audit,
                                },
                                composed,
                            )
                        )
                    bridge_audit["anchor_audits"] = anchor_audits
                    bridge_audit["accepted"] = any(
                        item.get("accepted") is True for item in anchor_audits
                    )
                    bridge_audit["reason"] = (
                        "eligible_stationary_reset_bridge"
                        if bridge_audit["accepted"]
                        else "no_reviewed_anchor_for_bridge_session"
                    )
                    reset_audits.append(bridge_audit)
                except Exception as exc:
                    bridge_audit["reason"] = "reset_bridge_unreadable"
                    bridge_audit["error"] = repr(exc)
                    reset_audits.append(bridge_audit)

    if accepted:
        _rank, selected_audit, selected_transform = max(
            accepted, key=lambda item: item[0]
        )
        result = {
            "schema_version": "dream/g1-relocalization-prior/v1",
            "ok": True,
            "state": "validated_same_session_prior",
            "map_from_odom": selected_transform.tolist(),
            "source": selected_audit["candidate"],
            "session_continuity": selected_audit["session_continuity"],
            "reviewed_map_overlap": selected_audit["reviewed_map_overlap"],
            "planar_transform_enforced": True,
            "candidate_audits": audits,
        }
    elif reset_accepted:
        _rank, selected_audit, selected_transform = max(
            reset_accepted, key=lambda item: item[0]
        )
        anchor = selected_audit["anchor"]
        result = {
            "schema_version": "dream/g1-relocalization-prior/v1",
            "ok": True,
            "state": "validated_stationary_session_reset_bridge_prior",
            "map_from_odom": selected_transform.tolist(),
            "source": anchor["anchor"],
            "bridge_map": selected_audit["bridge_map"],
            "stationary_reset_operator_ack_required": True,
            "stationary_reset_continuity": selected_audit[
                "stationary_reset_continuity"
            ],
            "historical_session_continuity": {
                "anchor_to_bridge": anchor["anchor_to_bridge"],
                "bridge_to_anchor": anchor["bridge_to_anchor"],
                "bidirectional_overlap": anchor[
                    "bidirectional_session_overlap"
                ],
            },
            "reviewed_map_overlap": anchor["bridge_reviewed_overlap"],
            "current_reviewed_overlap_diagnostic": anchor[
                "current_reviewed_overlap_diagnostic"
            ],
            "fresh_rgbd_verification_required": True,
            "planar_transform_enforced": True,
            "candidate_audits": audits,
            "reset_bridge_audits": reset_audits,
        }
    else:
        result = {
            "schema_version": "dream/g1-relocalization-prior/v1",
            "ok": False,
            "state": "no_valid_same_session_prior",
            "candidate_audits": audits,
            "reset_bridge_enabled": bool(
                args.allow_stationary_session_reset_bridge
            ),
            "reset_bridge_audits": reset_audits,
        }
    atomic_json(args.output, result)
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
