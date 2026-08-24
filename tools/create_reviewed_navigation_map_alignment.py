#!/usr/bin/env python3
"""Fit and freeze reviewed_map_T_navigation_map from audited landmarks.

The input contains corresponding physical landmarks measured independently in
the persistent reviewed scene and in one frozen navigation OccupancyGrid.  It
does not contain, request, or assume the robot's runtime starting pose.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import time
from pathlib import Path
from typing import Any

import numpy as np
import yaml


SCHEMA = "dream/reviewed-navigation-map-alignment/v1"
CONTROL_SCHEMA = "dream/reviewed-navigation-control-points/v1"


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def polygon_area(points: np.ndarray) -> float:
    center = np.mean(points, axis=0)
    ordered = points[np.argsort(np.arctan2(points[:, 1] - center[1], points[:, 0] - center[0]))]
    x, y = ordered[:, 0], ordered[:, 1]
    return abs(float(np.dot(x, np.roll(y, -1)) - np.dot(y, np.roll(x, -1)))) * 0.5


def fit_planar_alignment(
    navigation_xy: np.ndarray,
    reviewed_xy: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    if navigation_xy.shape != reviewed_xy.shape or navigation_xy.ndim != 2 or navigation_xy.shape[1] != 2:
        raise ValueError("control point arrays must both be Nx2")
    if navigation_xy.shape[0] < 3:
        raise ValueError("at least three landmark pairs are required")
    if not np.isfinite(navigation_xy).all() or not np.isfinite(reviewed_xy).all():
        raise ValueError("control points contain non-finite coordinates")
    nav_center = np.mean(navigation_xy, axis=0)
    reviewed_center = np.mean(reviewed_xy, axis=0)
    covariance = (navigation_xy - nav_center).T @ (reviewed_xy - reviewed_center)
    u, _, vt = np.linalg.svd(covariance)
    rotation = vt.T @ u.T
    if np.linalg.det(rotation) < 0.0:
        vt[-1, :] *= -1.0
        rotation = vt.T @ u.T
    translation = reviewed_center - rotation @ nav_center
    transform = np.eye(4, dtype=np.float64)
    transform[:2, :2] = rotation
    transform[:2, 3] = translation
    predicted = (rotation @ navigation_xy.T).T + translation
    residuals = np.linalg.norm(predicted - reviewed_xy, axis=1)
    return transform, residuals


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--control-points", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--max-rmse-m", type=float, default=0.15)
    parser.add_argument("--max-residual-m", type=float, default=0.25)
    parser.add_argument("--min-landmark-span-m", type=float, default=2.0)
    parser.add_argument("--min-landmark-area-m2", type=float, default=0.25)
    parser.add_argument(
        "--operator-reviewed",
        action="store_true",
        help="Confirm that landmark identities and coordinates were manually checked.",
    )
    return parser.parse_args()


def resolved_path(value: Any, *, relative_to: Path) -> Path:
    path = Path(str(value)).expanduser()
    if not path.is_absolute():
        path = relative_to / path
    return path.resolve()


def main() -> int:
    args = parse_args()
    if not args.operator_reviewed:
        raise ValueError("--operator-reviewed is required for a dispatch-capable alignment")
    control_path = args.control_points.expanduser().resolve()
    output_path = args.output.expanduser().resolve()
    if output_path.exists():
        raise FileExistsError(f"refusing to overwrite alignment: {output_path}")
    payload = json.loads(control_path.read_text(encoding="utf-8"))
    if payload.get("schema_version") != CONTROL_SCHEMA:
        raise ValueError("unsupported control-point schema")
    yaml_path = resolved_path(payload.get("navigation_map_yaml"), relative_to=control_path.parent)
    map_yaml = yaml.safe_load(yaml_path.read_text(encoding="utf-8")) or {}
    pgm_path = resolved_path(map_yaml.get("image"), relative_to=yaml_path.parent)
    g1map_path = yaml_path.with_suffix(".g1map.json")
    if not g1map_path.is_file():
        raise FileNotFoundError(
            "navigation map requires the saved .g1map.json alignment-anchor sidecar"
        )
    g1map = json.loads(g1map_path.read_text(encoding="utf-8"))
    if g1map.get("format") != "g1pilot-editable-map-v1":
        raise ValueError("unsupported navigation .g1map.json format")
    anchor = [float(value) for value in (g1map.get("anchor_pose") or [])]
    if len(anchor) != 3 or not all(math.isfinite(value) for value in anchor):
        raise ValueError("navigation .g1map.json anchor_pose is invalid")
    bundle_path = resolved_path(payload.get("reviewed_bundle"), relative_to=control_path.parent)
    pairs = payload.get("pairs") or []
    ids: list[str] = []
    navigation: list[list[float]] = []
    reviewed: list[list[float]] = []
    for index, pair in enumerate(pairs, start=1):
        if not isinstance(pair, dict):
            raise ValueError(f"pair {index} must be an object")
        identifier = str(pair.get("id") or "").strip()
        if not identifier or identifier in ids:
            raise ValueError(f"pair {index} has a missing or duplicate id")
        ids.append(identifier)
        navigation.append([float(value) for value in pair["navigation_xy"]])
        reviewed.append([float(value) for value in pair["reviewed_xy"]])
    navigation_xy = np.asarray(navigation, dtype=np.float64)
    reviewed_xy = np.asarray(reviewed, dtype=np.float64)
    if navigation_xy.shape[1:] != (2,) or reviewed_xy.shape[1:] != (2,):
        raise ValueError("every navigation_xy/reviewed_xy must contain exactly two numbers")
    nav_span = float(np.max(np.linalg.norm(navigation_xy[:, None, :] - navigation_xy[None, :, :], axis=2)))
    reviewed_span = float(np.max(np.linalg.norm(reviewed_xy[:, None, :] - reviewed_xy[None, :, :], axis=2)))
    nav_area = polygon_area(navigation_xy)
    reviewed_area = polygon_area(reviewed_xy)
    if min(nav_span, reviewed_span) < float(args.min_landmark_span_m):
        raise ValueError("landmarks do not span enough of the room")
    if min(nav_area, reviewed_area) < float(args.min_landmark_area_m2):
        raise ValueError("landmarks are nearly collinear; map alignment is ambiguous")
    transform, residuals = fit_planar_alignment(navigation_xy, reviewed_xy)
    rmse = float(np.sqrt(np.mean(np.square(residuals))))
    maximum = float(np.max(residuals))
    if rmse > float(args.max_rmse_m) or maximum > float(args.max_residual_m):
        raise ValueError(
            f"alignment residual gate failed: rmse={rmse:.4f}m max={maximum:.4f}m"
        )
    output = {
        "schema_version": SCHEMA,
        "operator_reviewed": True,
        "created_at_ns": time.time_ns(),
        "method": "operator_reviewed_landmark_pairs_planar_svd",
        "control_points_path": str(control_path),
        "control_points_sha256": sha256_file(control_path),
        "navigation_map_yaml": str(yaml_path),
        "navigation_map_yaml_sha256": sha256_file(yaml_path),
        "navigation_map_pgm": str(pgm_path),
        "navigation_map_sha256": sha256_file(pgm_path),
        "navigation_map_sidecar": str(g1map_path),
        "navigation_map_sidecar_sha256": sha256_file(g1map_path),
        "navigation_map_anchor_pose": anchor,
        "reviewed_bundle": str(bundle_path),
        "reviewed_bundle_sha256": sha256_file(bundle_path),
        "reviewed_map_T_navigation_map": transform.tolist(),
        "yaw_deg": math.degrees(math.atan2(float(transform[1, 0]), float(transform[0, 0]))),
        "translation_xy_m": [float(transform[0, 3]), float(transform[1, 3])],
        "landmark_ids": ids,
        "landmark_count": len(ids),
        "navigation_span_m": nav_span,
        "reviewed_span_m": reviewed_span,
        "navigation_area_m2": nav_area,
        "reviewed_area_m2": reviewed_area,
        "rmse_m": rmse,
        "maximum_residual_m": maximum,
        "residuals_m": {identifier: float(value) for identifier, value in zip(ids, residuals)},
    }
    output_path.parent.mkdir(parents=True, exist_ok=True)
    temporary = output_path.with_name(f".{output_path.name}.{os.getpid()}.tmp")
    temporary.write_text(json.dumps(output, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    os.replace(temporary, output_path)
    print(json.dumps(output, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
