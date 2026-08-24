#!/usr/bin/env python3
"""Validate a frozen reviewed-map to fixed-navigation-map SE(2) contract."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
from pathlib import Path

import numpy as np
import yaml

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in os.sys.path:
    os.sys.path.insert(0, str(SRC))

from dream.navigation.reviewed_viewpoints import (  # noqa: E402
    SAME_SESSION_ALIGNMENT_METHOD,
    alignment_is_dispatch_approved,
)


SCHEMA = "dream/reviewed-navigation-map-alignment/v1"


def digest(path: Path) -> str:
    value = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            value.update(chunk)
    return value.hexdigest()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--alignment", required=True)
    parser.add_argument("--bundle", required=True)
    parser.add_argument("--map-yaml", required=True)
    parser.add_argument("--max-rmse-m", type=float, default=0.15)
    parser.add_argument("--max-residual-m", type=float, default=0.25)
    args = parser.parse_args()

    alignment_path = Path(args.alignment).expanduser().resolve()
    bundle_path = Path(args.bundle).expanduser().resolve()
    yaml_path = Path(args.map_yaml).expanduser().resolve()
    payload = json.loads(alignment_path.read_text(encoding="utf-8"))
    metadata = yaml.safe_load(yaml_path.read_text(encoding="utf-8")) or {}
    pgm_path = (yaml_path.parent / str(metadata["image"])).resolve()
    sidecar_path = yaml_path.with_suffix(".g1map.json")

    errors: list[str] = []
    if payload.get("schema_version") != SCHEMA:
        errors.append("unsupported schema_version")
    if not alignment_is_dispatch_approved(payload):
        errors.append("alignment has no accepted review/provenance basis")
    bindings = (
        ("navigation_map_yaml_sha256", yaml_path),
        ("navigation_map_sha256", pgm_path),
        ("navigation_map_sidecar_sha256", sidecar_path),
        ("reviewed_bundle_sha256", bundle_path),
    )
    for field, path in bindings:
        if not path.is_file():
            errors.append(f"missing bound artifact: {path}")
        elif str(payload.get(field) or "") != digest(path):
            errors.append(f"digest mismatch: {field}")
    try:
        matrix = np.asarray(
            payload["reviewed_map_T_navigation_map"], dtype=np.float64
        ).reshape(4, 4)
        yaw = math.atan2(float(matrix[1, 0]), float(matrix[0, 0]))
        expected = np.eye(4, dtype=np.float64)
        expected[:2, :2] = [
            [math.cos(yaw), -math.sin(yaw)],
            [math.sin(yaw), math.cos(yaw)],
        ]
        expected[:2, 3] = matrix[:2, 3]
        if not np.isfinite(matrix).all() or not np.allclose(matrix, expected, atol=1e-3):
            errors.append("transform is not a finite gravity-aligned SE(2)")
    except (KeyError, TypeError, ValueError):
        errors.append("reviewed_map_T_navigation_map is invalid")
    same_session = payload.get("method") == SAME_SESSION_ALIGNMENT_METHOD
    if same_session:
        crosscheck = payload.get("trajectory_crosscheck") or {}
        evidence = payload.get("provenance_evidence") or {}
        if (
            payload.get("same_session_frame_provenance_validated") is not True
            or payload.get("time_corrected_trajectory_crosscheck_passed") is not True
            or crosscheck.get("passed") is not True
            or evidence.get("shared_frame_id") != "map"
            or float(evidence.get("final_pose_delta_m", math.inf)) > 0.05
            or float(evidence.get("final_pose_delta_yaw_deg", math.inf)) > 2.0
        ):
            errors.append("same-session provenance evidence failed")
    elif int(payload.get("landmark_count") or 0) < 3:
        errors.append("fewer than three landmarks")
    if float(payload.get("rmse_m", math.inf)) > float(args.max_rmse_m):
        errors.append("RMSE exceeds gate")
    if float(payload.get("maximum_residual_m", math.inf)) > float(
        args.max_residual_m
    ):
        errors.append("maximum residual exceeds gate")

    result = {
        "status": "PASS" if not errors else "FAIL",
        "alignment": str(alignment_path),
        "map_yaml": str(yaml_path),
        "bundle": str(bundle_path),
        "landmark_count": payload.get("landmark_count"),
        "approval_basis": (
            "same_session_frame_provenance"
            if same_session
            else "operator_reviewed_landmarks"
        ),
        "yaw_deg": payload.get("yaw_deg"),
        "translation_xy_m": payload.get("translation_xy_m"),
        "rmse_m": payload.get("rmse_m"),
        "maximum_residual_m": payload.get("maximum_residual_m"),
        "errors": errors,
    }
    print(json.dumps(result, ensure_ascii=False, indent=2))
    if errors:
        raise SystemExit(2)


if __name__ == "__main__":
    main()
