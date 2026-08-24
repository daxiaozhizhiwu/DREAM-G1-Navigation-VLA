#!/usr/bin/env python3
"""Fail-closed geometry audit for a z-up nvblox PLY environment mesh."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

import numpy as np
import trimesh


ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from dream.twin.nvblox_geometry_quality import (  # noqa: E402
    MeshGroundQualityConfig,
    audit_mesh_ground_geometry,
)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mesh-ply", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--minimum-plane-inlier-ratio", type=float, default=0.55)
    parser.add_argument("--maximum-plane-residual-p95-m", type=float, default=0.10)
    parser.add_argument("--maximum-plane-tilt-deg", type=float, default=10.0)
    args = parser.parse_args()
    mesh_path = args.mesh_ply.expanduser().resolve()
    output = args.output.expanduser().resolve()
    if not mesh_path.is_file():
        raise FileNotFoundError(mesh_path)
    if output.exists():
        raise FileExistsError(f"refusing to overwrite report: {output}")
    mesh = trimesh.load(mesh_path, force="mesh", process=False)
    report = audit_mesh_ground_geometry(
        np.asarray(mesh.vertices),
        np.asarray(mesh.faces),
        config=MeshGroundQualityConfig(
            minimum_plane_inlier_ratio=args.minimum_plane_inlier_ratio,
            maximum_plane_residual_p95_m=args.maximum_plane_residual_p95_m,
            maximum_plane_tilt_deg=args.maximum_plane_tilt_deg,
        ),
    )
    report["mesh_ply"] = str(mesh_path)
    report["scope"] = "geometry-only audit; no mesh mutation or simulator claim"
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(
        json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    print(json.dumps(report, indent=2, sort_keys=True))
    return 0 if report["status"] == "PASS" else 2


if __name__ == "__main__":
    raise SystemExit(main())
