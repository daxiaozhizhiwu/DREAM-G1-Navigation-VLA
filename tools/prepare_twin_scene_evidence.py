#!/usr/bin/env python3
"""Prepare bounded multi-resolution visual evidence from a PCD map."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np


ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from dream.twin.scene_evidence import load_point_cloud_evidence  # noqa: E402


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pcd", required=True, type=Path)
    parser.add_argument("--output-dir", required=True, type=Path)
    parser.add_argument("--voxel-sizes-m", type=float, nargs="+", default=(0.05, 0.10, 0.20))
    parser.add_argument("--maximum-points", type=int, default=300_000)
    parser.add_argument("--minimum-xyz-m", type=float, nargs=3)
    parser.add_argument("--maximum-xyz-m", type=float, nargs=3)
    args = parser.parse_args()
    if args.output_dir.exists() and any(args.output_dir.iterdir()):
        raise FileExistsError(f"refusing non-empty output directory: {args.output_dir}")
    if any(size <= 0.0 for size in args.voxel_sizes_m):
        parser.error("voxel sizes must be positive")
    args.output_dir.mkdir(parents=True, exist_ok=True)
    levels = []
    for voxel_size in sorted(set(args.voxel_sizes_m)):
        evidence = load_point_cloud_evidence(
            args.pcd,
            voxel_size_m=voxel_size,
            maximum_points=args.maximum_points,
            minimum_xyz_m=args.minimum_xyz_m,
            maximum_xyz_m=args.maximum_xyz_m,
        )
        name = f"map_evidence_voxel_{int(round(voxel_size * 1000)):04d}mm.npz"
        output = args.output_dir / name
        np.savez_compressed(
            output,
            points_m=evidence.points_m,
            colors_rgb=evidence.colors_rgb,
            source_point_count=np.asarray(evidence.source_point_count, dtype=np.int64),
        )
        level = evidence.summary()
        level["path"] = str(output.resolve())
        levels.append(level)
    manifest = {
        "schema_version": "dream/twin-scene-evidence-manifest/v1",
        "source_pcd": str(args.pcd.expanduser().resolve()),
        "collision_enabled": False,
        "levels": levels,
        "usage": {
            "interactive_default": levels[min(1, len(levels) - 1)]["path"],
            "note": "Point evidence is localization/render context only; semantic assets own physics collision.",
        },
    }
    manifest_path = args.output_dir / "manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps(manifest, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
