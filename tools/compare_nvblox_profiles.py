#!/usr/bin/env python3
"""Compare measured RGB-D, LiDAR and fused nvblox profile reports."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any


def load(path: Path | None) -> dict[str, Any] | None:
    if path is None or not path.is_file():
        return None
    return json.loads(path.read_text(encoding="utf-8"))


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rgbd", type=Path)
    parser.add_argument("--lidar", type=Path)
    parser.add_argument("--fused", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    profiles = {name: load(getattr(args, name)) for name in ("rgbd", "lidar", "fused")}
    missing = [name for name, value in profiles.items() if value is None]
    failed = [
        name for name, value in profiles.items()
        if value is not None and value.get("status") != "PASS"
    ]
    comparable = not missing and not failed
    report = {
        "schema_version": "dream/nvblox-profile-comparison/v1",
        "status": "PASS" if comparable else "INCOMPLETE",
        "missing_profiles": missing,
        "failed_profiles": failed,
        "profiles": profiles,
        "recommended_profile": None,
        "recommendation_reason": (
            "No automatic winner: inspect measured PLY coverage, timings and rates."
            if comparable
            else "A recommendation is forbidden until all three measured runs pass."
        ),
        "engineering_targets_counted_as_measurements": False,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    if args.output.exists():
        raise FileExistsError(f"refusing to overwrite report: {args.output}")
    args.output.write_text(
        json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    print(json.dumps(report, indent=2, sort_keys=True))
    return 0 if comparable else 2


if __name__ == "__main__":
    raise SystemExit(main())
