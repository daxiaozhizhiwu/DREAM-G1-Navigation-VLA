#!/usr/bin/env python3
"""Create an auditable map_T_reference alignment from a synchronized pose pair."""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np


ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from dream.twin.frame_conventions import validate_rigid_transform  # noqa: E402
from dream.twin.map_reference_alignment import (  # noqa: E402
    MapReferenceAlignment,
    normalized_frame_id,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--max-pose-delta-ms", type=float, default=50.0)
    parser.add_argument(
        "--surveyed",
        action="store_true",
        help=(
            "Mark the result surveyed only after the two matrices are confirmed "
            "to describe the same physical base pose and timestamp."
        ),
    )
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(f"refusing to overwrite alignment: {args.output}")
    if args.max_pose_delta_ms < 0.0:
        parser.error("--max-pose-delta-ms must be non-negative")
    return args


def required_int(payload: dict[str, Any], key: str) -> int:
    value = payload.get(key)
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        raise ValueError(f"{key} must be a non-negative integer nanosecond stamp")
    return value


def main() -> int:
    args = parse_args()
    input_path = args.input.expanduser().resolve()
    payload = json.loads(input_path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise ValueError("alignment input root must be an object")
    reference_frame_id = normalized_frame_id(payload.get("reference_frame_id"))
    if reference_frame_id == "map":
        raise ValueError("reference_frame_id is already map; no alignment is needed")
    map_T_base = validate_rigid_transform(
        np.asarray(payload["map_T_base"], dtype=np.float64), "map_T_base"
    )
    reference_T_base = validate_rigid_transform(
        np.asarray(payload["reference_T_base"], dtype=np.float64),
        "reference_T_base",
    )
    map_stamp_ns = required_int(payload, "map_pose_stamp_ns")
    reference_stamp_ns = required_int(payload, "reference_pose_stamp_ns")
    delta_ms = abs(map_stamp_ns - reference_stamp_ns) * 1.0e-6
    if delta_ms > args.max_pose_delta_ms:
        raise ValueError(
            f"pose timestamp delta {delta_ms:.3f} ms exceeds "
            f"{args.max_pose_delta_ms:.3f} ms"
        )
    provenance = str(payload.get("source") or "").strip()
    if not provenance:
        raise ValueError("input source provenance must be non-empty")
    map_T_reference = validate_rigid_transform(
        map_T_base @ np.linalg.inv(reference_T_base), "map_T_reference"
    )
    created_at_ns = time.time_ns()
    alignment = MapReferenceAlignment(
        alignment_id=(
            f"map_T_{reference_frame_id}_{created_at_ns}"
        ),
        reference_frame_id=reference_frame_id,
        map_T_reference=map_T_reference,
        created_at_ns=created_at_ns,
        method="synchronized_same_base_pose_pair_se3",
        source=f"{provenance}; input={input_path}; delta_ms={delta_ms:.6f}",
        readiness="surveyed" if args.surveyed else "diagnostic_fixture",
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(alignment.to_dict(), indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    print(json.dumps(alignment.to_dict(), indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
