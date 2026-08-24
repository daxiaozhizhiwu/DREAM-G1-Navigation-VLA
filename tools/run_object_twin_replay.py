#!/usr/bin/env python3
"""Create a validated ObjectTwinState JSONL stream from an offline recording."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from dream.twin.asset_registry import AssetRegistry  # noqa: E402
from dream.twin.pose_backend import (  # noqa: E402
    DiagnosticStaticPoseBackend,
    JsonlPoseBackend,
)
from dream.twin.recording import G1MappingRecording  # noqa: E402
from dream.twin.replay import (  # noqa: E402
    replay_states,
    write_rerun_recording,
    write_states_jsonl,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--recording", required=True, type=Path)
    parser.add_argument("--asset-registry", required=True, type=Path)
    parser.add_argument("--asset-id", default="coke_can_v1")
    parser.add_argument("--object-id", default="cola_can_001")
    parser.add_argument("--parent-id", default="table_001")
    parser.add_argument("--pose-jsonl", type=Path)
    parser.add_argument(
        "--allow-diagnostic-fixture",
        action="store_true",
        help=(
            "Use a static camera-relative pose solely to test plumbing. "
            "Outputs are labelled not_measurement and quality=0."
        ),
    )
    parser.add_argument("--diagnostic-z-m", type=float, default=1.0)
    parser.add_argument("--max-frames", type=int, default=0)
    parser.add_argument("--output-jsonl", required=True, type=Path)
    parser.add_argument("--rerun-output", type=Path)
    args = parser.parse_args()
    if bool(args.pose_jsonl) == bool(args.allow_diagnostic_fixture):
        parser.error(
            "choose exactly one of --pose-jsonl or --allow-diagnostic-fixture"
        )
    return args


def main() -> int:
    args = parse_args()
    registry = AssetRegistry.load(args.asset_registry)
    asset = registry.get(args.asset_id)
    if args.pose_jsonl:
        backend = JsonlPoseBackend(args.pose_jsonl)
        mode = "pose_jsonl_measurements"
    else:
        backend = DiagnosticStaticPoseBackend((0.0, 0.0, args.diagnostic_z_m))
        mode = "diagnostic_fixture_not_measurement"
    states, frames = replay_states(
        G1MappingRecording(args.recording),
        backend,
        object_id=args.object_id,
        semantic_class=asset.semantic_class,
        asset_id=asset.asset_id,
        parent_id=args.parent_id,
        symmetry_equivalence="axial_z",
        max_frames=args.max_frames,
    )
    if not states:
        raise RuntimeError("pose backend produced no states")
    state_path = write_states_jsonl(states, args.output_jsonl)
    rerun_path = None
    if args.rerun_output is not None:
        rerun_path = write_rerun_recording(states, frames, args.rerun_output)
    report = {
        "schema_version": "dream/object-twin-replay-report/v1",
        "mode": mode,
        "states": len(states),
        "first_stamp_ns": states[0].stamp_ns,
        "last_stamp_ns": states[-1].stamp_ns,
        "output_jsonl": str(state_path),
        "rerun_output": None if rerun_path is None else str(rerun_path),
        "asset_readiness": asset.readiness,
        "performance_claim": False,
    }
    print(json.dumps(report, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
