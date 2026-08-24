#!/usr/bin/env python3
"""Cross-check an nvblox profile report against an OmniGibson Mesh run."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any


def load_report(path: Path) -> dict[str, Any]:
    if not path.is_file():
        raise FileNotFoundError(path)
    payload = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise ValueError(f"report is not a JSON object: {path}")
    return payload


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--nvblox-report", type=Path, required=True)
    parser.add_argument("--omnigibson-report", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--require-live-g1", action="store_true")
    parser.add_argument("--require-live-nvblox", action="store_true")
    args = parser.parse_args()

    if args.output.exists():
        raise FileExistsError(f"refusing to overwrite report: {args.output}")
    nvblox = load_report(args.nvblox_report)
    omnigibson = load_report(args.omnigibson_report)
    stream = nvblox.get("mesh_stream_report") or {}
    latest = omnigibson.get("latest_nvblox_mesh_metadata") or {}

    checks = {
        "nvblox_profile_passed": nvblox.get("status") == "PASS",
        "nvblox_mesh_stream_passed": stream.get("status") == "PASS",
        "omnigibson_passed": omnigibson.get("status") == "PASS",
        "mesh_source_preserved": bool(stream.get("source"))
        and latest.get("source") == stream.get("source"),
        "mesh_received": int(omnigibson.get("nvblox_mesh_received", 0)) > 0,
        "mesh_applied": int(omnigibson.get("nvblox_mesh_applied", 0)) > 0,
        "mesh_rejected_zero": int(omnigibson.get("nvblox_mesh_rejected", -1)) == 0,
        "mesh_sequence_gaps_zero": int(
            omnigibson.get("nvblox_mesh_sequence_gaps", -1)
        )
        == 0,
        "mesh_sync_verified": omnigibson.get("nvblox_mesh_sync_verified") is True,
        "mesh_collision_disabled": omnigibson.get("nvblox_collision_enabled") is False
        and int(omnigibson.get("nvblox_collision_api_prim_count", -1)) == 0,
    }
    if args.require_live_g1:
        checks.update(
            {
                "live_g1_required_by_consumer": omnigibson.get("require_live_g1")
                is True,
                "live_g1_consumed": omnigibson.get("live_g1_state_consumed") is True,
                "mock_g1_not_consumed": omnigibson.get("mock_state_consumed") is False,
            }
        )
    if args.require_live_nvblox:
        checks.update(
            {
                "live_nvblox_required_by_consumer": omnigibson.get(
                    "require_live_nvblox"
                )
                is True,
                "live_nvblox_source": stream.get("source") == "live_ros"
                and latest.get("source") == "live_ros",
            }
        )

    failed = [name for name, passed in checks.items() if not passed]
    online = stream.get("source") == "live_ros"
    report = {
        "schema_version": "dream/nvblox-omnigibson-acceptance/v1",
        "status": "PASS" if not failed else "FAIL",
        "checks": checks,
        "failure_reasons": failed,
        "scope": {
            "mesh_source": stream.get("source"),
            "g1_source_counts": omnigibson.get("source_counts", {}),
            "online_nvblox_verified": online,
            "live_g1_verified": omnigibson.get("live_g1_state_consumed") is True
            and omnigibson.get("mock_state_consumed") is False,
            "visual_quality_verified": False,
            "physical_map_alignment_verified": False,
        },
        "measured": {
            "mesh_input_hz": stream.get("measured_input_hz"),
            "mesh_vertices": latest.get("vertices"),
            "mesh_triangles": latest.get("triangles"),
            "mesh_blocks": latest.get("current"),
            "mesh_received": omnigibson.get("nvblox_mesh_received"),
            "mesh_applied": omnigibson.get("nvblox_mesh_applied"),
            "mesh_apply_ms": omnigibson.get("nvblox_mesh_apply_ms"),
            "render_fps": omnigibson.get("measured_render_fps"),
        },
        "inputs": {
            "nvblox_report": str(args.nvblox_report),
            "omnigibson_report": str(args.omnigibson_report),
        },
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    print(json.dumps(report, indent=2, sort_keys=True))
    return 0 if report["status"] == "PASS" else 2


if __name__ == "__main__":
    raise SystemExit(main())
