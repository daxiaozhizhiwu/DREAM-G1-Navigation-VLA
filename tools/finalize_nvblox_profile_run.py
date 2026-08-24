#!/usr/bin/env python3
"""Finalize an offline nvblox run without converting targets into results."""

from __future__ import annotations

import argparse
import json
from pathlib import Path


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=("rgbd", "lidar", "fused"), required=True)
    parser.add_argument("--input-audit", type=Path, required=True)
    parser.add_argument("--mesh-stream-report", type=Path, required=True)
    parser.add_argument("--ply", type=Path, required=True)
    parser.add_argument("--timings", type=Path, required=True)
    parser.add_argument("--rates", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    input_audit = json.loads(args.input_audit.read_text(encoding="utf-8"))
    stream = (
        json.loads(args.mesh_stream_report.read_text(encoding="utf-8"))
        if args.mesh_stream_report.is_file()
        else None
    )
    artifacts = {
        "ply": args.ply.is_file(),
        "timings": args.timings.is_file(),
        "rates": args.rates.is_file(),
    }
    reasons = []
    if input_audit.get("status") != "PASS":
        reasons.append("input_audit_failed")
    if stream is None or stream.get("status") != "PASS":
        reasons.append("mesh_stream_failed_or_missing")
    if not all(artifacts.values()):
        reasons.append("nvblox_output_artifacts_missing")
    report = {
        "schema_version": "dream/nvblox-profile-run/v1",
        "status": "PASS" if not reasons else "FAIL",
        "mode": args.mode,
        "failure_reasons": reasons,
        "input_audit": str(args.input_audit),
        "input_source_label": input_audit.get("source_label"),
        "mesh_stream_report": stream,
        "artifacts": {
            name: {"path": str(path), "exists": artifacts[name]}
            for name, path in (
                ("ply", args.ply),
                ("timings", args.timings),
                ("rates", args.rates),
            )
        },
        "claims": {
            "nvblox_executed": not reasons,
            "mesh_exported": artifacts["ply"],
            "mesh_visual_quality_verified": False,
            "omnigibson_render_verified": False,
        },
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    if args.output.exists():
        raise FileExistsError(f"refusing to overwrite report: {args.output}")
    args.output.write_text(
        json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    print(json.dumps(report, indent=2, sort_keys=True))
    return 0 if report["status"] == "PASS" else 2


if __name__ == "__main__":
    raise SystemExit(main())
