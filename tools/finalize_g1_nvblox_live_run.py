#!/usr/bin/env python3
"""Cross-check one time-aligned G1 + RGB-D + nvblox + twin live run."""

from __future__ import annotations

import argparse
import json
import re
import statistics
from pathlib import Path
from typing import Any


RECEIVER_RATE_RE = re.compile(
    r"recent=(?P<hz>[0-9.]+)Hz\s+(?P<mbps>[0-9.]+)Mbps.*operation=(?P<operation>\d+)"
)
NVBLOX_RATE_RE = re.compile(
    r"^(?P<name>\S+)\s+\d+\s+(?P<hz>[0-9.]+)\s*$", re.MULTILINE
)


def load_report(path: Path) -> dict[str, Any]:
    if not path.is_file():
        raise FileNotFoundError(path)
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise ValueError(f"report is not a JSON object: {path}")
    return value


def receiver_metrics(path: Path) -> dict[str, Any]:
    samples: list[tuple[float, float, int]] = []
    for match in RECEIVER_RATE_RE.finditer(path.read_text(encoding="utf-8")):
        samples.append(
            (
                float(match.group("hz")),
                float(match.group("mbps")),
                int(match.group("operation")),
            )
        )
    operation_samples: list[tuple[float, float]] = []
    previous_count = -1
    for hz, mbps, operation_count in samples:
        if operation_count > previous_count and operation_count > 0:
            operation_samples.append((hz, mbps))
        previous_count = max(previous_count, operation_count)
    return {
        "sample_count": len(operation_samples),
        "recent_hz_median": statistics.median(x[0] for x in operation_samples)
        if operation_samples
        else None,
        "recent_hz_min": min((x[0] for x in operation_samples), default=None),
        "network_mbps_median": statistics.median(x[1] for x in operation_samples)
        if operation_samples
        else None,
        "operation_frames_last": samples[-1][2] if samples else 0,
    }


def nvblox_rates(path: Path) -> dict[str, float]:
    text = path.read_text(encoding="utf-8")
    return {
        match.group("name"): float(match.group("hz"))
        for match in NVBLOX_RATE_RE.finditer(text)
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mesh-stream-report", type=Path, required=True)
    parser.add_argument("--omnigibson-report", type=Path, required=True)
    parser.add_argument("--rerun-report", type=Path, required=True)
    parser.add_argument("--pose-tf-report", type=Path, required=True)
    parser.add_argument("--receiver-log", type=Path, required=True)
    parser.add_argument("--ply", type=Path, required=True)
    parser.add_argument("--timings", type=Path, required=True)
    parser.add_argument("--rates", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--min-source-hz", type=float, default=8.0)
    parser.add_argument("--min-depth-integration-hz", type=float, default=8.0)
    parser.add_argument("--min-mesh-hz", type=float, default=1.0)
    args = parser.parse_args()

    if args.output.exists():
        raise FileExistsError(f"refusing to overwrite report: {args.output}")

    mesh = load_report(args.mesh_stream_report)
    omnigibson = load_report(args.omnigibson_report)
    rerun = load_report(args.rerun_report)
    pose_tf = load_report(args.pose_tf_report)
    receiver = receiver_metrics(args.receiver_log)
    rates = nvblox_rates(args.rates)
    latest_mesh = omnigibson.get("latest_nvblox_mesh_metadata") or {}
    artifacts = {
        "ply": args.ply.is_file() and args.ply.stat().st_size > 0,
        "timings": args.timings.is_file() and args.timings.stat().st_size > 0,
        "rates": args.rates.is_file() and args.rates.stat().st_size > 0,
    }

    source_hz = receiver.get("recent_hz_median")
    depth_hz = rates.get("ros/depth")
    mesh_hz = rates.get("layer_streamer/mesh")
    checks = {
        "pose_tf_passed": pose_tf.get("status") == "PASS",
        "pose_tf_is_live_read_only_g1": pose_tf.get("require_live") is True
        and pose_tf.get("source") == "g1_d435i_tcp_read_only"
        and int(pose_tf.get("rejected_packets", -1)) == 0,
        "operation_rgbd_rate_measured": source_hz is not None
        and source_hz >= args.min_source_hz,
        "nvblox_depth_rate_measured": depth_hz is not None
        and depth_hz >= args.min_depth_integration_hz,
        "nvblox_mesh_rate_measured": mesh_hz is not None
        and mesh_hz >= args.min_mesh_hz,
        "nvblox_mesh_stream_passed": mesh.get("status") == "PASS",
        "nvblox_mesh_is_live_ros": mesh.get("require_live") is True
        and mesh.get("source") == "live_ros",
        "nvblox_outputs_exist": all(artifacts.values()),
        "omnigibson_passed": omnigibson.get("status") == "PASS",
        "omnigibson_requires_live_inputs": omnigibson.get("require_live_g1") is True
        and omnigibson.get("require_live_nvblox") is True,
        "omnigibson_consumed_live_g1": omnigibson.get("live_g1_verified") is True
        and omnigibson.get("live_g1_state_consumed") is True
        and omnigibson.get("mock_state_consumed") is False,
        "omnigibson_consumed_live_mesh": latest_mesh.get("source") == "live_ros"
        and int(omnigibson.get("nvblox_mesh_received", 0)) > 0
        and int(omnigibson.get("nvblox_mesh_applied", 0)) > 0,
        "omnigibson_mesh_integrity": int(
            omnigibson.get("nvblox_mesh_rejected", -1)
        )
        == 0
        and int(omnigibson.get("nvblox_mesh_sequence_gaps", -1)) == 0
        and omnigibson.get("nvblox_mesh_sync_verified") is True,
        "reconstruction_is_visual_only": omnigibson.get("nvblox_collision_enabled")
        is False
        and int(omnigibson.get("nvblox_collision_api_prim_count", -1)) == 0,
        "rerun_passed": rerun.get("status") == "PASS",
        "rerun_consumed_live_g1_fk": rerun.get("live_g1_verified") is True
        and rerun.get("mock_state_consumed") is False
        and int(rerun.get("fk_received", 0)) > 0
        and int(rerun.get("state_fk_exact_seq_matches", 0)) > 0,
    }
    failed = [name for name, passed in checks.items() if not passed]

    report = {
        "schema_version": "dream/g1-nvblox-live-acceptance/v1",
        "status": "PASS" if not failed else "FAIL",
        "checks": checks,
        "failure_reasons": failed,
        "scope": {
            "online_rgbd_verified": checks["operation_rgbd_rate_measured"],
            "online_nvblox_verified": checks["nvblox_mesh_is_live_ros"],
            "live_g1_verified": checks["omnigibson_consumed_live_g1"],
            "camera_extrinsic_physically_validated": bool(
                (pose_tf.get("camera_extrinsic") or {}).get(
                    "physically_validated_complete_6dof", False
                )
            ),
            "physical_map_alignment_verified": False,
            "host_source_clock_sync_verified": bool(
                omnigibson.get("host_source_clock_sync_verified", False)
            ),
            "mesh_visual_quality_verified": False,
            "gui_video_verified": False,
        },
        "measured": {
            "rgbd_source": receiver,
            "nvblox_rates_hz": rates,
            "mesh_stream_input_hz": mesh.get("measured_input_hz"),
            "mesh_stream_published_updates": mesh.get("published_updates"),
            "mesh_vertices": latest_mesh.get("vertices"),
            "mesh_triangles": latest_mesh.get("triangles"),
            "mesh_blocks": latest_mesh.get("current"),
            "omnigibson_g1_states_received": omnigibson.get("received_states"),
            "omnigibson_g1_states_applied": omnigibson.get("applied_states"),
            "omnigibson_mesh_received": omnigibson.get("nvblox_mesh_received"),
            "omnigibson_mesh_applied": omnigibson.get("nvblox_mesh_applied"),
            "omnigibson_mesh_apply_ms": omnigibson.get("nvblox_mesh_apply_ms"),
            "omnigibson_host_receive_to_apply_ms": omnigibson.get(
                "host_receive_to_apply_ms"
            ),
            "omnigibson_render_fps": omnigibson.get("measured_render_fps"),
            "rerun_states_received": rerun.get("states_received"),
            "rerun_fk_received": rerun.get("fk_received"),
            "rerun_exact_seq_matches": rerun.get("state_fk_exact_seq_matches"),
            "rgb_base_pose_delta_ms": pose_tf.get("rgb_base_pose_delta_ms"),
        },
        "inputs": {
            "mesh_stream_report": str(args.mesh_stream_report),
            "omnigibson_report": str(args.omnigibson_report),
            "rerun_report": str(args.rerun_report),
            "pose_tf_report": str(args.pose_tf_report),
            "receiver_log": str(args.receiver_log),
            "ply": str(args.ply),
            "timings": str(args.timings),
            "rates": str(args.rates),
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
