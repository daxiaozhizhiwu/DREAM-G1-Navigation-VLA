#!/usr/bin/env python3
"""Prepare kinematic Isaac commands from ObjectTwinState JSONL.

This legacy converter remains intentionally dry-run only.  Live proxy-object
synchronization now uses ``run_live_scene_twin.py`` and the dedicated object
port on ``simulated_omnigibson_zmq_server.py``; this file is retained for
recorded-state compatibility and must not be described as live synchronization.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

import numpy as np


ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from dream.twin.asset_registry import AssetRegistry  # noqa: E402
from dream.twin.frame_conventions import validate_rigid_transform  # noqa: E402
from dream.twin.isaac_bridge import IsaacTwinBridgeDryRun  # noqa: E402
from dream.twin.replay import read_states_jsonl  # noqa: E402


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--states", required=True, type=Path)
    parser.add_argument("--asset-registry", required=True, type=Path)
    parser.add_argument("--sim-map-npy", type=Path)
    parser.add_argument(
        "--allow-uncalibrated-identity",
        action="store_true",
        help="Use identity sim_T_map for protocol dry-run only",
    )
    parser.add_argument("--output-jsonl", required=True, type=Path)
    args = parser.parse_args()
    if bool(args.sim_map_npy) == bool(args.allow_uncalibrated_identity):
        parser.error(
            "choose exactly one of --sim-map-npy or --allow-uncalibrated-identity"
        )
    return args


def main() -> int:
    args = parse_args()
    states = read_states_jsonl(args.states)
    registry = AssetRegistry.load(args.asset_registry)
    sim_T_map = (
        np.eye(4, dtype=np.float64)
        if args.allow_uncalibrated_identity
        else validate_rigid_transform(
            np.load(args.sim_map_npy, allow_pickle=False), "sim_T_map"
        )
    )
    bridge = IsaacTwinBridgeDryRun(sim_T_map)
    destination = args.output_jsonl.expanduser().resolve()
    if destination.exists():
        raise FileExistsError(f"refusing to overwrite bridge output: {destination}")
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = destination.with_name(f".{destination.name}.{os.getpid()}.tmp")
    commands = 0
    with temporary.open("x", encoding="utf-8") as handle:
        for state in states:
            command = bridge.prepare(state, registry.get(state.asset_id))
            if command is None:
                continue
            handle.write(json.dumps(command.to_dict(), sort_keys=True))
            handle.write("\n")
            commands += 1
        handle.flush()
        os.fsync(handle.fileno())
    os.replace(temporary, destination)
    print(
        json.dumps(
            {
                "schema_version": "dream/isaac-twin-bridge-report/v1",
                "mode": "dry_run_no_simulator_mutation",
                "commands": commands,
                "output_jsonl": str(destination),
                "sim_map_calibrated": not args.allow_uncalibrated_identity,
                "live_isaac_verified": False,
            },
            indent=2,
            sort_keys=True,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
