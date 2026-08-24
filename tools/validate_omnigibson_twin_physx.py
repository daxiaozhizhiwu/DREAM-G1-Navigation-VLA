#!/usr/bin/env python3
"""Live OmniGibson object-pool readback and PhysX contact test.

The tool does not accept NVIDIA's EULA on behalf of the operator.  Run it only
after explicit acceptance.  With ``--asset-catalog`` it also loads and moves a
real OmniGibson DatasetObject Mesh through the same online adapter.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np


ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from dream.twin.object_pool import (  # noqa: E402
    ObjectPoolAction,
    ObjectPoolCommand,
    prim_path_for_object,
)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--physics-steps", type=int, default=240)
    parser.add_argument("--contact-tolerance-m", type=float, default=0.02)
    parser.add_argument("--asset-catalog", type=Path)
    parser.add_argument("--dataset-object-id", default="table_1")
    parser.add_argument("--dataset-collision", action="store_true")
    parser.add_argument("--headless", action="store_true")
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(f"refusing to overwrite PhysX report: {args.output}")

    import torch as th
    import omnigibson as og
    from omnigibson.macros import gm

    from dream.twin.omnigibson_pool import OmniGibsonObjectPoolAdapter
    from dream.twin.omnigibson_assets import OmniGibsonDatasetAssetCatalog

    if args.headless:
        gm.HEADLESS = True
    gm.USE_GPU_DYNAMICS = False
    gm.ENABLE_OBJECT_STATES = False
    gm.ENABLE_TRANSITION_RULES = False
    cfg = {
        "env": {"action_frequency": 30, "physics_frequency": 120},
        "scene": {"type": "Scene"},
        "robots": [],
        "objects": [
            {
                "type": "PrimitiveObject",
                "name": "twin_physx_floor",
                "primitive_type": "Cube",
                "scale": [2.0, 2.0, 0.1],
                "fixed_base": True,
                "position": [0.0, 0.0, -0.05],
                "orientation": [0.0, 0.0, 0.0, 1.0],
                "include_default_states": False,
            },
            {
                "type": "PrimitiveObject",
                "name": "twin_physx_drop_box",
                "primitive_type": "Cube",
                "scale": [0.1, 0.1, 0.1],
                "fixed_base": False,
                "visual_only": False,
                "position": [0.0, 0.0, 0.6],
                "orientation": [0.0, 0.0, 0.0, 1.0],
                "include_default_states": False,
            },
        ],
    }
    started = time.perf_counter()
    env = og.Environment(configs=cfg)
    try:
        floor = env.scene.object_registry("name", "twin_physx_floor", None)
        drop = env.scene.object_registry("name", "twin_physx_drop_box", None)
        initial_position, _ = drop.get_position_orientation(frame="world")
        initial_z = float(initial_position[2])
        for _ in range(max(1, args.physics_steps)):
            og.sim.step()
        og.sim.render()
        og.sim.update_handles()
        final_position, _ = drop.get_position_orientation(frame="world")
        floor_min, floor_max = floor.aabb
        drop_min, drop_max = drop.aabb
        final_z = float(final_position[2])
        contact_gap = float(drop_min[2] - floor_max[2])
        fell_under_gravity = initial_z - final_z > 0.2
        resting_contact = abs(contact_gap) <= args.contact_tolerance_m
        not_tunneled = float(drop_min[2]) >= float(floor_min[2])

        asset_catalog = (
            None
            if args.asset_catalog is None
            else OmniGibsonDatasetAssetCatalog.load(args.asset_catalog)
        )
        adapter = OmniGibsonObjectPoolAdapter(
            env,
            og,
            th,
            collision_enabled=False,
            dataset_collision_enabled=bool(args.dataset_collision),
            asset_catalog=asset_catalog,
            asset_mode="dataset_required" if asset_catalog is not None else "proxy",
            require_calibration=True,
            render_after_command=True,
        )
        sync_object_id = (
            args.dataset_object_id if asset_catalog is not None else "physx_sync_probe"
        )
        activate = ObjectPoolCommand(
            command_id="cmd_00000000",
            seq=0,
            stamp_ns=time.time_ns(),
            action=ObjectPoolAction.ACTIVATE,
            object_id=sync_object_id,
            prim_path=prim_path_for_object(sync_object_id),
            payload={
                "pose": {
                    "frame_id": "sim",
                    "position_m": [0.3, 0.0, 0.2],
                    "quaternion_xyzw": [0.0, 0.0, 0.0, 1.0],
                },
                "primitive": {"kind": "box", "size_m": [0.1, 0.2, 0.3]},
                "semantic_class": "table" if asset_catalog is not None else "sync_probe",
                "asset_id": "proxy_table" if asset_catalog is not None else "proxy_sync_probe",
                "tracking_state": "DETECTED",
                "calibration_id": "physx_acceptance_sim_frame",
                "source_frame_id": "map",
            },
        )
        first_readback = adapter.apply(activate)
        update = ObjectPoolCommand(
            command_id="cmd_00000001",
            seq=1,
            stamp_ns=time.time_ns(),
            action=ObjectPoolAction.UPDATE_POSE,
            object_id=sync_object_id,
            prim_path=prim_path_for_object(sync_object_id),
            payload={
                "frame_id": "sim",
                "position_m": [0.5, 0.1, 0.25],
                "quaternion_xyzw": [0.0, 0.0, 0.0, 1.0],
                "calibration_id": "physx_acceptance_sim_frame",
                "source_frame_id": "map",
            },
        )
        second_readback = adapter.apply(update)
        readback_error = float(
            np.linalg.norm(
                np.asarray(second_readback["position_m"]) - np.asarray(update.payload["position_m"])
            )
        )
        sync_pass = readback_error <= 1.0e-4
        report = {
            "schema_version": "dream/omnigibson-twin-physx-acceptance/v2",
            "status": (
                "PASS" if fell_under_gravity and resting_contact and not_tunneled and sync_pass else "FAIL"
            ),
            "omnigibson_runtime_started": True,
            "physics_steps": int(args.physics_steps),
            "physics": {
                "initial_z_m": initial_z,
                "final_z_m": final_z,
                "contact_gap_m": contact_gap,
                "fell_under_gravity": fell_under_gravity,
                "resting_contact": resting_contact,
                "not_tunneled": not_tunneled,
            },
            "twin_sync": {
                "activate_readback": first_readback,
                "update_readback": second_readback,
                "position_readback_error_m": readback_error,
                "passed": sync_pass,
            },
            "elapsed_wall_sec": time.perf_counter() - started,
            "mesh_loaded": second_readback.get("representation") == "dataset_object",
            "test_geometry": (
                "OmniGibson DatasetObject plus primitive gravity/contact probes"
                if asset_catalog is not None
                else "OmniGibson PrimitiveObject only"
            ),
            "asset_catalog": (
                None if asset_catalog is None else asset_catalog.summary()
            ),
            "dataset_collision_enabled": bool(args.dataset_collision),
            "live_g1_stream_tested": False,
            "performance_claim": False,
        }
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(
            json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8"
        )
        print(json.dumps(report, indent=2, sort_keys=True))
        return 0 if report["status"] == "PASS" else 2
    finally:
        og.shutdown()


if __name__ == "__main__":
    raise SystemExit(main())
