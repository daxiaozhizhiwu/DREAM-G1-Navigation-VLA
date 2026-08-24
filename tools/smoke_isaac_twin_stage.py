#!/usr/bin/env python3
"""Headless Isaac Sim smoke test for one prepared twin command.

This proves that the installed Isaac runtime can author and read back a Prim
transform.  It does not load an object USD, run PhysX, or claim live bridge
operation.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--commands", required=True, type=Path)
    return parser.parse_args()


def first_command(path: Path) -> dict:
    with path.expanduser().resolve().open("r", encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                value = json.loads(line)
                if not isinstance(value, dict):
                    raise ValueError("Isaac command must be a JSON object")
                return value
    raise ValueError("Isaac command JSONL is empty")


def main() -> int:
    args = parse_args()
    command = first_command(args.commands)
    from isaacsim import SimulationApp

    app = SimulationApp({"headless": True})
    try:
        import omni.usd
        from pxr import Gf, UsdGeom

        context = omni.usd.get_context()
        context.new_stage()
        app.update()
        stage = context.get_stage()
        if stage is None:
            raise RuntimeError("Isaac USD context did not create a stage")
        UsdGeom.SetStageMetersPerUnit(stage, 1.0)
        UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
        xform = UsdGeom.Xform.Define(stage, str(command["prim_path"]))
        position = [float(value) for value in command["position_m"]]
        xyzw = [float(value) for value in command["quaternion_xyzw"]]
        translate_op = xform.AddTranslateOp()
        orient_op = xform.AddOrientOp()
        translate_op.Set(Gf.Vec3d(*position))
        orient_op.Set(Gf.Quatf(xyzw[3], Gf.Vec3f(*xyzw[:3])))
        app.update()
        read_position = list(translate_op.Get())
        read_quaternion = orient_op.Get()
        read_xyzw = [
            float(read_quaternion.GetImaginary()[0]),
            float(read_quaternion.GetImaginary()[1]),
            float(read_quaternion.GetImaginary()[2]),
            float(read_quaternion.GetReal()),
        ]
        report = {
            "schema_version": "dream/isaac-twin-stage-smoke/v1",
            "isaac_runtime_started": True,
            "prim_valid": bool(xform.GetPrim().IsValid()),
            "prim_path": str(xform.GetPath()),
            "stage_meters_per_unit": float(UsdGeom.GetStageMetersPerUnit(stage)),
            "stage_up_axis": str(UsdGeom.GetStageUpAxis(stage)),
            "position_m_readback": [float(value) for value in read_position],
            "quaternion_xyzw_readback": read_xyzw,
            "loaded_visual_usd": False,
            "physx_tested": False,
            "live_bridge_tested": False,
        }
        print(json.dumps(report, indent=2, sort_keys=True))
    finally:
        app.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
