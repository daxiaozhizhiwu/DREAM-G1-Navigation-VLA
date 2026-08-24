#!/usr/bin/env python3
"""Apply validated proxy-pool commands to an Isaac USD stage.

This program intentionally does not set ``OMNI_KIT_ACCEPT_EULA``.  It must only
be run after the operator has reviewed and explicitly accepted NVIDIA's EULA.
The resulting stage contains kinematic visual proxy cubes, not real assets or a
validated PhysX scene.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from dream.twin.object_pool import ObjectPoolAction, ObjectPoolCommand  # noqa: E402


def load_commands(path: Path) -> list[ObjectPoolCommand]:
    commands = []
    for line_number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        if not line.strip():
            continue
        try:
            commands.append(ObjectPoolCommand.from_dict(json.loads(line)))
        except (json.JSONDecodeError, TypeError, ValueError) as exc:
            raise ValueError(f"invalid command at line {line_number}: {exc}") from exc
    if not commands:
        raise ValueError("object-pool command stream is empty")
    return commands


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--commands", required=True, type=Path)
    parser.add_argument("--output-usd", required=True, type=Path)
    parser.add_argument("--report-output", required=True, type=Path)
    args = parser.parse_args()
    if args.output_usd.exists() or args.report_output.exists():
        raise FileExistsError("refusing to overwrite existing USD or report output")
    commands = load_commands(args.commands)

    from isaacsim import SimulationApp

    app = SimulationApp({"headless": True})
    try:
        import omni.usd
        from pxr import Gf, Sdf, UsdGeom

        context = omni.usd.get_context()
        context.new_stage()
        app.update()
        stage = context.get_stage()
        if stage is None:
            raise RuntimeError("Isaac USD context did not create a stage")
        UsdGeom.SetStageMetersPerUnit(stage, 1.0)
        UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
        UsdGeom.Xform.Define(stage, "/World")
        UsdGeom.Xform.Define(stage, "/World/TwinObjects")

        authored: dict[str, dict] = {}
        for command in commands:
            if command.action == ObjectPoolAction.ACTIVATE:
                primitive = command.payload.get("primitive", {})
                if primitive.get("kind") != "box":
                    raise ValueError(
                        f"Isaac proxy MVP only supports box, got {primitive.get('kind')}"
                    )
                pose = command.payload.get("pose", {})
                cube = UsdGeom.Cube.Define(stage, command.prim_path)
                cube.CreateSizeAttr(1.0)
                xformable = UsdGeom.Xformable(cube)
                translate = xformable.AddTranslateOp()
                orient = xformable.AddOrientOp()
                scale = xformable.AddScaleOp()
                position = [float(value) for value in pose["position_m"]]
                xyzw = [float(value) for value in pose["quaternion_xyzw"]]
                size = [float(value) for value in primitive["size_m"]]
                translate.Set(Gf.Vec3d(*position))
                orient.Set(Gf.Quatf(xyzw[3], Gf.Vec3f(*xyzw[:3])))
                scale.Set(Gf.Vec3f(*size))
                prim = cube.GetPrim()
                prim.CreateAttribute(
                    "dream:objectId", Sdf.ValueTypeNames.String
                ).Set(command.object_id)
                prim.CreateAttribute(
                    "dream:geometryStatus", Sdf.ValueTypeNames.String
                ).Set("observed_proxy_not_asset")
                prim.CreateAttribute(
                    "dream:physicsMode", Sdf.ValueTypeNames.String
                ).Set("kinematic_proxy_no_collision")
                prim.CreateAttribute(
                    "dream:trackingState", Sdf.ValueTypeNames.String
                ).Set(str(command.payload.get("tracking_state", "DETECTED")))
                authored[command.object_id] = {
                    "cube": cube,
                    "translate": translate,
                    "orient": orient,
                    "scale": scale,
                }
            else:
                record = authored.get(command.object_id)
                if record is None:
                    raise ValueError(
                        f"command {command.command_id} references unknown object {command.object_id}"
                    )
                if command.action == ObjectPoolAction.UPDATE_POSE:
                    position = [float(value) for value in command.payload["position_m"]]
                    xyzw = [float(value) for value in command.payload["quaternion_xyzw"]]
                    record["translate"].Set(Gf.Vec3d(*position))
                    record["orient"].Set(Gf.Quatf(xyzw[3], Gf.Vec3f(*xyzw[:3])))
                    primitive = command.payload.get("primitive")
                    if isinstance(primitive, dict) and "size_m" in primitive:
                        record["scale"].Set(
                            Gf.Vec3f(*(float(value) for value in primitive["size_m"]))
                        )
                elif command.action == ObjectPoolAction.MARK_LOST:
                    record["cube"].GetPrim().GetAttribute("dream:trackingState").Set(
                        "LOST"
                    )
                elif command.action == ObjectPoolAction.UPDATE_METADATA:
                    record["cube"].GetPrim().CreateAttribute(
                        "dream:parentId", Sdf.ValueTypeNames.String
                    ).Set(str(command.payload.get("parent_id") or ""))
            app.update()

        args.output_usd.parent.mkdir(parents=True, exist_ok=True)
        if not stage.GetRootLayer().Export(str(args.output_usd.resolve())):
            raise RuntimeError(f"failed to export USD: {args.output_usd}")
        report = {
            "schema_version": "dream/isaac-scene-twin-proxy-apply-report/v1",
            "commands": len(commands),
            "authored_prims": len(authored),
            "output_usd": str(args.output_usd.resolve()),
            "stage_meters_per_unit": float(UsdGeom.GetStageMetersPerUnit(stage)),
            "stage_up_axis": str(UsdGeom.GetStageUpAxis(stage)),
            "geometry": "observed_proxy_not_asset",
            "physx_tested": False,
            "collision_enabled": False,
            "live_stream_tested": False,
            "performance_claim": False,
        }
        args.report_output.parent.mkdir(parents=True, exist_ok=True)
        args.report_output.write_text(
            json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8"
        )
        print(json.dumps(report, indent=2, sort_keys=True))
    finally:
        app.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
