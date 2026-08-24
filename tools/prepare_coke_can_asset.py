#!/usr/bin/env python3
"""Build metric Coke-can visual, registration, collision, and USD assets.

Run this script from the ``isaacsim51`` environment.  The measured diameter
and height are authoritative; no scale is inferred from the generated mesh.
The source archive is only read and the output directory must be new / empty.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import shutil
import tempfile
import zipfile
from pathlib import Path
from typing import Any

import numpy as np


SCHEMA_VERSION = "dream/coke-can-asset-build/v1"
DEFAULT_DIAMETER_M = 0.058
DEFAULT_HEIGHT_M = 0.096
EXPECTED_TEXTURES = {
    "texture_pbr_20250901.png": "base_color",
    "texture_pbr_20250901_metallic.png": "metallic",
    "texture_pbr_20250901_roughness.png": "roughness",
    "texture_pbr_20250901_normal.png": "normal",
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-zip", required=True, type=Path)
    parser.add_argument("--output-dir", required=True, type=Path)
    parser.add_argument("--diameter-m", type=float, default=DEFAULT_DIAMETER_M)
    parser.add_argument("--height-m", type=float, default=DEFAULT_HEIGHT_M)
    parser.add_argument("--visual-faces", type=int, default=15_000)
    parser.add_argument("--texture-size", type=int, default=2048)
    args = parser.parse_args()
    if not math.isfinite(args.diameter_m) or args.diameter_m <= 0.0:
        parser.error("--diameter-m must be positive and finite")
    if not math.isfinite(args.height_m) or args.height_m <= 0.0:
        parser.error("--height-m must be positive and finite")
    if args.visual_faces < 1_000:
        parser.error("--visual-faces must be at least 1000")
    if args.texture_size < 256 or args.texture_size > 4096:
        parser.error("--texture-size must be within [256, 4096]")
    return args


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def safe_extract(archive: Path, destination: Path) -> list[str]:
    with zipfile.ZipFile(archive) as bundle:
        names: list[str] = []
        for info in bundle.infolist():
            member = Path(info.filename)
            if member.is_absolute() or ".." in member.parts:
                raise ValueError(f"unsafe ZIP member: {info.filename!r}")
            if info.is_dir():
                continue
            # Hunyuan's package is expected to be flat.  Reject hidden extras
            # instead of silently selecting an arbitrary OBJ or material.
            if len(member.parts) != 1:
                raise ValueError(f"unexpected nested ZIP member: {info.filename!r}")
            names.append(info.filename)
        obj_names = [name for name in names if name.lower().endswith(".obj")]
        if len(obj_names) != 1:
            raise ValueError(f"expected exactly one OBJ, found {obj_names}")
        missing = sorted(set(EXPECTED_TEXTURES) - set(names))
        if missing:
            raise ValueError(f"source archive is missing textures: {missing}")
        bundle.extractall(destination)
    return names


def obj_bounds(path: Path) -> tuple[np.ndarray, np.ndarray, int, int]:
    vertices: list[list[float]] = []
    faces = 0
    with path.open("r", encoding="utf-8", errors="strict") as stream:
        for line in stream:
            if line.startswith("v "):
                fields = line.split()
                vertices.append([float(value) for value in fields[1:4]])
            elif line.startswith("f "):
                faces += 1
    if not vertices or not faces:
        raise ValueError(f"OBJ has no mesh data: {path}")
    array = np.asarray(vertices, dtype=np.float64)
    if not np.all(np.isfinite(array)):
        raise ValueError("OBJ vertices contain non-finite values")
    return array.min(axis=0), array.max(axis=0), len(vertices), faces


def canonical_transform(
    minimum: np.ndarray,
    maximum: np.ndarray,
    diameter_m: float,
    height_m: float,
) -> tuple[np.ndarray, np.ndarray]:
    extents = maximum - minimum
    if np.any(extents <= 0.0):
        raise ValueError(f"source OBJ has invalid extents: {extents.tolist()}")
    # Source mesh: +Y up.  Canonical object frame: +Z up, +X front.  Generated
    # source +Z is chosen as front and +X as canonical +Y, preserving handedness.
    matrix = np.asarray(
        [
            [0.0, 0.0, diameter_m / extents[2]],
            [diameter_m / extents[0], 0.0, 0.0],
            [0.0, height_m / extents[1], 0.0],
        ],
        dtype=np.float64,
    )
    source_radial_center = np.asarray(
        [(minimum[0] + maximum[0]) * 0.5, minimum[1], (minimum[2] + maximum[2]) * 0.5],
        dtype=np.float64,
    )
    translation = -(matrix @ source_radial_center)
    return matrix, translation


def transform_obj(
    source: Path,
    destination: Path,
    matrix: np.ndarray,
    translation: np.ndarray,
    material_file: str,
) -> None:
    normal_matrix = np.linalg.inv(matrix).T
    output: list[str] = []
    saw_mtllib = False
    with source.open("r", encoding="utf-8", errors="strict") as stream:
        for line in stream:
            if line.startswith("mtllib "):
                if not saw_mtllib:
                    output.append(f"mtllib {material_file}\n")
                    saw_mtllib = True
                continue
            if line.startswith("v "):
                fields = line.split()
                point = matrix @ np.asarray(fields[1:4], dtype=np.float64) + translation
                output.append("v " + " ".join(f"{value:.9g}" for value in point) + "\n")
                continue
            if line.startswith("vn "):
                fields = line.split()
                normal = normal_matrix @ np.asarray(fields[1:4], dtype=np.float64)
                length = float(np.linalg.norm(normal))
                if length <= 1e-12:
                    raise ValueError("source OBJ contains a zero normal")
                normal /= length
                output.append("vn " + " ".join(f"{value:.9g}" for value in normal) + "\n")
                continue
            if line.startswith("usemtl "):
                output.append("usemtl CokeCanMaterial\n")
                continue
            output.append(line)
    if not saw_mtllib:
        output.insert(0, f"mtllib {material_file}\n")
    destination.write_text("".join(output), encoding="utf-8")


def write_pbr_mtl(path: Path, texture_prefix: str = "textures/") -> None:
    path.write_text(
        "\n".join(
            [
                "newmtl CokeCanMaterial",
                "Ka 0.2 0.2 0.2",
                "Kd 0.8 0.8 0.8",
                "Ks 0.0 0.0 0.0",
                "d 1.0",
                "illum 2",
                "Ns 0.0",
                f"map_Kd {texture_prefix}base_color.png",
                f"map_Pm {texture_prefix}metallic.png",
                f"map_Pr {texture_prefix}roughness.png",
                f"map_Bump -bm 1.0 {texture_prefix}normal.png",
                "",
            ]
        ),
        encoding="utf-8",
    )


def resize_textures(source_root: Path, output_root: Path, size: int) -> dict[str, Any]:
    from PIL import Image

    output_root.mkdir(parents=True, exist_ok=False)
    report: dict[str, Any] = {}
    for source_name, role in EXPECTED_TEXTURES.items():
        source = source_root / source_name
        with Image.open(source) as image:
            original_size = list(image.size)
            mode = "RGB" if role in {"base_color", "normal"} else "L"
            result = image.convert(mode)
            if result.size != (size, size):
                result = result.resize((size, size), Image.Resampling.LANCZOS)
            destination = output_root / f"{role}.png"
            result.save(destination, optimize=True)
        report[role] = {
            "source": source_name,
            "source_size": original_size,
            "runtime_size": [size, size],
            "sha256": sha256(destination),
        }
    return report


def write_collision_mesh(path: Path, diameter_m: float, height_m: float) -> dict[str, int]:
    import trimesh

    mesh = trimesh.creation.cylinder(radius=diameter_m * 0.5, height=height_m, sections=32)
    mesh.apply_translation([0.0, 0.0, height_m * 0.5])
    path.write_text(trimesh.exchange.obj.export_obj(mesh), encoding="utf-8")
    return {"vertices": int(len(mesh.vertices)), "faces": int(len(mesh.faces))}


def write_usd(
    obj_path: Path,
    usd_path: Path,
    diameter_m: float,
    height_m: float,
) -> dict[str, int]:
    import trimesh

    loaded = trimesh.load(obj_path, force="mesh", process=False)
    vertices = np.asarray(loaded.vertices, dtype=np.float32)
    faces = np.asarray(loaded.faces, dtype=np.int64)
    if faces.ndim != 2 or faces.shape[1] != 3:
        raise ValueError("runtime OBJ must contain triangular faces")
    uv = getattr(loaded.visual, "uv", None)
    if uv is None or np.asarray(uv).shape != (len(vertices), 2):
        raise ValueError("runtime OBJ lost its UV coordinates during conversion")
    uv_array = np.asarray(uv, dtype=np.float32)

    normals = np.asarray(loaded.vertex_normals, dtype=np.float32)

    def vec3_rows(values: np.ndarray) -> str:
        return ",\n            ".join(
            f"({float(row[0]):.9g}, {float(row[1]):.9g}, {float(row[2]):.9g})"
            for row in values
        )

    def vec2_rows(values: np.ndarray) -> str:
        return ",\n            ".join(
            f"({float(row[0]):.9g}, {float(row[1]):.9g})" for row in values
        )

    counts = ", ".join("3" for _ in range(len(faces)))
    indices = ", ".join(str(int(value)) for value in faces.reshape(-1))
    # Text USDA avoids starting a full Kit process merely to expose pxr.  It is
    # a normal USD layer and is subsequently parsed and loaded by OmniGibson.
    text = f'''#usda 1.0
(
    defaultPrim = "coke_can_v1"
    metersPerUnit = 1
    upAxis = "Z"
)

def Xform "coke_can_v1" (
    customData = {{
        string "dream:asset_id" = "coke_can_v1"
        double "dream:measured_diameter_m" = {diameter_m:.9g}
        double "dream:measured_height_m" = {height_m:.9g}
        string "dream:object_origin" = "bottom_center"
    }}
)
{{
    def Xform "base_link" (
        prepend apiSchemas = ["PhysicsRigidBodyAPI"]
    )
    {{
        bool physics:kinematicEnabled = 1

        def Mesh "visual_mesh"
        {{
            uniform bool doubleSided = 0
            float3[] extent = [(-{diameter_m / 2:.9g}, -{diameter_m / 2:.9g}, 0), ({diameter_m / 2:.9g}, {diameter_m / 2:.9g}, {height_m:.9g})]
            int[] faceVertexCounts = [{counts}]
            int[] faceVertexIndices = [{indices}]
            rel material:binding = </coke_can_v1/Looks/CokeCanMaterial>
            normal3f[] normals = [
                {vec3_rows(normals)}
            ] (
                interpolation = "vertex"
            )
            point3f[] points = [
                {vec3_rows(vertices)}
            ]
            texCoord2f[] primvars:st = [
                {vec2_rows(uv_array)}
            ] (
                interpolation = "vertex"
            )
            uniform token subdivisionScheme = "none"
        }}

        def Cylinder "collision" (
            prepend apiSchemas = ["PhysicsCollisionAPI"]
        )
        {{
            uniform token axis = "Z"
            double height = {height_m:.9g}
            double radius = {diameter_m / 2:.9g}
            token visibility = "invisible"
            double3 xformOp:translate = (0, 0, {height_m / 2:.9g})
            uniform token[] xformOpOrder = ["xformOp:translate"]
        }}
    }}

    def Scope "Looks"
    {{
        def Material "CokeCanMaterial"
        {{
            token outputs:surface.connect = </coke_can_v1/Looks/CokeCanMaterial/PreviewSurface.outputs:surface>

            def Shader "PreviewSurface"
            {{
                uniform token info:id = "UsdPreviewSurface"
                color3f inputs:diffuseColor.connect = </coke_can_v1/Looks/CokeCanMaterial/BaseColorTexture.outputs:rgb>
                float inputs:metallic.connect = </coke_can_v1/Looks/CokeCanMaterial/MetallicTexture.outputs:r>
                normal3f inputs:normal.connect = </coke_can_v1/Looks/CokeCanMaterial/NormalTexture.outputs:rgb>
                float inputs:roughness.connect = </coke_can_v1/Looks/CokeCanMaterial/RoughnessTexture.outputs:r>
                token outputs:surface
            }}

            def Shader "STReader"
            {{
                uniform token info:id = "UsdPrimvarReader_float2"
                token inputs:varname = "st"
                float2 outputs:result
            }}

            def Shader "BaseColorTexture"
            {{
                uniform token info:id = "UsdUVTexture"
                asset inputs:file = @textures/base_color.png@
                token inputs:sourceColorSpace = "sRGB"
                float2 inputs:st.connect = </coke_can_v1/Looks/CokeCanMaterial/STReader.outputs:result>
                token inputs:wrapS = "repeat"
                token inputs:wrapT = "repeat"
                float3 outputs:rgb
            }}

            def Shader "MetallicTexture"
            {{
                uniform token info:id = "UsdUVTexture"
                asset inputs:file = @textures/metallic.png@
                token inputs:sourceColorSpace = "raw"
                float2 inputs:st.connect = </coke_can_v1/Looks/CokeCanMaterial/STReader.outputs:result>
                token inputs:wrapS = "repeat"
                token inputs:wrapT = "repeat"
                float outputs:r
            }}

            def Shader "RoughnessTexture"
            {{
                uniform token info:id = "UsdUVTexture"
                asset inputs:file = @textures/roughness.png@
                token inputs:sourceColorSpace = "raw"
                float2 inputs:st.connect = </coke_can_v1/Looks/CokeCanMaterial/STReader.outputs:result>
                token inputs:wrapS = "repeat"
                token inputs:wrapT = "repeat"
                float outputs:r
            }}

            def Shader "NormalTexture"
            {{
                uniform token info:id = "UsdUVTexture"
                asset inputs:file = @textures/normal.png@
                token inputs:sourceColorSpace = "raw"
                float2 inputs:st.connect = </coke_can_v1/Looks/CokeCanMaterial/STReader.outputs:result>
                token inputs:wrapS = "repeat"
                token inputs:wrapT = "repeat"
                float3 outputs:rgb
            }}
        }}
    }}

}}
'''
    usd_path.write_text(text, encoding="utf-8")
    return {"vertices": int(len(vertices)), "faces": int(len(faces))}


def main() -> int:
    args = parse_args()
    archive = args.input_zip.expanduser().resolve()
    output = args.output_dir.expanduser().resolve()
    if not archive.is_file():
        raise FileNotFoundError(archive)
    if output.exists() and any(output.iterdir()):
        raise FileExistsError(f"refusing non-empty output directory: {output}")
    output.mkdir(parents=True, exist_ok=True)
    visual = output / "visual"
    registration = output / "registration"
    collision = output / "collision"
    visual.mkdir()
    registration.mkdir()
    collision.mkdir()

    import pymeshlab

    with tempfile.TemporaryDirectory(prefix="dream_coke_asset_") as temp_name:
        temp = Path(temp_name)
        members = safe_extract(archive, temp)
        source_obj = next(temp / name for name in members if name.lower().endswith(".obj"))
        source_min, source_max, source_vertices, source_faces = obj_bounds(source_obj)
        if args.visual_faces >= source_faces:
            raise ValueError("runtime face target must be lower than the source face count")
        mesh_set = pymeshlab.MeshSet()
        mesh_set.load_new_mesh(str(source_obj))
        mesh_set.meshing_decimation_quadric_edge_collapse_with_texture(
            targetfacenum=args.visual_faces,
            qualitythr=0.5,
            preservenormal=True,
            preserveboundary=True,
        )
        decimated = temp / "decimated.obj"
        mesh_set.save_current_mesh(str(decimated), save_textures=False)
        decimated_min, decimated_max, _, _ = obj_bounds(decimated)
        # Decimation can remove a handful of extrema.  Apply the measured size
        # after decimation so the shipped runtime mesh, not only its 50k source,
        # has exactly the measured diameter and height.
        matrix, translation = canonical_transform(
            decimated_min, decimated_max, args.diameter_m, args.height_m
        )

        runtime_obj = visual / "coke_can_v1.obj"
        transform_obj(decimated, runtime_obj, matrix, translation, "coke_can_v1.mtl")
        write_pbr_mtl(visual / "coke_can_v1.mtl")
        texture_report = resize_textures(temp, visual / "textures", args.texture_size)
        runtime_min, runtime_max, runtime_vertices, runtime_faces = obj_bounds(runtime_obj)

        registration_obj = registration / "coke_can_v1_registration.obj"
        shutil.copy2(runtime_obj, registration_obj)
        write_pbr_mtl(registration / "coke_can_v1_registration.mtl", "../visual/textures/")
        registration_text = registration_obj.read_text(encoding="utf-8").replace(
            "mtllib coke_can_v1.mtl", "mtllib coke_can_v1_registration.mtl", 1
        )
        registration_obj.write_text(registration_text, encoding="utf-8")

        collision_stats = write_collision_mesh(
            collision / "coke_can_v1_collision.obj", args.diameter_m, args.height_m
        )
        usd_stats = write_usd(
            runtime_obj, visual / "coke_can_v1.usda", args.diameter_m, args.height_m
        )

    expected_min = np.asarray([-args.diameter_m / 2, -args.diameter_m / 2, 0.0])
    expected_max = np.asarray([args.diameter_m / 2, args.diameter_m / 2, args.height_m])
    bbox_error = float(
        max(np.max(np.abs(runtime_min - expected_min)), np.max(np.abs(runtime_max - expected_max)))
    )
    if bbox_error > 2.0e-7:
        raise RuntimeError(f"metric canonicalization bbox error is too large: {bbox_error}")

    build = {
        "schema_version": SCHEMA_VERSION,
        "asset_id": "coke_can_v1",
        "semantic_class": "cola_can",
        "source": {
            "archive": str(archive),
            "archive_sha256": sha256(archive),
            "obj_vertices": source_vertices,
            "obj_faces": source_faces,
            "obj_bounds": {"min": source_min.tolist(), "max": source_max.tolist()},
            "decimated_obj_bounds_before_metric_scale": {
                "min": decimated_min.tolist(),
                "max": decimated_max.tolist(),
            },
            "source_up_axis": "+Y",
        },
        "measurement": {
            "diameter_m": args.diameter_m,
            "height_m": args.height_m,
            "provided_by_user": True,
            "mass_kg": None,
        },
        "canonical_frame": {
            "origin": "bottom_center",
            "front_axis": "+X",
            "up_axis": "+Z",
            "canonical_from_source_linear": matrix.tolist(),
            "canonical_from_source_translation_m": translation.tolist(),
        },
        "runtime_visual": {
            "obj": "visual/coke_can_v1.obj",
            "usd": "visual/coke_can_v1.usda",
            "vertices": runtime_vertices,
            "faces": runtime_faces,
            "usd_vertices": usd_stats["vertices"],
            "usd_faces": usd_stats["faces"],
            "bbox_min_m": runtime_min.tolist(),
            "bbox_max_m": runtime_max.tolist(),
            "bbox_error_m": bbox_error,
            "textures": texture_report,
        },
        "registration": {
            "mesh": "registration/coke_can_v1_registration.obj",
            "faces": runtime_faces,
            "symmetry": {"type": "continuous_axial", "axis": "+Z"},
        },
        "collision": {
            "mesh": "collision/coke_can_v1_collision.obj",
            "type": "32-sided convex cylinder",
            **collision_stats,
        },
        "claims": {
            "metric_size": "measured diameter and height",
            "visual_geometry": "Hunyuan3D generated, texture-aware decimated",
            "mass_or_inertia_measured": False,
            "physical_dynamics_validated": False,
        },
    }
    (output / "asset_build.json").write_text(
        json.dumps(build, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    print(json.dumps(build, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
