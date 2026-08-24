#!/usr/bin/env python3
"""Extract the final, clear-aware nvblox triangle mesh from a Rerun recording."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
from typing import Any

import numpy as np


MESH_COMPONENTS = (
    "Mesh3D:vertex_positions",
    "Mesh3D:triangle_indices",
    "Mesh3D:vertex_colors",
)


def atomic_json(path: Path, value: Any) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(
        json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    os.replace(temporary, path)


def unpack_rgba32(values: list[int], count: int) -> np.ndarray:
    """Decode Rerun's most-significant-R / least-significant-A RGBA32."""

    if not values:
        return np.full((count, 4), 255, dtype=np.uint8)
    packed = np.asarray(values, dtype=np.uint32).reshape(-1)
    if packed.shape[0] != count:
        raise ValueError(
            f"vertex color count {packed.shape[0]} differs from vertex count {count}"
        )
    return np.column_stack(
        (
            (packed >> 24) & 0xFF,
            (packed >> 16) & 0xFF,
            (packed >> 8) & 0xFF,
            packed & 0xFF,
        )
    ).astype(np.uint8)


def extract_final_mesh(recording_path: Path) -> dict[str, Any]:
    import rerun.dataframe as rdf

    recording = rdf.load_recording(recording_path)
    columns = [
        column
        for column in recording.schema().component_columns()
        if column.entity_path.startswith("/world/nvblox_mesh/block_")
        and column.component in MESH_COMPONENTS
    ]
    entities = sorted({column.entity_path for column in columns})
    if not entities:
        raise RuntimeError("recording contains no /world/nvblox_mesh/block_* Mesh3D data")

    view = recording.view(
        index="nvblox_mesh_seq",
        contents={"/world/nvblox_mesh/**": list(MESH_COMPONENTS)},
    )
    index_table = view.select(columns=["nvblox_mesh_seq"]).read_all()
    index_values = [
        int(value)
        for value in index_table.column("nvblox_mesh_seq").to_pylist()
        if value is not None
    ]
    if not index_values:
        raise RuntimeError("recording has no nvblox_mesh_seq samples")
    final_sequence = max(index_values)
    # fill_latest_at applies Rerun clear/tombstone semantics. Selecting only the
    # final sequence therefore reconstructs the final visible block set without
    # replaying stale or deleted blocks.
    final_table = (
        view.fill_latest_at()
        .using_index_values([final_sequence])
        .select()
        .read_all()
    )
    if final_table.num_rows != 1:
        raise RuntimeError(
            f"expected one final mesh row, received {final_table.num_rows}"
        )
    row = final_table.to_pylist()[0]

    vertices_parts: list[np.ndarray] = []
    triangles_parts: list[np.ndarray] = []
    colors_parts: list[np.ndarray] = []
    active_entities: list[str] = []
    vertex_offset = 0
    for entity in entities:
        raw_vertices = row.get(f"{entity}:Mesh3D:vertex_positions") or []
        raw_triangles = row.get(f"{entity}:Mesh3D:triangle_indices") or []
        if not raw_vertices or not raw_triangles:
            continue
        vertices = np.asarray(raw_vertices, dtype=np.float32).reshape((-1, 3))
        triangles = np.asarray(raw_triangles, dtype=np.uint32).reshape((-1, 3))
        if triangles.size and int(triangles.max()) >= vertices.shape[0]:
            raise ValueError(f"triangle index outside vertex array for {entity}")
        colors = unpack_rgba32(
            row.get(f"{entity}:Mesh3D:vertex_colors") or [], vertices.shape[0]
        )
        finite = np.isfinite(vertices).all(axis=1)
        if not np.all(finite):
            raise ValueError(f"non-finite nvblox vertex in {entity}")
        vertices_parts.append(vertices)
        triangles_parts.append(triangles + np.uint32(vertex_offset))
        colors_parts.append(colors)
        active_entities.append(entity)
        vertex_offset += vertices.shape[0]

    if not vertices_parts:
        raise RuntimeError("final nvblox state contains no active triangle blocks")
    vertices = np.ascontiguousarray(np.concatenate(vertices_parts), dtype=np.float32)
    triangles = np.ascontiguousarray(np.concatenate(triangles_parts), dtype=np.uint32)
    colors = np.ascontiguousarray(np.concatenate(colors_parts), dtype=np.uint8)
    return {
        "vertices": vertices,
        "triangles": triangles,
        "colors": colors,
        "final_sequence": final_sequence,
        "recorded_entity_count": len(entities),
        "active_entity_count": len(active_entities),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--recording", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--report", type=Path, default=None)
    args = parser.parse_args()

    recording = args.recording.expanduser().resolve()
    output = args.output.expanduser().resolve()
    report = (
        args.report.expanduser().resolve()
        if args.report is not None
        else output.with_suffix(".json")
    )
    if not recording.is_file():
        raise FileNotFoundError(f"Rerun recording not found: {recording}")
    output.parent.mkdir(parents=True, exist_ok=True)
    extracted = extract_final_mesh(recording)
    temporary = output.with_suffix(output.suffix + ".tmp")
    with temporary.open("wb") as handle:
        np.savez_compressed(
            handle,
            vertices=extracted.pop("vertices"),
            triangles=extracted.pop("triangles"),
            colors=extracted.pop("colors"),
        )
    os.replace(temporary, output)
    with np.load(output) as mesh:
        vertex_count = int(mesh["vertices"].shape[0])
        triangle_count = int(mesh["triangles"].shape[0])
        bounds = np.stack(
            (mesh["vertices"].min(axis=0), mesh["vertices"].max(axis=0))
        ).astype(float)
    payload = {
        "schema_version": "dream/nvblox-rerun-final-mesh/v1",
        "source_recording": str(recording),
        "output_mesh": str(output),
        "frame_id": "map",
        "clear_semantics_applied": True,
        "vertex_count": vertex_count,
        "triangle_count": triangle_count,
        "bounds_min_max_m": bounds.tolist(),
        **extracted,
    }
    atomic_json(report, payload)
    print(json.dumps(payload, ensure_ascii=False, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
