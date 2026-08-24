#!/usr/bin/env python3
"""Prepare a new G1 run from a prebuilt semantic map and scene graph."""

from __future__ import annotations

import argparse
import json
import os
import shutil
import sys
from datetime import datetime
from pathlib import Path
from typing import Any

import yaml

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from dream.baseline import load_baseline_manifest, verify_baseline_package  # noqa: E402


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--baseline-run")
    source.add_argument("--baseline-package")
    parser.add_argument("--baseline-scene-graph-dir", default="", help="Directory containing object_registry.json.")
    parser.add_argument("--output-dir", default="", help="New run directory; a timestamped directory is used by default.")
    parser.add_argument("--runs-root", default="", help="Root for timestamped repeatable runs when --output-dir is omitted.")
    parser.add_argument("--session-name", default="", help="Optional readable suffix for the new run directory.")
    parser.add_argument(
        "--fine-grained-policy",
        choices=["reinspect", "carry"],
        default="reinspect",
        help="Reinspect fixtures for current tabletop state, or carry old fine-grained objects unchanged.",
    )
    parser.add_argument("--resume-pose-mode", choices=["auto_relocalize", "manual_current_xyt", "same_frame"], default="auto_relocalize")
    return parser.parse_args()


def atomic_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    temporary.write_text(text, encoding="utf-8")
    os.replace(temporary, path)


def load_json(path: Path) -> dict[str, Any]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise ValueError(f"JSON object required: {path}")
    return payload


def resolve_semantic_map(run_dir: Path) -> Path:
    for name in ("semantic_map.pkl", "semantic_map_live.pkl"):
        path = run_dir / name
        if path.is_file():
            return path
    snapshots = sorted(run_dir.glob("semantic_map_auto_*.pkl"))
    if snapshots:
        return snapshots[-1]
    raise FileNotFoundError(f"no semantic map pickle in {run_dir}")


def resolve_total_graph(run_dir: Path) -> Path:
    candidates = [
        run_dir / "total_scene_graph_latest.json",
        run_dir / "total_scene_graph" / "total_scene_graph.json",
    ]
    for path in candidates:
        if path.is_file():
            return path
    raise FileNotFoundError(f"no cumulative scene graph in {run_dir}")


def is_local_node(node_id: str, node: Any) -> bool:
    return "::local::" in node_id or (isinstance(node, dict) and node.get("source") == "local_fine_grained_image")


def without_fine_grained(graph: dict[str, Any]) -> dict[str, Any]:
    result = json.loads(json.dumps(graph))
    nodes = result.get("nodes") if isinstance(result.get("nodes"), dict) else {}
    dropped = {str(node_id) for node_id, node in nodes.items() if is_local_node(str(node_id), node)}
    result["nodes"] = {node_id: node for node_id, node in nodes.items() if str(node_id) not in dropped}
    result["edges"] = [
        edge
        for edge in (result.get("edges") or [])
        if str(edge.get("child_id") or edge.get("target") or "") not in dropped
        and str(edge.get("parent_id") or edge.get("source") or "") not in dropped
    ]
    for node in result["nodes"].values():
        if isinstance(node, dict):
            node["children"] = [child for child in (node.get("children") or []) if str(child) not in dropped]
    result["inspection_history"] = []
    result.setdefault("summary", {})["baseline_fine_grained_objects_removed"] = len(dropped)
    result["baseline_policy"] = "reinspect_dynamic_fine_grained_objects"
    return result


def copy_baseline_navigation_map(
    run_dir: Path,
    output_dir: Path,
    *,
    source_yaml: Path | None = None,
    source_pgm: Path | None = None,
) -> dict[str, str]:
    destination = output_dir / "baseline_navigation_map"
    destination.mkdir(parents=True, exist_ok=True)
    source_yaml = source_yaml or run_dir / "nav_map_latest.yaml"
    source_pgm = source_pgm or run_dir / "nav_map_latest.pgm"
    if not source_yaml.is_file() or not source_pgm.is_file():
        return {}
    target_pgm = destination / "map.pgm"
    target_yaml = destination / "map.yaml"
    shutil.copy2(source_pgm, target_pgm)
    metadata = yaml.safe_load(source_yaml.read_text(encoding="utf-8")) or {}
    metadata["image"] = "map.pgm"
    atomic_text(target_yaml, yaml.safe_dump(metadata, sort_keys=False, allow_unicode=True))
    return {"yaml": str(target_yaml), "pgm": str(target_pgm)}


def package_asset(package_dir: Path, manifest: dict[str, Any], role: str) -> Path | None:
    record = (manifest.get("assets") or {}).get(role)
    if not isinstance(record, dict) or not record.get("path"):
        return None
    return (package_dir / str(record["path"])).resolve()


def ensure_run_is_outside_baseline(output_dir: Path, baseline_root: Path) -> None:
    if output_dir == baseline_root or baseline_root in output_dir.parents:
        raise ValueError(
            f"incremental output must be outside the immutable baseline package: {baseline_root}"
        )


def main() -> None:
    args = parse_args()
    baseline_package = (
        Path(args.baseline_package).expanduser().resolve() if args.baseline_package else None
    )
    package_manifest: dict[str, Any] | None = None
    baseline_verification: dict[str, Any] | None = None
    if baseline_package is not None:
        verification = verify_baseline_package(baseline_package)
        baseline_verification = verification.to_dict()
        if not verification.ok:
            raise RuntimeError(f"baseline package integrity check failed: {verification.errors}")
        package_manifest = load_baseline_manifest(baseline_package)
        baseline_run = baseline_package
    else:
        baseline_run = Path(args.baseline_run).expanduser().resolve()
    if not baseline_run.is_dir():
        raise FileNotFoundError(baseline_run)
    session_suffix = "" if not args.session_name else f"_{args.session_name.strip().replace(' ', '_')}"
    default_runs_root = (
        Path(args.runs_root).expanduser().resolve()
        if args.runs_root
        else ROOT / "debug" / "incremental_runs" / baseline_run.name
    )
    output_dir = (
        Path(args.output_dir).expanduser().resolve()
        if args.output_dir
        else default_runs_root / f"run_{datetime.now():%Y%m%d_%H%M%S_%f}{session_suffix}"
    )
    if baseline_package is not None:
        ensure_run_is_outside_baseline(output_dir, baseline_package)
    output_dir.mkdir(parents=True, exist_ok=False)
    for relative in (
        "overlays/semantic",
        "overlays/scene_graph",
        "overlays/navigation",
        "captures",
        "local_captures",
        "logs",
        "artifacts",
    ):
        (output_dir / relative).mkdir(parents=True, exist_ok=True)

    semantic_map = (
        package_asset(baseline_package, package_manifest, "semantic_map")
        if baseline_package is not None and package_manifest is not None
        else resolve_semantic_map(baseline_run)
    )
    total_graph_path = (
        package_asset(baseline_package, package_manifest, "scene_graph")
        if baseline_package is not None and package_manifest is not None
        else resolve_total_graph(baseline_run)
    )
    if semantic_map is None or total_graph_path is None:
        raise RuntimeError("baseline package is missing semantic_map or scene_graph")
    total_graph = load_json(total_graph_path)
    if args.fine_grained_policy == "reinspect":
        initial_graph = without_fine_grained(total_graph)
    else:
        initial_graph = total_graph
    atomic_text(output_dir / "total_scene_graph_latest.json", json.dumps(initial_graph, indent=2, ensure_ascii=False) + "\n")

    if args.baseline_scene_graph_dir:
        scene_graph_dir = Path(args.baseline_scene_graph_dir).expanduser().resolve()
    elif baseline_package is not None and package_manifest is not None and package_asset(
        baseline_package, package_manifest, "object_registry"
    ):
        scene_graph_dir = baseline_package / "scene_graph"
    else:
        scene_graph_dir = None
    if scene_graph_dir is not None and not (scene_graph_dir / "object_registry.json").is_file():
        raise FileNotFoundError(scene_graph_dir / "object_registry.json")
    navigation_map = copy_baseline_navigation_map(
        baseline_run,
        output_dir,
        source_yaml=(
            package_asset(baseline_package, package_manifest, "nav_map_yaml")
            if baseline_package is not None and package_manifest is not None
            else None
        ),
        source_pgm=(
            package_asset(baseline_package, package_manifest, "nav_map_pgm")
            if baseline_package is not None and package_manifest is not None
            else None
        ),
    )
    visited_source = baseline_run / "inspection_visited_ids.txt"
    if args.fine_grained_policy == "carry" and visited_source.is_file():
        shutil.copy2(visited_source, output_dir / visited_source.name)

    resume_args = [
        f"--resume-map {json.dumps(str(semantic_map))}",
        f"--resume-pose-mode {args.resume_pose_mode}",
    ]
    if scene_graph_dir is not None:
        resume_args.append(f"--resume-scene-graph-dir {json.dumps(str(scene_graph_dir))}")
    separator = " \\" + "\n  "
    atomic_text(output_dir / "resume_args.sh", separator.join(resume_args) + "\n")
    manifest = {
        "schema_version": "g1_dream_incremental_session/v2",
        "session_id": output_dir.name,
        "created_at": datetime.now().astimezone().isoformat(timespec="seconds"),
        "baseline_run": str(baseline_run),
        "baseline_package": str(baseline_package) if baseline_package else None,
        "baseline_package_id": package_manifest.get("package_id") if package_manifest else None,
        "baseline_integrity_at_start": baseline_verification,
        "output_dir": str(output_dir),
        "semantic_map": str(semantic_map),
        "baseline_total_scene_graph": str(total_graph_path),
        "baseline_scene_graph_dir": str(scene_graph_dir) if scene_graph_dir else None,
        "baseline_navigation_map": navigation_map,
        "resume_pose_mode": args.resume_pose_mode,
        "fine_grained_policy": args.fine_grained_policy,
        "inspection_visited_ids_carried": args.fine_grained_policy == "carry" and visited_source.is_file(),
        "recommended_behavior": (
            "Reload static semantic/fixture state, relocalize, then revisit every table/fridge and replace dynamic fine-grained observations."
            if args.fine_grained_policy == "reinspect"
            else "Carry previous fine-grained state; use only when the scene is known unchanged."
        ),
        "important": "The camera-derived 2D map is recomputed from the resumed semantic point cloud; it is not blindly appended as an image.",
        "write_policy": {
            "baseline": "read_only_never_overwrite",
            "semantic_runtime_output": str(output_dir / "semantic_map_live.pkl"),
            "scene_graph_runtime_output": str(output_dir / "total_scene_graph_latest.json"),
            "capture_root": str(output_dir / "captures"),
            "legacy_capture_root": str(output_dir / "local_captures"),
            "overlay_root": str(output_dir / "overlays"),
            "each_test_requires_a_new_session": True,
        },
    }
    atomic_text(output_dir / "incremental_session.json", json.dumps(manifest, indent=2, ensure_ascii=False) + "\n")
    atomic_text(
        output_dir / "BASELINE_DO_NOT_WRITE.txt",
        "This run may read the baseline path recorded in incremental_session.json, but all generated data must remain inside this run directory.\n",
    )
    print(json.dumps(manifest, indent=2, ensure_ascii=False))
    print(f"[incremental] prepared: {output_dir}")


if __name__ == "__main__":
    main()
