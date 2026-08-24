#!/usr/bin/env python3
"""Rebuild or locally update a G1 scene graph on top of a baseline registry."""

from __future__ import annotations

import argparse
import json
import shutil
import subprocess
import sys
import time
from pathlib import Path
from typing import Any


ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

DEFAULT_CLASS_FILE = ROOT / "configs" / "scene_graph" / "household_classes.txt"

from dream.scene_graph.instance_extractor import canonical_class_name  # noqa: E402
from dream.scene_graph.persistent_registry import class_set, update_persistent_registry  # noqa: E402


def split_classes(text: str | None) -> list[str]:
    if not text:
        return []
    return sorted(class_set(text))


def load_json(path: Path, default: Any) -> Any:
    if not path.exists():
        return default
    with path.open("r", encoding="utf-8") as handle:
        return json.load(handle)


def save_json(path: Path, data: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=2, ensure_ascii=False), encoding="utf-8")


def find_map_path(run_dir: Path, explicit: str = "") -> Path:
    if explicit:
        path = Path(explicit).expanduser().resolve()
        if not path.exists():
            raise FileNotFoundError(f"Missing map file: {path}")
        return path
    for name in ("semantic_map.pkl", "semantic_map_live.pkl"):
        path = run_dir / name
        if path.exists():
            return path
    raise FileNotFoundError(f"Missing semantic_map.pkl or semantic_map_live.pkl in {run_dir}")


def run_command(cmd: list[str], log_prefix: Path) -> None:
    print("[incremental]", " ".join(cmd))
    proc = subprocess.run(cmd, cwd=str(ROOT), text=True, capture_output=True)
    log_prefix.with_suffix(".command.txt").write_text(" ".join(cmd) + "\n", encoding="utf-8")
    log_prefix.with_suffix(".stdout.log").write_text(proc.stdout, encoding="utf-8")
    log_prefix.with_suffix(".stderr.log").write_text(proc.stderr, encoding="utf-8")
    if proc.stdout:
        print(proc.stdout)
    if proc.returncode != 0:
        if proc.stderr:
            print(proc.stderr, file=sys.stderr)
        raise RuntimeError(f"Command failed with code {proc.returncode}: {' '.join(cmd)}")


def prepare_registry(args: argparse.Namespace, output_dir: Path) -> Path:
    output_registry = output_dir / "object_registry.json"
    baseline_registry = (
        Path(args.baseline_registry_path).expanduser().resolve()
        if args.baseline_registry_path
        else Path(args.baseline_scene_graph_dir).expanduser().resolve() / "object_registry.json"
    )
    if baseline_registry.exists():
        shutil.copy2(baseline_registry, output_registry)
        return output_registry

    baseline_scene_objects = Path(args.baseline_scene_graph_dir).expanduser().resolve() / "scene_objects.json"
    if not baseline_scene_objects.exists():
        raise FileNotFoundError(
            "No baseline object_registry.json was found, and baseline scene_objects.json is also missing: "
            f"{baseline_scene_objects}"
        )
    update_persistent_registry(
        scene_objects_path=baseline_scene_objects,
        registry_path=output_registry,
        output_dir=output_dir,
        snapshot_id=f"baseline_{Path(args.baseline_scene_graph_dir).name}",
        static_classes=args.persistent_static_classes,
        movable_classes=args.persistent_movable_classes,
        max_center_distance=float(args.persistent_match_center_distance),
        min_iou=float(args.persistent_match_min_iou),
        static_remove_after_misses=int(args.persistent_static_remove_after_misses),
        movable_remove_after_misses=int(args.persistent_movable_remove_after_misses),
    )
    return output_registry


def build_cmd(args: argparse.Namespace, map_path: Path, output_dir: Path, local_classes: list[str]) -> list[str]:
    cmd = [
        sys.executable,
        str(ROOT / "tools" / "build_scene_graph_from_semantic_map.py"),
        "--map",
        str(map_path),
        "--output-dir",
        str(output_dir),
        "--device",
        args.device,
        "--min-similarity",
        str(args.min_similarity),
        "--min-score-margin",
        str(args.min_score_margin),
        "--dbscan-eps",
        str(args.dbscan_eps),
        "--dbscan-min-samples",
        str(args.dbscan_min_samples),
        "--min-points-per-object",
        str(args.min_points_per_object),
        "--large-object-merge-center-distance",
        str(args.large_object_merge_center_distance),
        "--pose-ghost-center-distance",
        str(args.pose_ghost_center_distance),
        "--pose-ghost-minor-axis-distance",
        str(args.pose_ghost_minor_axis_distance),
        "--pose-ghost-vertical-overlap",
        str(args.pose_ghost_vertical_overlap),
        "--pose-ghost-classes",
        args.pose_ghost_classes,
    ]
    if local_classes:
        cmd.extend(["--no-default-classes", "--class-names", ",".join(local_classes)])
    else:
        cmd.extend(["--classes", str(Path(args.scene_graph_classes).expanduser().resolve())])
    if args.class_min_similarity:
        cmd.extend(["--class-min-similarity", args.class_min_similarity])
    if args.class_dbscan_eps:
        cmd.extend(["--class-dbscan-eps", args.class_dbscan_eps])
    if args.class_dbscan_min_samples:
        cmd.extend(["--class-dbscan-min-samples", args.class_dbscan_min_samples])
    if args.class_min_points_per_object:
        cmd.extend(["--class-min-points-per-object", args.class_min_points_per_object])
    if args.pose_ghost_suppression:
        cmd.append("--pose-ghost-suppression")
    if args.use_mllm_verify:
        cmd.extend(
            [
                "--use-mllm-verify",
                "--mllm-provider",
                args.mllm_provider,
                "--mllm-model",
                args.mllm_model,
                "--mllm-input-scope",
                args.mllm_input_scope,
                "--mllm-max-frames-per-object",
                str(args.mllm_max_frames_per_object),
                "--mllm-min-positive-votes",
                str(args.mllm_min_positive_votes),
                "--mllm-confidence-threshold",
                str(args.mllm_confidence_threshold),
                "--mllm-timeout-sec",
                str(args.mllm_timeout_sec),
            ]
        )
        if args.mllm_base_url:
            cmd.extend(["--mllm-base-url", args.mllm_base_url])
        if args.mllm_max_objects > 0:
            cmd.extend(["--mllm-max-objects", str(args.mllm_max_objects)])
        if args.mllm_drop_unverified:
            cmd.append("--mllm-drop-unverified")
    return cmd


def persistent_graph_from_current(
    *,
    output_dir: Path,
    baseline_scene_graph_dir: Path,
    snapshot_id: str,
    mode: str,
    update_classes: list[str],
) -> dict[str, Any]:
    registry = load_json(output_dir / "object_registry.json", {"objects": []})
    current_graph = load_json(output_dir / "scene_graph.json", {"nodes": {}, "edges": [], "secondary_edges": []})
    previous_graph = load_json(
        baseline_scene_graph_dir / "persistent_scene_graph.json",
        load_json(baseline_scene_graph_dir / "scene_graph.json", {"nodes": {}, "edges": [], "secondary_edges": []}),
    )
    entries = [entry for entry in registry.get("objects", []) if entry.get("state") in {"active", "stale"}]
    latest_to_persistent = {
        entry.get("latest_object_id"): entry.get("persistent_id")
        for entry in entries
        if entry.get("latest_object_id") and entry.get("persistent_id")
    }
    current_nodes = current_graph.get("nodes", {})
    previous_nodes = previous_graph.get("nodes", {})
    persistent_nodes: dict[str, Any] = {}

    floor_node = current_nodes.get("floor_0") or previous_nodes.get("floor_0") or {
        "node_id": "floor_0",
        "object_id": "floor_0",
        "class_name": "floor",
        "children": [],
        "parent_id": None,
        "parent_relation": None,
    }
    persistent_nodes["floor_0"] = dict(floor_node, node_id="floor_0", object_id="floor_0")

    for entry in entries:
        pid = entry.get("persistent_id")
        if not pid:
            continue
        source_node = current_nodes.get(entry.get("latest_object_id"), {})
        latest_object = entry.get("latest_object", {})
        node = {
            **source_node,
            "node_id": pid,
            "object_id": pid,
            "latest_object_id": entry.get("latest_object_id"),
            "class_name": canonical_class_name(entry.get("class_name", "")),
            "state": entry.get("state", "active"),
            "persistent_id": pid,
            "center": entry.get("center", latest_object.get("center")),
            "bbox_min": entry.get("bbox_min", latest_object.get("bbox_min")),
            "bbox_max": entry.get("bbox_max", latest_object.get("bbox_max")),
            "confidence": entry.get("confidence", latest_object.get("confidence")),
            "missed_snapshots": entry.get("missed_snapshots", 0),
            "last_seen_snapshot": entry.get("last_seen_snapshot"),
        }
        persistent_nodes[pid] = node

    update_set = set(update_classes)
    changed_pids = {
        entry.get("persistent_id")
        for entry in entries
        if not update_set or canonical_class_name(entry.get("class_name", "")) in update_set
    }

    edges: list[dict[str, Any]] = []
    if mode == "local_update":
        for edge in previous_graph.get("edges", []):
            child = latest_to_persistent.get(edge.get("child_id"), edge.get("child_id"))
            parent = latest_to_persistent.get(edge.get("parent_id"), edge.get("parent_id"))
            if child in changed_pids or parent in changed_pids:
                continue
            if child in persistent_nodes and (parent in persistent_nodes or parent is None):
                mapped_previous = dict(edge)
                mapped_previous["child_id"] = child
                mapped_previous["parent_id"] = parent
                mapped_previous.setdefault("source_child_id", edge.get("child_id"))
                mapped_previous.setdefault("source_parent_id", edge.get("parent_id"))
                edges.append(mapped_previous)

    seen_edges = {(edge.get("child_id"), edge.get("parent_id"), edge.get("relation")) for edge in edges}
    for edge in current_graph.get("edges", []):
        child = latest_to_persistent.get(edge.get("child_id"), edge.get("child_id"))
        parent = latest_to_persistent.get(edge.get("parent_id"), edge.get("parent_id"))
        if child not in persistent_nodes:
            continue
        if parent is not None and parent not in persistent_nodes:
            continue
        key = (child, parent, edge.get("relation"))
        if key in seen_edges:
            continue
        mapped = dict(edge)
        mapped["child_id"] = child
        mapped["parent_id"] = parent
        mapped["source_child_id"] = edge.get("child_id")
        mapped["source_parent_id"] = edge.get("parent_id")
        seen_edges.add(key)
        edges.append(mapped)

    for node in persistent_nodes.values():
        node["children"] = []
        node["parent_id"] = None
        node["parent_relation"] = None
    for edge in edges:
        child = edge.get("child_id")
        parent = edge.get("parent_id")
        if child in persistent_nodes:
            persistent_nodes[child]["parent_id"] = parent
            persistent_nodes[child]["parent_relation"] = edge.get("relation")
        if parent in persistent_nodes and child in persistent_nodes:
            persistent_nodes[parent].setdefault("children", []).append(child)

    persistent_graph = {
        "graph_id": f"persistent_scene_graph::{snapshot_id}",
        "root_id": "floor_0",
        "map_version": int(current_graph.get("map_version", 1)),
        "obs_watermark": current_graph.get("obs_watermark"),
        "created_at": previous_graph.get("created_at", time.time()),
        "updated_at": time.time(),
        "mode": mode,
        "update_classes": update_classes or None,
        "nodes": persistent_nodes,
        "edges": edges,
        "secondary_edges": [],
    }
    save_json(output_dir / "persistent_scene_graph.json", persistent_graph)
    return persistent_graph


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--baseline-run-dir", required=True)
    parser.add_argument("--baseline-scene-graph-dir", required=True)
    parser.add_argument("--baseline-registry-path", default="")
    parser.add_argument("--current-run-dir", default="")
    parser.add_argument("--current-map", default="")
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--mode", default="full_rebuild", choices=["full_rebuild", "local_update"])
    parser.add_argument("--changed-classes", default="", help="Required for local_update, for example towel,chair.")
    parser.add_argument("--scene-graph-classes", default=str(DEFAULT_CLASS_FILE))
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--persistent-static-classes", default="cabinet,fridge,refrigerator,television,table,desk,door,shelf,bed")
    parser.add_argument("--persistent-movable-classes", default="towel,cup,chair,box")
    parser.add_argument("--persistent-match-center-distance", type=float, default=0.75)
    parser.add_argument("--persistent-match-min-iou", type=float, default=0.15)
    parser.add_argument("--persistent-static-remove-after-misses", type=int, default=999)
    parser.add_argument("--persistent-movable-remove-after-misses", type=int, default=3)
    parser.add_argument("--min-similarity", type=float, default=0.105)
    parser.add_argument("--class-min-similarity", default="")
    parser.add_argument("--min-score-margin", type=float, default=0.01)
    parser.add_argument("--dbscan-eps", type=float, default=0.24)
    parser.add_argument("--dbscan-min-samples", type=int, default=10)
    parser.add_argument("--min-points-per-object", type=int, default=25)
    parser.add_argument("--class-dbscan-eps", default="")
    parser.add_argument("--class-dbscan-min-samples", default="")
    parser.add_argument("--class-min-points-per-object", default="")
    parser.add_argument("--large-object-merge-center-distance", type=float, default=0.45)
    parser.add_argument("--pose-ghost-suppression", action="store_true")
    parser.add_argument("--pose-ghost-center-distance", type=float, default=1.5)
    parser.add_argument("--pose-ghost-minor-axis-distance", type=float, default=1.25)
    parser.add_argument("--pose-ghost-vertical-overlap", type=float, default=0.55)
    parser.add_argument("--pose-ghost-classes", default="fridge,refrigerator")
    parser.add_argument("--use-mllm-verify", action="store_true")
    parser.add_argument("--mllm-provider", default="deepseek", choices=["deepseek", "qwen", "openai"])
    parser.add_argument("--mllm-model", default="deepseek-v4-pro")
    parser.add_argument("--mllm-base-url", default="")
    parser.add_argument("--mllm-input-scope", default="all_extracted", choices=["owl_kept", "all_extracted"])
    parser.add_argument("--mllm-max-objects", type=int, default=0)
    parser.add_argument("--mllm-max-frames-per-object", type=int, default=2)
    parser.add_argument("--mllm-min-positive-votes", type=int, default=1)
    parser.add_argument("--mllm-confidence-threshold", type=float, default=0.55)
    parser.add_argument("--mllm-timeout-sec", type=int, default=90)
    parser.add_argument("--mllm-drop-unverified", action="store_true")
    parser.add_argument("--no-rerun-overlay", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    baseline_run_dir = Path(args.baseline_run_dir).expanduser().resolve()
    baseline_scene_graph_dir = Path(args.baseline_scene_graph_dir).expanduser().resolve()
    current_run_dir = Path(args.current_run_dir).expanduser().resolve() if args.current_run_dir else baseline_run_dir
    output_dir = Path(args.output_dir).expanduser().resolve()
    output_dir.mkdir(parents=True, exist_ok=True)

    changed_classes = split_classes(args.changed_classes)
    if args.mode == "local_update" and not changed_classes:
        raise ValueError("--changed-classes is required when --mode local_update")

    registry_path = prepare_registry(args, output_dir)
    map_path = find_map_path(current_run_dir, args.current_map)
    local_classes = changed_classes if args.mode == "local_update" else []
    run_command(build_cmd(args, map_path, output_dir, local_classes), output_dir / "incremental_build_scene_graph")

    registry_result = update_persistent_registry(
        scene_objects_path=output_dir / "scene_objects.json",
        registry_path=registry_path,
        output_dir=output_dir,
        snapshot_id=output_dir.name,
        static_classes=args.persistent_static_classes,
        movable_classes=args.persistent_movable_classes,
        max_center_distance=float(args.persistent_match_center_distance),
        min_iou=float(args.persistent_match_min_iou),
        static_remove_after_misses=int(args.persistent_static_remove_after_misses),
        movable_remove_after_misses=int(args.persistent_movable_remove_after_misses),
        update_classes=changed_classes if args.mode == "local_update" else None,
    )
    persistent_graph = persistent_graph_from_current(
        output_dir=output_dir,
        baseline_scene_graph_dir=baseline_scene_graph_dir,
        snapshot_id=output_dir.name,
        mode=args.mode,
        update_classes=changed_classes,
    )

    rerun_result: dict[str, Any] | None = None
    if not args.no_rerun_overlay:
        rerun_cmd = [
            sys.executable,
            str(ROOT / "tools" / "visualize_scene_graph_in_rerun.py"),
            "--map",
            str(map_path),
            "--scene-graph-dir",
            str(output_dir),
            "--output-rrd",
            str(output_dir / "scene_graph_rerun.rrd"),
        ]
        run_command(rerun_cmd, output_dir / "incremental_scene_graph_rerun")
        rerun_result = {"output_rrd": str(output_dir / "scene_graph_rerun.rrd")}

    summary = {
        "mode": args.mode,
        "baseline_run_dir": str(baseline_run_dir),
        "baseline_scene_graph_dir": str(baseline_scene_graph_dir),
        "current_run_dir": str(current_run_dir),
        "map_path": str(map_path),
        "output_dir": str(output_dir),
        "changed_classes": changed_classes,
        "scene_graph_json": str(output_dir / "scene_graph.json"),
        "persistent_scene_graph_json": str(output_dir / "persistent_scene_graph.json"),
        "persistent_scene_objects_json": str(output_dir / "persistent_scene_objects.json"),
        "object_registry_json": str(output_dir / "object_registry.json"),
        "registry_update": registry_result,
        "persistent_graph": {
            "node_count": len(persistent_graph.get("nodes", {})),
            "edge_count": len(persistent_graph.get("edges", [])),
        },
        "rerun": rerun_result,
    }
    save_json(output_dir / "incremental_update_summary.json", summary)
    print("[incremental] done")
    print(json.dumps(summary, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
