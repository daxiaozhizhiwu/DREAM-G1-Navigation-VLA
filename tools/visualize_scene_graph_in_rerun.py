#!/usr/bin/env python3
"""Render a DREAM relation graph on top of a semantic map in Rerun."""

from __future__ import annotations

import argparse
import hashlib
import json
import pickle
import sys
from pathlib import Path
from typing import Any

import numpy as np


ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))


RELATION_COLORS: dict[str, list[int]] = {
    "on": [255, 210, 32],
    "inside": [0, 160, 255],
    "belong": [40, 210, 120],
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--map", required=True, help="Path to semantic_map.pkl or semantic_map_live.pkl.")
    parser.add_argument("--scene-graph-dir", required=True, help="Directory containing scene_graph.json and scene_objects.json.")
    parser.add_argument(
        "--output-rrd",
        default=None,
        help="Output .rrd file. Defaults to <scene-graph-dir>/scene_graph_rerun.rrd.",
    )
    parser.add_argument("--max-map-points", type=int, default=250000)
    parser.add_argument("--max-object-points", type=int, default=4000)
    parser.add_argument("--map-point-radius", type=float, default=0.012)
    parser.add_argument("--object-point-radius", type=float, default=0.035)
    parser.add_argument("--bbox-radius", type=float, default=0.018)
    parser.add_argument("--relation-radius", type=float, default=0.035)
    parser.add_argument(
        "--include-floor-relations",
        action="store_true",
        help="Also draw floor_0 -> object support edges. Hidden by default to reduce clutter.",
    )
    parser.add_argument("--show-object-labels", action="store_true", help="Show object labels in the 3D view.")
    parser.add_argument("--show-relation-labels", action="store_true", help="Show relation labels in the 3D view.")
    parser.add_argument("--show-floor-label", action="store_true", help="Show the floor root label in the 3D view.")
    parser.add_argument("--open", action="store_true", help="Open the generated recording with the native Rerun viewer.")
    parser.add_argument(
        "--perception-layout",
        action="store_true",
        help="Use the same multi-pane blueprint and entity paths as live_g1_dream_mapping.py.",
    )
    parser.add_argument("--rgb-image", default="")
    parser.add_argument("--semantic-map-image", default="")
    parser.add_argument("--lidar-map-image", default="")
    parser.add_argument("--relation-image", default="")
    parser.add_argument("--seed", type=int, default=7)
    return parser.parse_args()


def to_numpy(value: Any) -> np.ndarray:
    if hasattr(value, "detach"):
        return value.detach().cpu().numpy()
    return np.asarray(value)


def normalize_rgb(value: Any) -> np.ndarray:
    colors = to_numpy(value)
    if colors.size == 0:
        return colors.astype(np.uint8)
    if colors.max() <= 1.0:
        colors = colors * 255.0
    return np.clip(colors, 0, 255).astype(np.uint8)


def load_json(path: Path) -> Any:
    if not path.exists():
        raise FileNotFoundError(f"Missing file: {path}")
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


def load_review_image(raw: str, label: str, *, grayscale: bool = False) -> np.ndarray:
    from PIL import Image, ImageDraw

    path = Path(raw).expanduser().resolve() if raw else None
    if path is not None and path.is_file():
        with Image.open(path) as image:
            mode = "L" if grayscale else "RGB"
            result = np.asarray(image.convert(mode))
        if grayscale:
            result = np.repeat(result[:, :, None], 3, axis=2)
        return np.ascontiguousarray(result, dtype=np.uint8)
    placeholder = Image.new("RGB", (640, 360), (35, 39, 48))
    ImageDraw.Draw(placeholder).text((24, 165), label, fill=(220, 220, 220))
    return np.asarray(placeholder, dtype=np.uint8)


def perception_blueprint() -> Any:
    import rerun.blueprint as rrb

    return rrb.Blueprint(
        rrb.Vertical(
            rrb.Horizontal(
                rrb.Spatial3DView(name="DREAM semantic map", origin="/world"),
                rrb.Vertical(
                    rrb.Spatial2DView(name="rgb", origin="/camera/rgb"),
                    rrb.Spatial2DView(
                        name="DREAM RGB-D semantic occupancy + NEXT GOAL",
                        origin="/map2d/camera",
                    ),
                    rrb.Spatial2DView(
                        name="LiDAR occupancy (historical alignment is unverified)",
                        origin="/map2d/lidar",
                    ),
                    row_shares=[1, 1, 1],
                ),
                rrb.Vertical(
                    rrb.Spatial2DView(
                        name="hierarchical relation graph",
                        origin="/online_world_model/relation_hierarchy",
                        background=[24, 28, 36],
                    ),
                    rrb.TextDocumentView(
                        name="navigation queue",
                        origin="/online_world_model/navigation_queue",
                    ),
                    rrb.TextDocumentView(name="status", origin="/status"),
                    row_shares=[3, 2, 1],
                ),
                column_shares=[2, 1, 1.35],
            ),
            rrb.TimePanel(state=True),
        ),
        collapse_panels=False,
    )


def render_live_relation_hierarchy(graph: dict[str, Any]) -> np.ndarray:
    """Use the exact hierarchy adapter/renderer used by live G1 mapping."""

    from live_g1_dream_mapping import g1_scene_graph_display_state
    from live_simulated_dream_mapping import render_rerun_relation_hierarchy

    state = g1_scene_graph_display_state(graph, navigation_goal=None)
    image_bgr = render_rerun_relation_hierarchy(state["graph"])
    return np.ascontiguousarray(image_bgr[:, :, ::-1])


def load_semantic_points(path: Path) -> tuple[np.ndarray, np.ndarray]:
    if not path.exists():
        raise FileNotFoundError(f"Missing semantic map: {path}")
    if path.suffix.lower() == ".npz":
        with np.load(path) as data:
            if "points" not in data or "colors" not in data:
                raise KeyError("preview NPZ must contain points and colors")
            points = np.asarray(data["points"], dtype=np.float32)
            colors = normalize_rgb(data["colors"])
        if points.ndim != 2 or points.shape[1] != 3:
            raise ValueError(f"points must be Nx3, got {points.shape}")
        if colors.shape[0] != points.shape[0]:
            raise ValueError(f"colors length {colors.shape[0]} != point length {points.shape[0]}")
        return points, colors
    with path.open("rb") as f:
        data = pickle.load(f)
    missing = [key for key in ("combined_xyz", "combined_rgb") if key not in data]
    if missing:
        raise KeyError(f"semantic map missing required keys: {missing}")
    points = to_numpy(data["combined_xyz"]).astype(np.float32, copy=False)
    colors = normalize_rgb(data["combined_rgb"])
    if points.ndim != 2 or points.shape[1] != 3:
        raise ValueError(f"combined_xyz must be Nx3, got {points.shape}")
    if colors.shape[0] != points.shape[0]:
        raise ValueError(f"combined_rgb length {colors.shape[0]} != point length {points.shape[0]}")
    return points, colors


def stable_color(name: str) -> list[int]:
    digest = hashlib.sha1(name.encode("utf-8")).digest()
    raw = np.array([digest[0], digest[1], digest[2]], dtype=np.float32)
    # Keep colors bright enough to stand out over the RGB point cloud.
    color = 70 + raw / 255.0 * 185
    return np.clip(color, 0, 255).astype(np.uint8).tolist()


def sample_indices(total: int, limit: int, rng: np.random.Generator) -> np.ndarray:
    if limit <= 0 or total <= limit:
        return np.arange(total, dtype=np.int64)
    return np.sort(rng.choice(np.arange(total, dtype=np.int64), size=limit, replace=False))


def object_dict(scene_objects: Any) -> dict[str, dict[str, Any]]:
    objects = scene_objects.get("objects", scene_objects) if isinstance(scene_objects, dict) else scene_objects
    return {obj["object_id"]: obj for obj in objects}


def node_centers(graph: dict[str, Any], objects: dict[str, dict[str, Any]]) -> dict[str, np.ndarray]:
    centers: dict[str, np.ndarray] = {}
    for object_id, obj in objects.items():
        centers[object_id] = np.asarray(obj["center"], dtype=np.float32)
    nodes = graph.get("nodes", {})
    iterable = nodes.values() if isinstance(nodes, dict) else nodes
    for node in iterable:
        node_id = node.get("node_id")
        center = node.get("center")
        if node_id and center is not None:
            centers.setdefault(node_id, np.asarray(center, dtype=np.float32))
    return centers


def scene_summary(
    graph: dict[str, Any],
    objects: dict[str, dict[str, Any]],
    map_path: Path,
    graph_dir: Path,
    *,
    visible_edges: int,
    skipped_floor_edges: int,
) -> str:
    edges = graph.get("edges", [])
    relation_counts: dict[str, int] = {}
    for edge in edges:
        relation_counts[edge.get("relation", "unknown")] = relation_counts.get(edge.get("relation", "unknown"), 0) + 1
    class_counts: dict[str, int] = {}
    for obj in objects.values():
        class_counts[obj.get("class_name", "unknown")] = class_counts.get(obj.get("class_name", "unknown"), 0) + 1
    lines = [
        "# DREAM G1 Scene Graph",
        f"- semantic map: `{map_path.name}`",
        f"- scene graph dir: `{graph_dir}`",
        f"- objects: {len(objects)}",
        f"- nodes: {len(graph.get('nodes', {}))}",
        f"- edges: {len(edges)}",
        f"- visible 3D edges: {visible_edges}",
        f"- hidden floor edges: {skipped_floor_edges}",
        "- 3D labels: hidden by default; regenerate with `--show-object-labels` or `--show-relation-labels` for debugging",
        "",
        "## Classes",
    ]
    lines.extend([f"- {name}: {count}" for name, count in sorted(class_counts.items())])
    lines.append("")
    lines.append("## Relations")
    lines.extend([f"- {name}: {count}" for name, count in sorted(relation_counts.items())] or ["- none"])
    lines.append("")
    lines.append("## Relation List")
    if edges:
        for edge in edges:
            parent_id = edge.get("parent_id", "?")
            child_id = edge.get("child_id", "?")
            relation = edge.get("relation", "?")
            confidence = float(edge.get("confidence", 0.0))
            hidden = " hidden-floor" if parent_id == graph.get("root_id", "floor_0") else ""
            lines.append(f"- `{parent_id}` --{relation}--> `{child_id}` conf={confidence:.2f}{hidden}")
    else:
        lines.append("- none")
    return "\n".join(lines)


def log_to_rerun(args: argparse.Namespace, map_path: Path, graph_dir: Path, output_rrd: Path) -> dict[str, Any]:
    import rerun as rr

    points, colors = load_semantic_points(map_path)
    graph = load_json(graph_dir / "scene_graph.json")
    objects_json = load_json(graph_dir / "scene_objects.json")
    objects = object_dict(objects_json)
    centers = node_centers(graph, objects)
    rng = np.random.default_rng(args.seed)
    root_id = graph.get("root_id", "floor_0")

    visible_edges: list[dict[str, Any]] = []
    skipped_floor_edges = 0
    for edge in graph.get("edges", []):
        if edge.get("parent_id") == root_id and not args.include_floor_relations:
            skipped_floor_edges += 1
            continue
        visible_edges.append(edge)

    blueprint = perception_blueprint() if args.perception_layout else None
    rr.init(
        "DREAM_G1_live_mapping" if args.perception_layout else "DREAM_G1_scene_graph",
        spawn=False,
        default_blueprint=blueprint,
    )
    rr.save(output_rrd)
    if blueprint is not None:
        rr.send_blueprint(blueprint)
    rr.set_time("scene", sequence=0)
    rr.log(
        "/summary",
        rr.TextDocument(
            scene_summary(
                graph,
                objects,
                map_path,
                graph_dir,
                visible_edges=len(visible_edges),
                skipped_floor_edges=skipped_floor_edges,
            ),
            media_type=rr.MediaType.MARKDOWN,
        ),
    )
    if args.perception_layout:
        rr.log(
            "/camera/rgb",
            rr.Image(load_review_image(args.rgb_image, "Reviewed RGB snapshot unavailable")),
        )
        rr.log(
            "/map2d/camera",
            rr.Image(
                load_review_image(
                    args.semantic_map_image,
                    "Reviewed semantic occupancy snapshot unavailable",
                )
            ),
        )
        rr.log(
            "/map2d/lidar",
            rr.Image(
                load_review_image(
                    args.lidar_map_image,
                    "Historical LiDAR candidate unavailable",
                    grayscale=True,
                )
            ),
        )
        rr.log(
            "/online_world_model/relation_hierarchy",
            rr.Image(
                render_live_relation_hierarchy(graph)
            ),
        )
        rr.log(
            "/online_world_model/navigation_queue",
            rr.TextDocument(
                "# Reviewed incremental seed\n"
                "- coarse semantic map: loaded, immutable\n"
                "- reviewed relation graph: loaded, immutable\n"
                "- planned inspection order: `table_1` → `table_2`\n"
                "- route projection: waits for relocalization and a valid navigation map\n"
                "- robot pose: unknown (offline review)\n"
                "- navigation goal: none\n"
                "- next live incremental session: relocalize before fusion or goal generation\n",
                media_type=rr.MediaType.MARKDOWN,
            ),
        )
        rr.log(
            "/status",
            rr.TextDocument(
                "# DREAM G1 reviewed perception seed\n"
                "- interface: same blueprint/entity paths as live incremental mapping\n"
                "- map frame: `map`\n"
                "- G1 connection: disabled\n"
                "- robot visualization: omitted until relocalization commits\n"
                "- relation panel: refreshes from cumulative total graph after each fine inspection\n"
                "- nvblox scene mesh: reused by the accompanying OmniGibson window\n",
                media_type=rr.MediaType.MARKDOWN,
            ),
        )

    map_idx = sample_indices(points.shape[0], args.max_map_points, rng)
    rr.log(
        "/world/semantic_points",
        rr.Points3D(
            positions=points[map_idx],
            colors=colors[map_idx],
            radii=args.map_point_radius,
        ),
    )

    bbox_mins: list[list[float]] = []
    bbox_sizes: list[list[float]] = []
    bbox_colors: list[list[int]] = []
    bbox_labels: list[str] = []
    center_points: list[list[float]] = []
    center_colors: list[list[int]] = []
    center_labels: list[str] = []

    for object_id, obj in sorted(objects.items()):
        class_name = obj.get("class_name", "unknown")
        color = stable_color(class_name)
        bbox_min = np.asarray(obj["bbox_min"], dtype=np.float32)
        bbox_max = np.asarray(obj["bbox_max"], dtype=np.float32)
        size = np.maximum(bbox_max - bbox_min, 1e-4)
        bbox_mins.append(bbox_min.tolist())
        bbox_sizes.append(size.tolist())
        bbox_colors.append(color)
        bbox_labels.append(f"{object_id}\\n{class_name}")
        center = np.asarray(obj.get("center", (bbox_min + bbox_max) * 0.5), dtype=np.float32)
        center_points.append(center.tolist())
        center_colors.append(color)
        center_labels.append(f"{object_id}\\n{class_name}")

        point_indices = np.asarray(obj.get("point_indices_sample", []), dtype=np.int64)
        point_indices = point_indices[(point_indices >= 0) & (point_indices < points.shape[0])]
        if point_indices.size:
            if args.max_object_points > 0 and point_indices.size > args.max_object_points:
                point_indices = np.sort(rng.choice(point_indices, size=args.max_object_points, replace=False))
            rr.log(
                f"/world/object_points/{object_id}",
                rr.Points3D(
                    positions=points[point_indices],
                    colors=color,
                    radii=args.object_point_radius,
                ),
            )

    if bbox_mins:
        rr.log(
            "/world/object_bboxes",
            rr.Boxes3D(
                mins=bbox_mins,
                sizes=bbox_sizes,
                colors=bbox_colors,
                radii=args.bbox_radius,
                labels=bbox_labels,
                show_labels=args.show_object_labels,
            ),
        )
        rr.log(
            "/world/object_centers",
            rr.Points3D(
                positions=center_points,
                colors=center_colors,
                radii=0.09,
                labels=center_labels,
                show_labels=args.show_object_labels,
            ),
        )

    relation_strips: dict[str, list[list[list[float]]]] = {}
    relation_labels: dict[str, list[str]] = {}
    relation_midpoints: dict[str, list[list[float]]] = {}
    missing_edges = 0
    for edge in visible_edges:
        parent_id = edge.get("parent_id")
        child_id = edge.get("child_id")
        relation = edge.get("relation", "unknown")
        if parent_id not in centers or child_id not in centers:
            missing_edges += 1
            continue
        parent = centers[parent_id].astype(np.float32)
        child = centers[child_id].astype(np.float32)
        midpoint = ((parent + child) * 0.5).tolist()
        relation_strips.setdefault(relation, []).append([parent.tolist(), child.tolist()])
        relation_labels.setdefault(relation, []).append(
            f"{parent_id} --{relation}--> {child_id}\\nconf={float(edge.get('confidence', 0.0)):.2f}"
        )
        relation_midpoints.setdefault(relation, []).append(midpoint)

    for relation, strips in sorted(relation_strips.items()):
        color = RELATION_COLORS.get(relation, [255, 255, 255])
        rr.log(
            f"/world/relations/{relation}/edges",
            rr.LineStrips3D(
                strips,
                colors=color,
                radii=args.relation_radius,
                labels=relation_labels[relation],
                show_labels=args.show_relation_labels,
            ),
        )
        if args.show_relation_labels:
            rr.log(
                f"/world/relations/{relation}/labels",
                rr.Points3D(
                    positions=relation_midpoints[relation],
                    colors=color,
                    radii=0.06,
                    labels=relation_labels[relation],
                    show_labels=True,
                ),
            )

    floor = centers.get(root_id)
    if floor is not None:
        rr.log(
            "/world/floor_root",
            rr.Points3D(
                positions=[floor.tolist()],
                colors=[255, 255, 255],
                radii=0.12,
                labels=[root_id],
                show_labels=args.show_floor_label,
            ),
        )

    return {
        "output_rrd": str(output_rrd),
        "map_point_count": int(points.shape[0]),
        "logged_map_point_count": int(map_idx.shape[0]),
        "object_count": len(objects),
        "edge_count": len(graph.get("edges", [])),
        "visible_edge_count": len(visible_edges),
        "skipped_floor_edge_count": skipped_floor_edges,
        "missing_edges": missing_edges,
        "show_object_labels": bool(args.show_object_labels),
        "show_relation_labels": bool(args.show_relation_labels),
        "include_floor_relations": bool(args.include_floor_relations),
        "perception_layout": bool(args.perception_layout),
        "robot_pose_known": False,
        "robot_logged": False,
    }


def main() -> None:
    args = parse_args()
    map_path = Path(args.map).expanduser().resolve()
    graph_dir = Path(args.scene_graph_dir).expanduser().resolve()
    output_rrd = (
        Path(args.output_rrd).expanduser().resolve()
        if args.output_rrd
        else graph_dir / "scene_graph_rerun.rrd"
    )
    output_rrd.parent.mkdir(parents=True, exist_ok=True)
    summary = log_to_rerun(args, map_path, graph_dir, output_rrd)
    (graph_dir / "scene_graph_rerun_summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    print("[rerun scene graph]")
    for key, value in summary.items():
        print(f"  {key}: {value}")
    if args.open:
        import rerun as rr

        rr.spawn()


if __name__ == "__main__":
    main()
