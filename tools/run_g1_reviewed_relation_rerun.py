#!/usr/bin/env python3
"""Serve the frozen reviewed map and fine-updated relation graph in Rerun."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import signal
import time
from typing import Any

import cv2
import numpy as np
import rerun as rr
import rerun.blueprint as rrb


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--semantic-preview", required=True, type=Path)
    parser.add_argument("--base-graph", required=True, type=Path)
    parser.add_argument("--fine-graph", required=True, type=Path)
    parser.add_argument(
        "--agent-graph",
        type=Path,
        help="Optional graph view containing Agent-only navigation affordances.",
    )
    parser.add_argument("--navigation-status", type=Path)
    parser.add_argument("--live-support-surface", type=Path)
    parser.add_argument("--rgb-image", type=Path)
    parser.add_argument("--semantic-map-image", type=Path)
    parser.add_argument("--lidar-map-image", type=Path)
    parser.add_argument("--output-dir", required=True, type=Path)
    parser.add_argument("--grpc-port", type=int, default=9877)
    parser.add_argument("--web-port", type=int, default=9876)
    parser.add_argument(
        "--advertised-host",
        default="127.0.0.1",
        help="Host/IP embedded in the browser's Rerun gRPC connection URL.",
    )
    parser.add_argument("--poll-sec", type=float, default=0.5)
    parser.add_argument("--duration-sec", type=float, default=7200.0)
    parser.add_argument("--no-open-browser", action="store_true")
    return parser.parse_args()


def atomic_json(path: Path, value: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    temporary.write_text(
        json.dumps(value, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    os.replace(temporary, path)


def load_graph(path: Path) -> dict[str, Any]:
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict) or not isinstance(value.get("nodes"), (dict, list)):
        raise ValueError(f"invalid scene graph: {path}")
    return value


def graph_nodes(graph: dict[str, Any]) -> list[dict[str, Any]]:
    raw = graph.get("nodes") or {}
    values = raw.values() if isinstance(raw, dict) else raw
    return [item for item in values if isinstance(item, dict)]


def apply_live_support_surface(
    graph: dict[str, Any], support: dict[str, Any]
) -> dict[str, Any]:
    """Replace only the target table's display geometry with RGB-D evidence."""

    if support.get("geometry_source") != "target_specific_vlm_sam2_rgbd":
        raise ValueError("relation Rerun requires target-specific visual support")
    object_id = str(
        support.get("source_object_id") or support.get("surface_id") or ""
    )
    center_xy = np.asarray(support.get("center_xy_m"), dtype=np.float64)
    size_xy = np.asarray(support.get("size_xy_m"), dtype=np.float64)
    top_z = float(support.get("surface_z_m"))
    if center_xy.shape != (2,) or size_xy.shape != (2,):
        raise ValueError("invalid live support geometry")
    value = json.loads(json.dumps(graph))
    nodes = value.get("nodes") or {}
    records = nodes.values() if isinstance(nodes, dict) else nodes
    matched = False
    for node in records:
        if not isinstance(node, dict):
            continue
        node_id = str(node.get("node_id") or node.get("object_id") or "")
        if node_id != object_id:
            continue
        old_lower = np.asarray(node.get("bbox_min") or [0.0, 0.0, 0.0])
        bottom_z = min(0.0, float(old_lower[2]))
        node["center"] = [
            float(center_xy[0]),
            float(center_xy[1]),
            0.5 * (bottom_z + top_z),
        ]
        node["bbox_min"] = [
            float(center_xy[0] - size_xy[0] * 0.5),
            float(center_xy[1] - size_xy[1] * 0.5),
            bottom_z,
        ]
        node["bbox_max"] = [
            float(center_xy[0] + size_xy[0] * 0.5),
            float(center_xy[1] + size_xy[1] * 0.5),
            top_z,
        ]
        evidence = node.setdefault("evidence", {})
        geometry = evidence.setdefault("geometry_stats", {})
        geometry["support_surface_z"] = top_z
        geometry["live_visual_support"] = support
        matched = True
        break
    if not matched:
        raise ValueError(f"live support target is absent from graph: {object_id}")
    return value


def hierarchy_image(graph: dict[str, Any]) -> np.ndarray:
    image = np.full((720, 960, 3), 36, dtype=np.uint8)
    nodes = graph_nodes(graph)
    identifiers = [
        str(item.get("node_id") or item.get("object_id") or "")
        for item in nodes
    ]
    identifiers = [value for value in identifiers if value]
    node_by_id = {
        str(item.get("node_id") or item.get("object_id")): item
        for item in nodes
        if item.get("node_id") or item.get("object_id")
    }
    root = str(graph.get("root_id") or "floor_0")
    children: dict[str, list[tuple[str, str]]] = {}
    for edge in graph.get("edges") or []:
        if not isinstance(edge, dict):
            continue
        parent = str(edge.get("parent_id") or "")
        child = str(edge.get("child_id") or "")
        if parent and child:
            children.setdefault(parent, []).append(
                (child, str(edge.get("relation") or "?"))
            )
    levels: list[list[str]] = []
    seen: set[str] = set()
    frontier = [root] if root in identifiers or root in children else []
    while frontier:
        current = [value for value in frontier if value not in seen]
        if not current:
            break
        levels.append(current)
        seen.update(current)
        frontier = [
            child
            for parent in current
            for child, _relation in children.get(parent, [])
        ]
    remaining = [value for value in identifiers if value not in seen]
    if remaining:
        levels.append(remaining)
    if not levels:
        cv2.putText(
            image,
            "Waiting for relation graph",
            (270, 360),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.8,
            (220, 220, 220),
            2,
            cv2.LINE_AA,
        )
        return image[:, :, ::-1]
    positions: dict[str, tuple[int, int]] = {}
    for depth, level in enumerate(levels):
        y = 70 + int(depth * 600 / max(1, len(levels) - 1))
        for index, node_id in enumerate(level):
            x = int((index + 1) * 960 / (len(level) + 1))
            positions[node_id] = (x, y)
    relation_colors = {
        "on": (32, 210, 255),
        "inside": (255, 160, 0),
        "belong": (120, 210, 40),
    }
    for parent, relations in children.items():
        for child, relation in relations:
            if parent not in positions or child not in positions:
                continue
            start, end = positions[parent], positions[child]
            color = relation_colors.get(relation, (210, 210, 210))
            cv2.arrowedLine(image, start, end, color, 2, cv2.LINE_AA, 0, 0.08)
            middle = ((start[0] + end[0]) // 2, (start[1] + end[1]) // 2)
            cv2.putText(
                image,
                relation,
                middle,
                cv2.FONT_HERSHEY_SIMPLEX,
                0.38,
                color,
                1,
                cv2.LINE_AA,
            )
    for node_id, position in positions.items():
        item = node_by_id.get(node_id) or {}
        class_name = str(item.get("class_name") or "root")
        fine = any(token in class_name.lower() for token in ("cola", "coke", "can"))
        color = (55, 55, 230) if fine else (210, 125, 35)
        cv2.circle(image, position, 18, color, -1, cv2.LINE_AA)
        cv2.putText(
            image,
            f"{node_id}:{class_name}"[:42],
            (position[0] + 22, position[1] + 5),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.42,
            (238, 238, 238),
            1,
            cv2.LINE_AA,
        )
    return image[:, :, ::-1]


def scene_markdown(
    graph: dict[str, Any], source: Path, navigation: dict[str, Any]
) -> str:
    nodes = graph_nodes(graph)
    edges = [item for item in graph.get("edges") or [] if isinstance(item, dict)]
    fine_nodes = [
        item
        for item in nodes
        if str(item.get("class_name") or "").lower()
        in {"cola bottle", "cola can", "coke can", "coca cola can", "drink can", "can"}
    ]
    return (
        "# Reviewed semantic map + live fine relation updates\n"
        f"- graph source: `{source}`\n"
        f"- nodes: {len(nodes)}\n"
        f"- edges: {len(edges)}\n"
        f"- fine Coke-like nodes: {len(fine_nodes)}\n"
        "- coarse keyframe mapping: disabled\n"
        "- coarse reviewed map/objects: immutable\n"
        "- fine graph: refreshed after inspection materialization\n"
        f"- navigation task: `{navigation.get('navigation_task_state', 'unknown')}`\n"
        f"- queue state: `{navigation.get('reviewed_queue_state', 'unknown')}`\n"
        f"- recovery state: `{navigation.get('recovery_state', 'unknown')}`\n"
    )


def navigation_markdown(navigation: dict[str, Any]) -> str:
    plan = navigation.get("shadow_navigation_plan") or {}
    goal = plan.get("goal_xyt")
    source = "Agent HTTP" if plan.get("agent_command") else "reviewed/operator"
    return (
        "# G1 navigation queue\n"
        f"- source: `{source}`\n"
        f"- task: `{navigation.get('navigation_task_state', 'waiting')}`\n"
        f"- goal: `{goal if goal is not None else 'none'}`\n"
        f"- motion mode: `{plan.get('motion_mode', 'forward_path')}`\n"
        f"- Agent command: `{plan.get('agent_command_id', '')}`\n"
        f"- localization approved: `{navigation.get('localization_approved', False)}`\n"
        f"- gateway/token: `{navigation.get('gateway_ready', False)}` / "
        f"`{bool((navigation.get('token_adapter_status') or {}).get('ready'))}`\n"
    )


def maybe_log_image(entity: str, path: Path | None) -> None:
    if path is None or not path.is_file():
        return
    image = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
    if image is None:
        return
    if image.ndim == 2:
        image = cv2.cvtColor(image, cv2.COLOR_GRAY2RGB)
    elif image.shape[2] == 4:
        image = cv2.cvtColor(image, cv2.COLOR_BGRA2RGBA)
    else:
        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    rr.log(entity, rr.Image(np.ascontiguousarray(image)))


def log_graph(
    graph: dict[str, Any], source: Path, navigation: dict[str, Any], revision: int
) -> None:
    rr.set_time("relation_revision", sequence=revision)
    rr.log("/world/reviewed_graph", rr.Clear(recursive=True))
    nodes = graph_nodes(graph)
    centers: dict[str, np.ndarray] = {}
    box_centers: list[list[float]] = []
    box_sizes: list[list[float]] = []
    box_labels: list[str] = []
    box_colors: list[list[int]] = []
    for node in nodes:
        node_id = str(node.get("node_id") or node.get("object_id") or "")
        center = node.get("center")
        if node_id and isinstance(center, list) and len(center) >= 3:
            centers[node_id] = np.asarray(center[:3], dtype=np.float32)
        lower, upper = node.get("bbox_min"), node.get("bbox_max")
        if not (
            node_id
            and isinstance(lower, list)
            and isinstance(upper, list)
            and len(lower) >= 3
            and len(upper) >= 3
        ):
            continue
        minimum = np.asarray(lower[:3], dtype=np.float32)
        maximum = np.asarray(upper[:3], dtype=np.float32)
        size = np.maximum(maximum - minimum, 1.0e-4)
        class_name = str(node.get("class_name") or "unknown")
        is_fine = any(token in class_name.lower() for token in ("cola", "coke", "can"))
        box_centers.append(((minimum + maximum) * 0.5).tolist())
        box_sizes.append(size.tolist())
        box_labels.append(f"{node_id}\n{class_name}")
        box_colors.append([230, 55, 55] if is_fine else [40, 170, 255])
    if box_centers:
        rr.log(
            "/world/reviewed_graph/objects",
            rr.Boxes3D(
                centers=box_centers,
                sizes=box_sizes,
                labels=box_labels,
                colors=box_colors,
                show_labels=True,
                radii=0.015,
            ),
        )
    strips: list[list[list[float]]] = []
    labels: list[str] = []
    colors: list[list[int]] = []
    palette = {"on": [255, 210, 32], "inside": [0, 160, 255], "belong": [40, 210, 120]}
    for edge in graph.get("edges") or []:
        if not isinstance(edge, dict):
            continue
        parent = str(edge.get("parent_id") or "")
        child = str(edge.get("child_id") or "")
        if parent not in centers or child not in centers:
            continue
        relation = str(edge.get("relation") or "unknown")
        strips.append([centers[parent].tolist(), centers[child].tolist()])
        labels.append(f"{parent} --{relation}--> {child}")
        colors.append(palette.get(relation, [230, 230, 230]))
    if strips:
        rr.log(
            "/world/reviewed_graph/relations",
            rr.LineStrips3D(
                strips,
                labels=labels,
                colors=colors,
                radii=0.025,
                show_labels=True,
            ),
        )
    rr.log(
        "/online_world_model/relation_hierarchy",
        rr.Image(hierarchy_image(graph)),
    )
    rr.log(
        "/online_world_model/navigation_queue",
        rr.TextDocument(
            navigation_markdown(navigation),
            media_type=rr.MediaType.MARKDOWN,
        ),
    )
    rr.log(
        "/status",
        rr.TextDocument(
            scene_markdown(graph, source, navigation),
            media_type=rr.MediaType.MARKDOWN,
        ),
    )


def main() -> int:
    args = parse_args()
    preview = args.semantic_preview.expanduser().resolve()
    base_graph = args.base_graph.expanduser().resolve()
    fine_graph = args.fine_graph.expanduser().resolve()
    agent_graph = (
        None if args.agent_graph is None else args.agent_graph.expanduser().resolve()
    )
    navigation_status = (
        None
        if args.navigation_status is None
        else args.navigation_status.expanduser().resolve()
    )
    live_support_surface = (
        None
        if args.live_support_surface is None
        else args.live_support_surface.expanduser().resolve()
    )
    rgb_image = None if args.rgb_image is None else args.rgb_image.expanduser().resolve()
    semantic_map_image = (
        None
        if args.semantic_map_image is None
        else args.semantic_map_image.expanduser().resolve()
    )
    lidar_map_image = (
        None
        if args.lidar_map_image is None
        else args.lidar_map_image.expanduser().resolve()
    )
    output = args.output_dir.expanduser().resolve()
    output.mkdir(parents=True, exist_ok=True)
    with np.load(preview, allow_pickle=False) as data:
        points = np.asarray(data["points_m"], dtype=np.float32)
        colors = np.asarray(data["colors_rgb"], dtype=np.uint8)
    if points.ndim != 2 or points.shape[1] != 3 or colors.shape != points.shape:
        raise ValueError("reviewed semantic preview must contain matching Nx3 points/colors")

    blueprint = rrb.Blueprint(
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
                        name="LiDAR occupancy",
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
    rr.init("DREAM_G1_live_mapping", spawn=False, default_blueprint=blueprint)
    rr.save(str(output / "reviewed_relation_updates.rrd"))
    server_uri = rr.serve_grpc(
        grpc_port=int(args.grpc_port), server_memory_limit="4GB"
    )
    advertised_server_uri = (
        f"rerun+http://{args.advertised_host}:{int(args.grpc_port)}/proxy"
    )
    rr.serve_web_viewer(
        web_port=int(args.web_port),
        open_browser=not args.no_open_browser,
        connect_to=advertised_server_uri,
    )
    rr.send_blueprint(blueprint)
    rr.log(
        "/world/reviewed_semantic_points",
        rr.Points3D(positions=points, colors=colors, radii=0.018),
        static=True,
    )
    print(
        f"Reviewed relation Rerun: http://127.0.0.1:{args.web_port}",
        flush=True,
    )

    stopped = False

    def stop(_signum: int, _frame: object) -> None:
        nonlocal stopped
        stopped = True

    signal.signal(signal.SIGINT, stop)
    signal.signal(signal.SIGTERM, stop)
    started = time.monotonic()
    last_signature: tuple[Any, ...] | None = None
    revision = 0
    while not stopped and time.monotonic() - started < args.duration_sec:
        source = (
            agent_graph
            if agent_graph is not None and agent_graph.is_file()
            else fine_graph if fine_graph.is_file() else base_graph
        )
        if source.is_file():
            support_mtime = (
                0
                if live_support_surface is None
                or not live_support_surface.is_file()
                else live_support_surface.stat().st_mtime_ns
            )
            watched_paths = [navigation_status, rgb_image, semantic_map_image, lidar_map_image]
            watched_mtimes = tuple(
                0 if path is None or not path.is_file() else path.stat().st_mtime_ns
                for path in watched_paths
            )
            signature = (
                str(source), source.stat().st_mtime_ns, support_mtime, *watched_mtimes
            )
            if signature != last_signature:
                navigation: dict[str, Any] = {}
                if navigation_status is not None and navigation_status.is_file():
                    try:
                        value = json.loads(navigation_status.read_text(encoding="utf-8"))
                        navigation = value if isinstance(value, dict) else {}
                    except (OSError, json.JSONDecodeError):
                        navigation = {}
                revision += 1
                graph = load_graph(source)
                live_support_applied = False
                if support_mtime and live_support_surface is not None:
                    support = json.loads(
                        live_support_surface.read_text(encoding="utf-8")
                    )
                    graph = apply_live_support_surface(graph, support)
                    live_support_applied = True
                log_graph(graph, source, navigation, revision)
                maybe_log_image("/camera/rgb", rgb_image)
                maybe_log_image("/map2d/camera", semantic_map_image)
                maybe_log_image("/map2d/lidar", lidar_map_image)
                last_signature = signature
                atomic_json(
                    output / "report.json",
                    {
                        "status": "RUNNING",
                        "mode": "frozen_coarse_plus_fine_relation_updates",
                        "coarse_keyframe_updates": False,
                        "graph_source": str(source),
                        "revision": revision,
                        "node_count": len(graph_nodes(graph)),
                        "edge_count": len(graph.get("edges") or []),
                        "live_support_surface_applied": live_support_applied,
                        "live_support_surface": (
                            None
                            if live_support_surface is None
                            else str(live_support_surface)
                        ),
                        "web_url": f"http://127.0.0.1:{args.web_port}",
                        "advertised_grpc_uri": advertised_server_uri,
                    },
                )
        time.sleep(max(0.1, float(args.poll_sec)))
    report_path = output / "report.json"
    if report_path.is_file():
        try:
            report = json.loads(report_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            report = {}
        atomic_json(
            report_path,
            {
                **report,
                "status": "STOPPED",
                "stopped_reason": "signal" if stopped else "duration",
            },
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
