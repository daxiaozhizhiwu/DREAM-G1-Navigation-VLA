#!/usr/bin/env python3
"""Build an evidence-preserving Rerun timeline from a frozen simulation run.

This is an offline replay exporter, not a second experiment.  It consumes the
retained RGB-D frames, poses, planar-LiDAR scans, incremental fixture graphs,
semantic-map checkpoints, and committed fine-inspection graphs.  It never
invokes the simulator, VLM, detector, ground truth, or evaluation code.

The resulting recording deliberately contains both a ``frame`` sequence and a
``replay_time`` duration timeline.  The latter inserts short pauses at graph
milestones, which makes the recording suitable for a supplementary video.
"""

from __future__ import annotations

import argparse
import gc
import hashlib
import json
import math
import pickle
import re
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable

import cv2
import numpy as np


ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))


@dataclass(frozen=True)
class GraphSnapshot:
    processed_frames: int
    path: Path
    graph: dict[str, Any]


@dataclass(frozen=True)
class FineSnapshot:
    capture_frame: int
    parent_id: str
    path: Path
    graph: dict[str, Any]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-dir", required=True, type=Path)
    parser.add_argument("--output-dir", required=True, type=Path)
    parser.add_argument(
        "--rrd-name", default="gates_seed027_autonomous_timeline.rrd"
    )
    parser.add_argument("--map-log-stride", type=int, default=5)
    parser.add_argument("--depth-pixel-stride", type=int, default=10)
    parser.add_argument("--voxel-resolution", type=float, default=0.05)
    parser.add_argument("--max-map-points", type=int, default=65000)
    parser.add_argument("--base-frame-seconds", type=float, default=0.075)
    parser.add_argument("--intro-pause-seconds", type=float, default=1.5)
    parser.add_argument("--milestone-pause-seconds", type=float, default=1.15)
    return parser.parse_args()


def load_json(path: Path) -> dict[str, Any]:
    with path.open("r", encoding="utf-8") as handle:
        payload = json.load(handle)
    if not isinstance(payload, dict):
        raise ValueError(f"Expected JSON object: {path}")
    return payload


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                item = json.loads(line)
                if isinstance(item, dict):
                    rows.append(item)
    return rows


def nodes_as_list(graph: dict[str, Any]) -> list[dict[str, Any]]:
    nodes = graph.get("nodes") or []
    if isinstance(nodes, dict):
        return [dict(value) for value in nodes.values() if isinstance(value, dict)]
    return [dict(value) for value in nodes if isinstance(value, dict)]


def node_id(node: dict[str, Any]) -> str:
    return str(node.get("node_id") or node.get("object_id") or node.get("id") or "")


def load_fixture_snapshots(run_dir: Path) -> list[GraphSnapshot]:
    snapshots: list[GraphSnapshot] = []
    pattern = re.compile(r"fixture_scene_graph_frame_(\d+)\.json$")
    for path in sorted((run_dir / "02_mapping").glob("fixture_scene_graph_frame_*.json")):
        match = pattern.search(path.name)
        if match:
            snapshots.append(GraphSnapshot(int(match.group(1)), path, load_json(path)))
    if not snapshots:
        raise FileNotFoundError("No incremental fixture scene-graph snapshots found")
    return snapshots


def load_fine_snapshots(run_dir: Path) -> list[FineSnapshot]:
    snapshots: list[FineSnapshot] = []
    pattern = re.compile(r"online_capture_(\d+)_(.+)$")
    base = run_dir / "07_incremental_runs/fine_inspection/local_captures"
    for path in sorted(base.glob("online_capture_*/total_scene_graph/total_scene_graph.json")):
        match = pattern.match(path.parents[1].name)
        if match:
            snapshots.append(
                FineSnapshot(
                    capture_frame=int(match.group(1)),
                    parent_id=match.group(2),
                    path=path,
                    graph=load_json(path),
                )
            )
    if not snapshots:
        raise FileNotFoundError("No committed fine-inspection snapshots found")
    return snapshots


def fixture_graph_at(
    snapshots: list[GraphSnapshot], processed_frames: int
) -> dict[str, Any]:
    valid = [item for item in snapshots if item.processed_frames <= processed_frames]
    if not valid:
        return {
            "root_id": "floor_0",
            "nodes": {
                "floor_0": {
                    "node_id": "floor_0",
                    "object_id": "floor_0",
                    "class_name": "floor",
                    "parent_id": None,
                }
            },
            "edges": [],
        }
    return valid[-1].graph


def compose_temporal_graph(
    fixture_graph: dict[str, Any],
    fine_snapshots: list[FineSnapshot],
    source_frame: int,
) -> tuple[dict[str, Any], set[str], FineSnapshot | None]:
    """Compose current coarse nodes with only already committed fine nodes.

    A cumulative fine graph contains a finalized copy of all fixtures.  Reusing
    those fixture copies at an early capture would leak future knowledge, so
    this function keeps the coarse graph from the matching incremental fixture
    checkpoint and copies only fine nodes whose parent already exists.
    """

    coarse_nodes = nodes_as_list(fixture_graph)
    coarse_ids = {node_id(node) for node in coarse_nodes}
    nodes = {node_id(node): dict(node) for node in coarse_nodes if node_id(node)}
    edges = [dict(edge) for edge in (fixture_graph.get("edges") or [])]
    completed = [item for item in fine_snapshots if item.capture_frame <= source_frame]
    latest = completed[-1] if completed else None
    inspected_parents = {item.parent_id for item in completed}
    if latest is not None:
        existing_fine_ids: set[str] = set()
        for node in nodes_as_list(latest.graph):
            parent_id = str(node.get("parent_id") or "")
            if not parent_id or parent_id == "floor_0" or parent_id not in coarse_ids:
                continue
            identity = node_id(node)
            if not identity:
                identity = f"{parent_id}::{node.get('class_name', 'object')}"
            if identity in nodes or identity in existing_fine_ids:
                identity = f"{parent_id}::{identity}"
            item = dict(node)
            item["node_id"] = identity
            item["parent_id"] = parent_id
            nodes[identity] = item
            existing_fine_ids.add(identity)
            edges.append(
                {
                    "child_id": identity,
                    "parent_id": parent_id,
                    "relation": item.get("parent_relation") or "on",
                }
            )
    return (
        {"root_id": "floor_0", "nodes": nodes, "edges": edges},
        inspected_parents,
        latest,
    )


def command_target_id(command: dict[str, Any]) -> str:
    target = command.get("target_object") or {}
    return str(target.get("object_id") or command.get("object_id") or "")


def is_fixture_command(command: dict[str, Any]) -> bool:
    return bool(command) and (
        int(command.get("priority", 10) or 10) >= 100
        or str(command.get("mode") or "") == "inspect_support_object"
    )


def graph_signature(
    graph: dict[str, Any], active_target: str, inspected_parents: set[str]
) -> tuple[Any, ...]:
    ids = tuple(sorted(node_id(node) for node in nodes_as_list(graph)))
    return ids, active_target, tuple(sorted(inspected_parents))


def short_text(value: Any, limit: int = 18) -> str:
    text = str(value or "unknown")
    return text if len(text) <= limit else text[: limit - 2] + ".."


def render_relation_graph(
    graph: dict[str, Any],
    *,
    active_target: str,
    inspected_parents: set[str],
) -> np.ndarray:
    """Use the established grouped hierarchy renderer used by the paper assets."""

    # Keep this replay visually identical to the already exported paper figure:
    # one brown group per fixture, a blue fixture card at the group top, and
    # purple fine-object cards below their own support.  Active/pending state is
    # intentionally left to the adjacent queue panel, as in the original UI.
    from export_frozen_simulation_visuals import render_relation_hierarchy

    output_path = Path("/tmp/dream_frozen_timeline_hierarchy.png")
    image, _ = render_relation_hierarchy(
        graph,
        output_path,
        title="ONLINE HIERARCHICAL OBJECT RELATION GRAPH",
    )
    return image


def goal_from_command(command: dict[str, Any]) -> list[float] | None:
    goal = command.get("goal_xyt") if isinstance(command, dict) else None
    if isinstance(goal, (list, tuple)) and len(goal) >= 2:
        return [float(goal[0]), float(goal[1]), float(goal[2]) if len(goal) > 2 else 0.0]
    return None


def queue_markdown(
    graph: dict[str, Any],
    command: dict[str, Any],
    inspected_parents: set[str],
    inspection_classes: set[str],
    source_frame: int,
    fine_commit: FineSnapshot | None,
) -> str:
    fixtures = [n for n in nodes_as_list(graph) if str(n.get("parent_id") or "") == "floor_0"]
    fine = [n for n in nodes_as_list(graph) if n.get("parent_id") not in (None, "", "floor_0")]
    target_id = command_target_id(command)
    goal = goal_from_command(command)
    goal_text = "none" if goal is None else f"({goal[0]:.2f}, {goal[1]:.2f}, yaw={goal[2]:.2f})"
    fixture_active = is_fixture_command(command)
    pending = [
        node
        for node in fixtures
        if str(node.get("class_name") or "") in inspection_classes
        and node_id(node) not in inspected_parents
        and node_id(node) != target_id
    ]
    lines = [
        "# PBD-AG navigation / inspection queue",
        "",
        f"**Source frame:** {source_frame:03d}/580",
        "",
        "## Active item",
        "",
    ]
    if fixture_active:
        lines.append(f"- **P100 FIXTURE INSPECTION** — `{target_id}` — goal={goal_text}")
    elif goal is not None:
        lines.append(f"- **P10 FRONTIER EXPLORATION** — goal={goal_text}")
    else:
        lines.append(f"- **P10 FRONTIER MONITOR** — {command.get('reason', 'waiting')}")
    lines.extend(["", "## P100 pending fixture checks", ""])
    if pending:
        lines.extend(f"- `{node_id(node)}` ({node.get('class_name', 'fixture')})" for node in pending)
    else:
        lines.append("- no eligible unvisited fixture is currently queued")
    lines.extend(
        [
            "",
            "## Current world-model state",
            "",
            f"- confirmed coarse fixtures: **{len(fixtures)}**",
            f"- completed fixture inspections: **{len(inspected_parents)}**",
            f"- committed fine-grained nodes: **{len(fine)}**",
        ]
    )
    if fine_commit is not None and fine_commit.capture_frame == source_frame:
        lines.extend(
            [
                "",
                f"> **INSPECTION COMMIT:** `{fine_commit.parent_id}`; fine graph updated from retained multi-view evidence.",
            ]
        )
    return "\n".join(lines) + "\n"


class VoxelAccumulator:
    def __init__(self, resolution: float) -> None:
        self.resolution = float(resolution)
        self.cells: dict[tuple[int, int, int], tuple[np.ndarray, np.ndarray]] = {}

    def clear(self) -> None:
        self.cells.clear()

    def update(self, points: np.ndarray, colors: np.ndarray) -> None:
        if not len(points):
            return
        keys = np.floor(points / self.resolution).astype(np.int32)
        _, reverse = np.unique(keys, axis=0, return_index=True)
        for idx in reverse.tolist():
            key = tuple(int(v) for v in keys[idx])
            self.cells[key] = (points[idx].astype(np.float32), colors[idx].astype(np.uint8))

    def replace(self, points: np.ndarray, colors: np.ndarray) -> None:
        self.clear()
        self.update(points, colors)

    def arrays(self, maximum: int, seed: int) -> tuple[np.ndarray, np.ndarray]:
        if not self.cells:
            return np.empty((0, 3), np.float32), np.empty((0, 3), np.uint8)
        values = list(self.cells.values())
        if maximum > 0 and len(values) > maximum:
            rng = np.random.default_rng(seed)
            indices = np.sort(rng.choice(len(values), maximum, replace=False))
            values = [values[int(i)] for i in indices]
        return np.stack([v[0] for v in values]), np.stack([v[1] for v in values])


def rgbd_points(frame: dict[str, Any], pixel_stride: int) -> tuple[np.ndarray, np.ndarray]:
    rgb_bgr = cv2.imread(str(frame["rgb_path"]), cv2.IMREAD_COLOR)
    depth_raw = cv2.imread(str(frame["depth_path"]), cv2.IMREAD_UNCHANGED)
    if rgb_bgr is None or depth_raw is None:
        return np.empty((0, 3), np.float32), np.empty((0, 3), np.uint8)
    depth = depth_raw.astype(np.float32)
    if np.issubdtype(depth_raw.dtype, np.integer):
        depth /= 1000.0
    K = np.load(frame["intrinsics_path"]).astype(np.float32)
    pose = np.load(frame["camera_pose_path"]).astype(np.float32)
    height, width = depth.shape[:2]
    ys = np.arange(0, height, max(1, pixel_stride), dtype=np.int32)
    xs = np.arange(0, width, max(1, pixel_stride), dtype=np.int32)
    uu, vv = np.meshgrid(xs, ys)
    z = depth[vv, uu]
    valid = np.isfinite(z) & (z >= 0.20) & (z <= 5.0)
    if not np.any(valid):
        return np.empty((0, 3), np.float32), np.empty((0, 3), np.uint8)
    u = uu[valid].astype(np.float32)
    v = vv[valid].astype(np.float32)
    z = z[valid]
    camera = np.column_stack(
        [
            (u - K[0, 2]) * z / K[0, 0],
            (v - K[1, 2]) * z / K[1, 1],
            z,
            np.ones_like(z),
        ]
    )
    world = (pose @ camera.T).T[:, :3]
    colors = cv2.cvtColor(rgb_bgr, cv2.COLOR_BGR2RGB)[vv[valid], uu[valid]]
    finite = np.all(np.isfinite(world), axis=1)
    return world[finite].astype(np.float32), colors[finite].astype(np.uint8)


def load_checkpoint(path: Path) -> tuple[np.ndarray, np.ndarray]:
    with path.open("rb") as handle:
        payload = pickle.load(handle)
    points = payload["combined_xyz"]
    colors = payload["combined_rgb"]
    if hasattr(points, "detach"):
        points = points.detach().cpu().numpy()
    if hasattr(colors, "detach"):
        colors = colors.detach().cpu().numpy()
    result = (
        np.asarray(points, dtype=np.float32),
        np.clip(np.asarray(colors), 0, 255).astype(np.uint8),
    )
    del payload
    gc.collect()
    return result


def checkpoint_index(run_dir: Path) -> dict[int, Path]:
    result: dict[int, Path] = {}
    pattern = re.compile(r"semantic_map_frame_(\d+)\.pkl$")
    for path in sorted((run_dir / "02_mapping/semantic_map_checkpoints").glob("*.pkl")):
        match = pattern.search(path.name)
        if match:
            result[int(match.group(1))] = path
    return result


def point_bounds(final_checkpoint: Path) -> tuple[np.ndarray, np.ndarray]:
    points, _ = load_checkpoint(final_checkpoint)
    valid = points[np.all(np.isfinite(points), axis=1)]
    lower = np.percentile(valid[:, :2], 0.5, axis=0) - 0.5
    upper = np.percentile(valid[:, :2], 99.5, axis=0) + 0.5
    del points
    return lower.astype(np.float32), upper.astype(np.float32)


def semantic_topdown(
    points: np.ndarray,
    lower: np.ndarray,
    upper: np.ndarray,
    robot_xy: np.ndarray,
    goal_xy: np.ndarray | None,
) -> np.ndarray:
    canvas_h, canvas_w = 520, 720
    base = np.zeros((canvas_h, canvas_w, 3), dtype=np.uint8)
    if len(points):
        span = np.maximum(upper - lower, 1e-3)
        xy = points[:, :2]
        px = np.clip(((xy[:, 0] - lower[0]) / span[0] * (canvas_w - 1)).astype(int), 0, canvas_w - 1)
        py = np.clip(((upper[1] - xy[:, 1]) / span[1] * (canvas_h - 1)).astype(int), 0, canvas_h - 1)
        z = points[:, 2]
        floor = (z >= -0.12) & (z <= 0.18)
        obstacle = (z >= 0.20) & (z <= 1.55)
        base[py[floor], px[floor]] = (176, 176, 176)
        base[py[obstacle], px[obstacle]] = (236, 58, 58)
        kernel = np.ones((3, 3), np.uint8)
        red = cv2.dilate(np.all(base == (236, 58, 58), axis=2).astype(np.uint8), kernel)
        base[red.astype(bool)] = (236, 58, 58)
    span = np.maximum(upper - lower, 1e-3)
    def pixel(xy: np.ndarray) -> tuple[int, int]:
        return (
            int(np.clip((xy[0] - lower[0]) / span[0] * (canvas_w - 1), 0, canvas_w - 1)),
            int(np.clip((upper[1] - xy[1]) / span[1] * (canvas_h - 1), 0, canvas_h - 1)),
        )
    cv2.circle(base, pixel(robot_xy), 7, (20, 210, 235), -1, cv2.LINE_AA)
    if goal_xy is not None:
        cv2.circle(base, pixel(goal_xy), 8, (38, 235, 90), 2, cv2.LINE_AA)
        cv2.line(base, pixel(robot_xy), pixel(goal_xy), (38, 235, 90), 2, cv2.LINE_AA)
    cv2.putText(base, "RGB-D semantic occupancy", (14, 27), cv2.FONT_HERSHEY_SIMPLEX, 0.64, (245, 245, 245), 2, cv2.LINE_AA)
    cv2.putText(base, "gray: observed  red: obstacle  cyan: robot  green: next goal", (14, 50), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (225, 225, 225), 1, cv2.LINE_AA)
    return base


def letterbox(image: np.ndarray, width: int = 720, height: int = 520) -> np.ndarray:
    canvas = np.full((height, width, 3), 205, np.uint8)
    if image.ndim == 2:
        image = np.repeat(image[:, :, None], 3, axis=2)
    scale = min(width / image.shape[1], height / image.shape[0])
    size = (max(1, int(image.shape[1] * scale)), max(1, int(image.shape[0] * scale)))
    resized = cv2.resize(image, size, interpolation=cv2.INTER_NEAREST)
    x0, y0 = (width - size[0]) // 2, (height - size[1]) // 2
    canvas[y0 : y0 + size[1], x0 : x0 + size[0]] = resized
    return canvas


def fixture_points(graph: dict[str, Any]) -> tuple[np.ndarray, list[str]]:
    points: list[list[float]] = []
    labels: list[str] = []
    for node in nodes_as_list(graph):
        center = node.get("center")
        if node.get("parent_id") == "floor_0" and isinstance(center, list) and len(center) >= 3:
            points.append([float(v) for v in center[:3]])
            labels.append(f"{node.get('class_name', 'fixture')} | {node_id(node)}")
    return np.asarray(points, np.float32).reshape(-1, 3), labels


def fine_points(graph: dict[str, Any]) -> tuple[np.ndarray, list[str]]:
    points: list[list[float]] = []
    labels: list[str] = []
    for node in nodes_as_list(graph):
        center = node.get("center")
        if node.get("parent_id") not in (None, "", "floor_0") and isinstance(center, list) and len(center) >= 3:
            points.append([float(v) for v in center[:3]])
            labels.append(f"{node.get('class_name', 'object')} on {node.get('parent_id')}")
    return np.asarray(points, np.float32).reshape(-1, 3), labels


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def make_blueprint() -> Any:
    import rerun.blueprint as rrb

    return rrb.Blueprint(
        rrb.Vertical(
            rrb.Horizontal(
                rrb.Spatial3DView(name="PBD-AG autonomous 3D map", origin="/world"),
                rrb.Vertical(
                    rrb.Spatial2DView(name="Retained RGB observation", origin="/world/camera/rgb"),
                    rrb.Spatial2DView(name="RGB-D semantic occupancy", origin="/world/semantic_map"),
                    rrb.Spatial2DView(name="Planar LiDAR occupancy", origin="/world/lidar_map"),
                ),
                rrb.Vertical(
                    rrb.Spatial2DView(
                        name="Incremental relation hierarchy",
                        origin="/world_model/hierarchy",
                        background=[24, 28, 36],
                    ),
                    rrb.TextDocumentView(name="Navigation / inspection queue", origin="/world_model/queue"),
                    rrb.TextDocumentView(name="Replay status", origin="/status"),
                    row_shares=[3, 2, 1],
                ),
                column_shares=[2, 1, 1.55],
            ),
        ),
        rrb.TimePanel(
            state=rrb.PanelState.Expanded,
            timeline="replay_time",
            duration_cursor=0.0,
            playback_speed=1.0,
        ),
        collapse_panels=False,
    )


def set_times(rr: Any, frame: int, replay_seconds: float) -> None:
    rr.set_time("frame", sequence=int(frame))
    rr.set_time("replay_time", duration=float(replay_seconds))


def main() -> None:
    args = parse_args()
    run_dir = args.run_dir.resolve()
    output_dir = args.output_dir.resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    rrd_path = output_dir / args.rrd_name

    capture = load_json(run_dir / "01_capture/frames.json")
    frames = list(capture.get("frames") or [])
    if len(frames) != 581:
        raise RuntimeError(f"Expected the frozen 581-frame run, found {len(frames)}")
    mapping_rows = load_jsonl(run_dir / "02_mapping/frames.jsonl")
    fixture_snapshots = load_fixture_snapshots(run_dir)
    fine_snapshots = load_fine_snapshots(run_dir)
    checkpoints = checkpoint_index(run_dir)
    if not checkpoints:
        raise RuntimeError("No semantic map checkpoints found")
    lower, upper = point_bounds(checkpoints[max(checkpoints)])
    run_summary = load_json(run_dir / "02_mapping/run_summary.json")
    inspection_classes = set(run_summary.get("fixture_inspection_classes") or [])

    import rerun as rr
    from dream.navigation.lidar_occupancy import SparseLidarOccupancy

    rr.init("PBD_AG_frozen_autonomous_timeline", spawn=False)
    rr.save(str(rrd_path), default_blueprint=make_blueprint())
    rr.log("/world", rr.ViewCoordinates.RIGHT_HAND_Z_UP, static=True)
    rr.log(
        "/provenance",
        rr.TextDocument(
            "# Frozen evidence replay\n\n"
            "Offline reconstruction from the retained 581 RGB-D/LiDAR observations, "
            "poses, incremental fixture snapshots, and committed fine-inspection "
            "snapshots. No simulator, VLM, detector, GT, or evaluator is rerun.",
            media_type=rr.MediaType.MARKDOWN,
        ),
        static=True,
    )

    voxel = VoxelAccumulator(args.voxel_resolution)
    lidar = SparseLidarOccupancy(
        resolution_m=0.05,
        min_occupied_hits=2,
        max_range_hit_ratio=0.985,
        ray_stride=2,
    )
    trajectory: list[list[float]] = []
    replay_seconds = 0.0
    set_times(rr, 0, replay_seconds)
    rr.log("/world/point_cloud", rr.Clear(recursive=True))
    rr.log("/world/semantic_occupancy", rr.Clear(recursive=True))
    empty_graph, inspected, _ = compose_temporal_graph(
        fixture_graph_at(fixture_snapshots, 0), fine_snapshots, -1
    )
    empty_hierarchy = render_relation_graph(empty_graph, active_target="", inspected_parents=set())
    rr.log("/world_model/hierarchy", rr.Image(empty_hierarchy[:, :, ::-1]).compress(jpeg_quality=94))
    rr.log(
        "/world_model/queue",
        rr.TextDocument(
            "# PBD-AG navigation / inspection queue\n\n"
            "**Empty map initialization**\n\n"
            "- no confirmed fixture\n"
            "- inspection queue empty\n"
            "- controller will begin frontier exploration\n",
            media_type=rr.MediaType.MARKDOWN,
        ),
    )
    rr.log(
        "/status",
        rr.TextDocument(
            "# Frozen replay ready\n- source observations: 581\n- state: empty occupancy / empty graph\n- next: autonomous frontier exploration\n",
            media_type=rr.MediaType.MARKDOWN,
        ),
    )
    replay_seconds += args.intro_pause_seconds

    previous_graph_signature: tuple[Any, ...] | None = None
    previous_processed_snapshot = 0
    checkpoint_resets: list[int] = []
    milestones: list[dict[str, Any]] = []
    for source_frame, frame in enumerate(frames):
        timeline_frame = source_frame + 1
        processed_frames = source_frame + 1
        row = mapping_rows[source_frame] if source_frame < len(mapping_rows) else {}
        command = dict(row.get("navigation_command") or frame.get("navigation_command") or {})
        goal = goal_from_command(command)
        goal_xy = np.asarray(goal[:2], np.float32) if goal is not None else None
        base_pose = np.load(frame["base_pose_path"]).astype(np.float32)
        robot_xyz = base_pose[:3, 3]
        trajectory.append(robot_xyz.astype(float).tolist())

        points_new, colors_new = rgbd_points(frame, args.depth_pixel_stride)
        voxel.update(points_new, colors_new)
        if processed_frames in checkpoints:
            checkpoint_points, checkpoint_colors = load_checkpoint(checkpoints[processed_frames])
            voxel.replace(checkpoint_points, checkpoint_colors)
            checkpoint_resets.append(processed_frames)
            del checkpoint_points, checkpoint_colors

        lidar.update_frame(frame)
        fixture_graph = fixture_graph_at(fixture_snapshots, processed_frames)
        current_graph, inspected, latest_fine = compose_temporal_graph(
            fixture_graph, fine_snapshots, source_frame
        )
        active_target = command_target_id(command) if is_fixture_command(command) else ""
        signature = graph_signature(current_graph, active_target, inspected)
        milestone = signature != previous_graph_signature
        fine_commit = next(
            (item for item in fine_snapshots if item.capture_frame == source_frame), None
        )
        if fine_commit is not None:
            milestone = True
        set_times(rr, timeline_frame, replay_seconds)

        rgb_bgr = cv2.imread(str(frame["rgb_path"]), cv2.IMREAD_COLOR)
        if rgb_bgr is not None:
            if fine_commit is not None:
                cv2.rectangle(rgb_bgr, (0, 0), (rgb_bgr.shape[1] - 1, rgb_bgr.shape[0] - 1), (40, 220, 90), 7)
                cv2.rectangle(rgb_bgr, (0, 0), (rgb_bgr.shape[1], 46), (24, 31, 38), -1)
                cv2.putText(
                    rgb_bgr,
                    f"FINE INSPECTION COMMIT: {fine_commit.parent_id}",
                    (14, 31),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.69,
                    (80, 235, 120),
                    2,
                    cv2.LINE_AA,
                )
            rr.log("/world/camera/rgb", rr.Image(rgb_bgr[:, :, ::-1]).compress(jpeg_quality=88))

        if source_frame % max(1, args.map_log_stride) == 0 or source_frame == len(frames) - 1:
            map_points, map_colors = voxel.arrays(args.max_map_points, source_frame)
            if len(map_points):
                rr.log("/world/point_cloud", rr.Points3D(map_points, colors=map_colors, radii=0.018))
                topdown = semantic_topdown(map_points, lower, upper, robot_xyz[:2], goal_xy)
                rr.log("/world/semantic_map", rr.Image(topdown))
                obstacle = map_points[(map_points[:, 2] >= 0.20) & (map_points[:, 2] <= 1.55)]
                if len(obstacle) > 10000:
                    obstacle = obstacle[np.linspace(0, len(obstacle) - 1, 10000).astype(int)]
                if len(obstacle):
                    rr.log("/world/semantic_occupancy/obstacles", rr.Points3D(obstacle, colors=[235, 55, 55], radii=0.024))
            _, lidar_vis, _ = lidar.render(
                padding_m=1.0,
                robot_xy=robot_xyz[:2],
                goal_xy=goal_xy,
            )
            rr.log("/world/lidar_map", rr.Image(letterbox(lidar_vis)))
            if lidar.latest_endpoints.size:
                rr.log("/world/lidar/current_scan", rr.Points3D(lidar.latest_endpoints, colors=[70, 220, 115], radii=0.016))

        rr.log("/world/robot", rr.Transform3D(translation=robot_xyz, mat3x3=base_pose[:3, :3], axis_length=0.32))
        rr.log("/world/robot/body", rr.Points3D([robot_xyz], colors=[255, 225, 30], radii=0.11))
        if len(trajectory) >= 2:
            rr.log("/world/trajectory", rr.LineStrips3D([np.asarray(trajectory, np.float32)], colors=[0, 190, 230], radii=0.018))
        if goal is not None:
            color = [55, 235, 95] if is_fixture_command(command) else [255, 185, 35]
            goal_xyz = [goal[0], goal[1], 0.10]
            rr.log("/world/navigation_goal", rr.Points3D([goal_xyz], colors=color, radii=0.15, labels=["NEXT GOAL"]))
            rr.log("/world/navigation_goal_line", rr.LineStrips3D([[robot_xyz.tolist(), goal_xyz]], colors=color, radii=0.022))
        else:
            rr.log("/world/navigation_goal", rr.Clear(recursive=True))
            rr.log("/world/navigation_goal_line", rr.Clear(recursive=True))

        if signature != previous_graph_signature or fine_commit is not None:
            hierarchy = render_relation_graph(
                current_graph,
                active_target=active_target,
                inspected_parents=inspected,
            )
            rr.log("/world_model/hierarchy", rr.Image(hierarchy[:, :, ::-1]).compress(jpeg_quality=94))
            coarse_xyz, coarse_labels = fixture_points(current_graph)
            if len(coarse_xyz):
                rr.log("/world/graph_nodes/fixtures", rr.Points3D(coarse_xyz, colors=[80, 175, 235], radii=0.105, labels=coarse_labels))
            else:
                rr.log("/world/graph_nodes/fixtures", rr.Clear(recursive=True))
            fine_xyz, fine_labels = fine_points(current_graph)
            if len(fine_xyz):
                rr.log("/world/graph_nodes/fine", rr.Points3D(fine_xyz, colors=[245, 155, 65], radii=0.065, labels=fine_labels))
            else:
                rr.log("/world/graph_nodes/fine", rr.Clear(recursive=True))
            milestone_record = {
                "source_frame": source_frame,
                "processed_frames": processed_frames,
                "coarse_nodes": int(len(coarse_xyz)),
                "fine_nodes": int(len(fine_xyz)),
                "active_target": active_target or None,
                "fine_commit_parent": fine_commit.parent_id if fine_commit else None,
            }
            milestones.append(milestone_record)
            previous_graph_signature = signature

        rr.log(
            "/world_model/queue",
            rr.TextDocument(
                queue_markdown(
                    current_graph,
                    command,
                    inspected,
                    inspection_classes,
                    source_frame,
                    fine_commit,
                ),
                media_type=rr.MediaType.MARKDOWN,
            ),
        )
        coarse_count = sum(
            n.get("parent_id") == "floor_0" for n in nodes_as_list(current_graph)
        )
        fine_count = sum(
            n.get("parent_id") not in (None, "", "floor_0")
            for n in nodes_as_list(current_graph)
        )
        status = (
            "# PBD-AG frozen autonomous replay\n"
            f"- source frame: **{source_frame:03d}/580** (581 retained observations)\n"
            f"- replay time: **{replay_seconds:.2f} s**\n"
            f"- controller: **{'P100 fixture inspection' if is_fixture_command(command) else 'P10 frontier exploration'}**\n"
            f"- confirmed coarse fixtures: **{coarse_count}/9**\n"
            f"- committed fine nodes: **{fine_count}**\n"
            f"- completed inspections: **{len(inspected)}/7**\n"
            "- map: frozen RGB-D reconstruction anchored by original semantic checkpoints\n"
            "- graph: original 20-frame fixture snapshots + committed fine snapshots\n"
            "- inference rerun: **none**\n"
        )
        if fine_commit is not None:
            status += f"\n> Fine inspection of **{fine_commit.parent_id}** committed at this frame.\n"
        rr.log("/status", rr.TextDocument(status, media_type=rr.MediaType.MARKDOWN))

        replay_seconds += args.base_frame_seconds
        if milestone:
            replay_seconds += args.milestone_pause_seconds
        previous_processed_snapshot = max(
            [s.processed_frames for s in fixture_snapshots if s.processed_frames <= processed_frames]
            or [previous_processed_snapshot]
        )

    # Re-assert the playback blueprint after all data has been logged.  When a
    # recording is loaded from disk, this final command keeps the time panel on
    # the duration timeline at the empty-map prologue instead of allowing the
    # viewer's latest-data heuristic to choose an intermediate event.
    rr.send_blueprint(make_blueprint())

    metrics = load_json(run_dir / "06_evaluation/experiment_summary.json").get("metrics", {})
    fine_metrics = load_json(run_dir / "06_evaluation/fine_grained_metrics.json")
    manifest = {
        "schema_version": "dream/frozen-simulation-timeline-replay/v1",
        "created_from": str(run_dir),
        "rrd_path": str(rrd_path),
        "source_frames": len(frames),
        "timeline_states": len(frames) + 1,
        "timelines": {
            "frame": "0 is the empty-map prologue; source frame k is timeline frame k+1",
            "replay_time": {
                "duration_seconds": replay_seconds,
                "base_frame_seconds": args.base_frame_seconds,
                "intro_pause_seconds": args.intro_pause_seconds,
                "milestone_pause_seconds": args.milestone_pause_seconds,
            },
        },
        "fixture_snapshot_frames": [s.processed_frames for s in fixture_snapshots],
        "fine_commit_frames": [s.capture_frame for s in fine_snapshots],
        "fine_commit_parents": [s.parent_id for s in fine_snapshots],
        "semantic_checkpoint_resets": checkpoint_resets,
        "milestones": milestones,
        "provenance": {
            "offline_replay": True,
            "original_online_rrd_retained": False,
            "simulator_rerun": False,
            "vlm_rerun": False,
            "detector_rerun": False,
            "ground_truth_used_to_construct_timeline": False,
            "point_cloud_method": "frozen RGB-D/pose voxel reconstruction, reset to original semantic checkpoints at retained checkpoint frames",
            "coarse_graph_method": "latest original 20-frame fixture snapshot without future-state interpolation",
            "fine_graph_method": "committed cumulative fine nodes aligned to retained inspection capture IDs; future coarse nodes are excluded",
        },
        "frozen_metrics_unchanged": {
            "coarse": metrics.get("node_detection"),
            "fine": fine_metrics.get("node_detection") or fine_metrics.get("metrics", {}).get("node_detection"),
        },
    }
    manifest_path = output_dir / "gates_seed027_autonomous_timeline_manifest.json"
    manifest_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    readme = output_dir / "README_timeline_replay.md"
    readme.write_text(
        "# Gates Bedroom seed027 frozen autonomous replay\n\n"
        "This `.rrd` begins with an empty map and replays 581 retained observations. "
        "Use the `replay_time` timeline for the supplementary-video pacing; use the "
        "`frame` timeline for exact source-frame inspection.\n\n"
        "```bash\n"
        f"/home/dream/miniforge3/envs/dream/bin/rerun '{rrd_path}' --window-size 1920x1080\n"
        "```\n\n"
        "The recording is an offline evidence replay rather than the unavailable "
        "original live `.rrd`. It does not rerun perception or modify the frozen metrics.\n",
        encoding="utf-8",
    )
    print(f"[done] RRD: {rrd_path}")
    print(f"[done] size: {rrd_path.stat().st_size / (1024**2):.1f} MiB")
    print(f"[done] sha256: {sha256(rrd_path)}")
    print(f"[done] manifest: {manifest_path}")


if __name__ == "__main__":
    main()
