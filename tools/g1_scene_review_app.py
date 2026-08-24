#!/usr/bin/env python3
"""Interactive, non-destructive review of a captured G1 coarse scene graph."""

from __future__ import annotations

import argparse
import base64
import io
import json
import math
import sys
import threading
import webbrowser
from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image
from PIL import ImageDraw


ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from dream.scene_graph.manual_review import (  # noqa: E402
    ALLOWED_COARSE_CLASSES,
    CLASS_COLORS,
    ReviewSession,
    oriented_box_corners,
)


BOX_EDGES = (
    (0, 1),
    (1, 2),
    (2, 3),
    (3, 0),
    (4, 5),
    (5, 6),
    (6, 7),
    (7, 4),
    (0, 4),
    (1, 5),
    (2, 6),
    (3, 7),
)

GEOMETRY_FIELD_LABELS = (
    "中心 X",
    "中心 Y",
    "中心 Z",
    "尺寸 L",
    "尺寸 W",
    "尺寸 H",
    "yaw",
)


def parse_geometry_form_values(*values: Any) -> tuple[list[float], list[float], float]:
    """Validate values emitted by Dash number inputs and preserve full precision."""
    if len(values) != len(GEOMETRY_FIELD_LABELS):
        raise ValueError("几何参数数量不正确")
    parsed: list[float] = []
    invalid: list[str] = []
    for label, value in zip(GEOMETRY_FIELD_LABELS, values, strict=True):
        try:
            number = float(value)
        except (TypeError, ValueError):
            invalid.append(label)
            continue
        if not math.isfinite(number):
            invalid.append(label)
            continue
        parsed.append(number)
    if invalid:
        raise ValueError(
            f"以下字段为空或不是有效数字：{', '.join(invalid)}。"
            "请完成输入后按 Enter 或点击输入框外，再保存。"
        )
    center = parsed[:3]
    size = parsed[3:6]
    if any(value <= 0.02 for value in size):
        raise ValueError("尺寸 L/W/H 必须都大于 0.02 m")
    return center, size, parsed[6]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run_dir", help="debug/g1_complete_teleop_twin_<timestamp>")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=9880)
    parser.add_argument("--max-cloud-points", type=int, default=50000)
    parser.add_argument("--no-browser", action="store_true")
    parser.add_argument(
        "--reset",
        action="store_true",
        help="Reinitialize the working review state from the immutable source graph.",
    )
    return parser.parse_args()


def color_css(class_name: str, opacity: float = 1.0) -> str:
    color = CLASS_COLORS.get(class_name, (210, 210, 210))
    return f"rgba({color[0]},{color[1]},{color[2]},{opacity})"


def active_objects(state: dict[str, Any], *, include_deleted: bool = True) -> list[dict[str, Any]]:
    objects = list(state.get("objects") or [])
    if not include_deleted:
        objects = [obj for obj in objects if obj.get("review_status") != "deleted"]
    return objects


def make_3d_figure(
    session: ReviewSession,
    state: dict[str, Any],
    selected_id: str | None,
    max_points: int,
    display_mode: str = "height",
    above_ground_threshold_m: float = 0.05,
) -> Any:
    import plotly.graph_objects as go

    points = session.points
    colors = session.colors
    if max_points > 0 and points.shape[0] > max_points:
        rng = np.random.default_rng(7)
        indices = np.sort(rng.choice(points.shape[0], max_points, replace=False))
        points = points[indices]
        colors = colors[indices]
    floor_height = float(state.get("floor_height_m", 0.0))
    threshold = max(0.0, float(above_ground_threshold_m or 0.0))
    heights = points[:, 2] - floor_height
    fig = go.Figure()
    if display_mode == "rgb":
        point_colors = [f"rgb({r},{g},{b})" for r, g, b in colors.tolist()]
        fig.add_trace(
            go.Scatter3d(
                x=points[:, 0],
                y=points[:, 1],
                z=points[:, 2],
                mode="markers",
                name="原始 RGB 点云",
                marker={"size": 1.8, "color": point_colors, "opacity": 0.52},
                customdata=heights,
                hovertemplate=(
                    "x=%{x:.2f} y=%{y:.2f} z=%{z:.2f}<br>"
                    "离地=%{customdata:.2f} m<extra></extra>"
                ),
            )
        )
    else:
        elevated = heights > threshold
        ground = ~elevated
        if np.any(ground):
            fig.add_trace(
                go.Scatter3d(
                    x=points[ground, 0],
                    y=points[ground, 1],
                    z=points[ground, 2],
                    mode="markers",
                    name=f"地面/阈值以下 ≤ {threshold:.2f} m",
                    marker={"size": 1.35, "color": "#6c747a", "opacity": 0.22},
                    customdata=heights[ground],
                    hovertemplate=(
                        "x=%{x:.2f} y=%{y:.2f} z=%{z:.2f}<br>"
                        "离地=%{customdata:.2f} m<extra></extra>"
                    ),
                )
            )
        if np.any(elevated):
            elevated_heights = heights[elevated]
            fig.add_trace(
                go.Scatter3d(
                    x=points[elevated, 0],
                    y=points[elevated, 1],
                    z=points[elevated, 2],
                    mode="markers",
                    name=f"高于地面 > {threshold:.2f} m",
                    marker={
                        "size": 2.05,
                        "color": "#d6dde1",
                        "opacity": 0.64,
                    },
                    customdata=elevated_heights,
                    hovertemplate=(
                        "x=%{x:.2f} y=%{y:.2f} z=%{z:.2f}<br>"
                        "离地=%{customdata:.2f} m<extra></extra>"
                    ),
                )
            )
    for obj in active_objects(state):
        deleted = obj.get("review_status") == "deleted"
        corners = oriented_box_corners(obj)
        xs: list[float | None] = []
        ys: list[float | None] = []
        zs: list[float | None] = []
        for start, end in BOX_EDGES:
            xs.extend([float(corners[start, 0]), float(corners[end, 0]), None])
            ys.extend([float(corners[start, 1]), float(corners[end, 1]), None])
            zs.extend([float(corners[start, 2]), float(corners[end, 2]), None])
        selected = obj["object_id"] == selected_id
        color = "rgba(255,70,70,0.42)" if deleted else color_css(obj["class_name"], 1.0)
        fig.add_trace(
            go.Scatter3d(
                x=xs,
                y=ys,
                z=zs,
                mode="lines",
                name=f"{obj['object_id']} · {obj['class_name']}",
                line={"color": color, "width": 11 if selected else 5},
                opacity=0.35 if deleted else 0.95,
                hovertemplate=(
                    f"{obj['object_id']}<br>{obj['class_name']}<br>"
                    f"status={obj['review_status']}<extra></extra>"
                ),
                showlegend=False,
            )
        )
        fig.add_trace(
            go.Scatter3d(
                x=[obj["center"][0]],
                y=[obj["center"][1]],
                z=[obj["center"][2]],
                mode="markers+text" if selected else "markers",
                marker={
                    "size": 8 if selected else 5,
                    "color": color,
                    "symbol": "diamond",
                },
                text=[obj["object_id"]] if selected else None,
                textposition="top center",
                customdata=[obj["object_id"]],
                hovertemplate=(
                    f"{obj['object_id']}<br>{obj['class_name']}<br>"
                    "x=%{x:.2f} y=%{y:.2f} z=%{z:.2f}<extra></extra>"
                ),
                showlegend=False,
            )
        )
    fig.update_layout(
        uirevision="manual-review-3d",
        margin={"l": 0, "r": 0, "t": 35, "b": 0},
        paper_bgcolor="#10161d",
        plot_bgcolor="#10161d",
        font={"color": "#eaf0f4"},
        scene={
            "aspectmode": "data",
            "xaxis": {"title": "map x (m)", "backgroundcolor": "#111a22"},
            "yaxis": {"title": "map y (m)", "backgroundcolor": "#111a22"},
            "zaxis": {"title": "map z (m)", "backgroundcolor": "#111a22"},
        },
        title=(
            "原始 RGB 点云 + 可编辑定向 3D 包围盒"
            if display_mode == "rgb"
            else (
                "离地点轻度高亮 + 可编辑定向 3D 包围盒"
                f"（地面 z={floor_height:.3f} m，阈值={threshold:.2f} m）"
            )
        ),
    )
    return fig


def height_highlight_summary(
    session: ReviewSession,
    state: dict[str, Any],
    threshold_m: float,
) -> str:
    floor_height = float(state.get("floor_height_m", 0.0))
    threshold = max(0.0, float(threshold_m or 0.0))
    heights = session.points[:, 2] - floor_height
    count = int(np.count_nonzero(heights > threshold))
    total = int(heights.size)
    ratio = 100.0 * count / total if total else 0.0
    return (
        f"估计地面 z={floor_height:.3f} m；高于地面 {threshold:.2f} m："
        f"{count:,}/{total:,} 点（{ratio:.1f}%）"
    )


def make_2d_figure(
    session: ReviewSession,
    state: dict[str, Any],
    selected_id: str | None,
) -> Any:
    import plotly.graph_objects as go

    pgm = session.artifacts["nav_map_pgm"]
    metadata_path = session.artifacts["nav_map_json"]
    fig = go.Figure()
    if pgm.exists() and metadata_path.exists():
        image = np.asarray(Image.open(pgm).convert("RGB"))
        metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
        resolution = float(
            metadata.get("exported_resolution_m_per_pixel")
            or metadata.get("grid_resolution_m")
            or 0.05
        )
        origin = metadata.get("origin_xy_m") or [0.0, 0.0]
        fig.add_trace(
            go.Image(
                z=image,
                x0=float(origin[0]),
                y0=float(origin[1]) + image.shape[0] * resolution,
                dx=resolution,
                dy=-resolution,
                hovertemplate="x=%{x:.2f} m<br>y=%{y:.2f} m<extra></extra>",
            )
        )
    for obj in active_objects(state):
        deleted = obj.get("review_status") == "deleted"
        corners = oriented_box_corners(obj)[:4]
        corners = np.vstack([corners, corners[0]])
        selected = obj["object_id"] == selected_id
        color = "rgba(255,70,70,0.5)" if deleted else color_css(obj["class_name"])
        fig.add_trace(
            go.Scatter(
                x=corners[:, 0],
                y=corners[:, 1],
                mode="lines",
                line={"color": color, "width": 6 if selected else 3},
                fill="toself" if selected else None,
                fillcolor=color_css(obj["class_name"], 0.18) if selected else None,
                name=obj["object_id"],
                customdata=[obj["object_id"]] * len(corners),
                hovertemplate=(
                    f"{obj['object_id']} · {obj['class_name']}<br>"
                    "x=%{x:.2f} y=%{y:.2f}<extra></extra>"
                ),
                showlegend=False,
                opacity=0.35 if deleted else 1.0,
            )
        )
        fig.add_annotation(
            x=obj["center"][0],
            y=obj["center"][1],
            text=obj["object_id"],
            showarrow=False,
            font={"size": 10, "color": color},
            bgcolor="rgba(10,16,22,0.72)",
        )
    fig.update_layout(
        uirevision="manual-review-2d",
        title="二维占据图（几何保持不变）+ 人工语义包围盒投影",
        margin={"l": 45, "r": 10, "t": 45, "b": 40},
        paper_bgcolor="#10161d",
        plot_bgcolor="#10161d",
        font={"color": "#eaf0f4"},
        xaxis={"title": "map x (m)", "scaleanchor": "y"},
        yaxis={"title": "map y (m)"},
    )
    return fig


def make_graph_figure(state: dict[str, Any], selected_id: str | None) -> Any:
    import plotly.graph_objects as go

    objects = active_objects(state, include_deleted=False)
    by_parent: dict[str, list[dict[str, Any]]] = {}
    for obj in objects:
        by_parent.setdefault(str(obj.get("parent_id") or "floor_0"), []).append(obj)
    levels: dict[str, int] = {"floor_0": 0}
    for _ in range(len(objects) + 1):
        changed = False
        for obj in objects:
            parent = str(obj.get("parent_id") or "floor_0")
            if parent in levels and obj["object_id"] not in levels:
                levels[obj["object_id"]] = levels[parent] + 1
                changed = True
        if not changed:
            break
    grouped: dict[int, list[str]] = {}
    for node_id, depth in levels.items():
        grouped.setdefault(depth, []).append(node_id)
    positions: dict[str, tuple[float, float]] = {}
    for depth, node_ids in sorted(grouped.items()):
        for index, node_id in enumerate(sorted(node_ids)):
            positions[node_id] = (index - (len(node_ids) - 1) / 2.0, -depth)
    fig = go.Figure()
    for obj in objects:
        child = obj["object_id"]
        parent = str(obj.get("parent_id") or "floor_0")
        if child not in positions or parent not in positions:
            continue
        fig.add_trace(
            go.Scatter(
                x=[positions[parent][0], positions[child][0]],
                y=[positions[parent][1], positions[child][1]],
                mode="lines",
                line={"color": "#71808d", "width": 2},
                hoverinfo="skip",
                showlegend=False,
            )
        )
        fig.add_annotation(
            x=(positions[parent][0] + positions[child][0]) / 2,
            y=(positions[parent][1] + positions[child][1]) / 2,
            text=str(obj.get("relation") or "on"),
            showarrow=False,
            font={"size": 10, "color": "#a9b7c2"},
        )
    all_nodes = [("floor_0", "floor")] + [
        (obj["object_id"], obj["class_name"]) for obj in objects
    ]
    for node_id, class_name in all_nodes:
        if node_id not in positions:
            continue
        selected = node_id == selected_id
        fig.add_trace(
            go.Scatter(
                x=[positions[node_id][0]],
                y=[positions[node_id][1]],
                mode="markers+text",
                marker={
                    "size": 38 if selected else 28,
                    "color": "#c4c9ce" if class_name == "floor" else color_css(class_name),
                    "line": {"color": "white", "width": 3 if selected else 1},
                },
                text=[f"{class_name}<br>{node_id}"],
                textposition="bottom center",
                customdata=[node_id],
                hovertemplate=f"{node_id} · {class_name}<extra></extra>",
                showlegend=False,
            )
        )
    fig.update_layout(
        title="人工审校关系图（提交时同步生成 JSON/PKL/HTML/PNG）",
        margin={"l": 20, "r": 20, "t": 45, "b": 20},
        paper_bgcolor="#10161d",
        plot_bgcolor="#10161d",
        font={"color": "#eaf0f4"},
        xaxis={"visible": False},
        yaxis={"visible": False},
        uirevision="manual-review-graph",
    )
    return fig


def table_rows(state: dict[str, Any]) -> list[dict[str, Any]]:
    rows = []
    for obj in active_objects(state):
        provenance = obj.get("provenance") or {}
        rows.append(
            {
                "object_id": obj["object_id"],
                "class": obj["class_name"],
                "status": obj["review_status"],
                "points": provenance.get("num_points", "manual"),
                "confidence": provenance.get("confidence", 1.0),
                "center": ", ".join(f"{v:.2f}" for v in obj["center"]),
                "size": ", ".join(f"{v:.2f}" for v in obj["size"]),
                "yaw": round(float(obj.get("yaw_deg") or 0.0), 1),
            }
        )
    return rows


def _project_review_box(
    image: Image.Image,
    obj: dict[str, Any],
    map_t_camera: Any,
    camera_k: Any,
) -> Image.Image:
    output = image.copy()
    draw = ImageDraw.Draw(output)
    corners = oriented_box_corners(obj)
    pose = np.asarray(map_t_camera, dtype=np.float64).reshape((4, 4))
    intrinsic = np.asarray(camera_k, dtype=np.float64).reshape((3, 3))
    homogeneous = np.column_stack([corners, np.ones(8)])
    camera_points = (np.linalg.inv(pose) @ homogeneous.T).T[:, :3]
    valid = camera_points[:, 2] > 0.05
    projected = np.zeros((8, 2), dtype=np.float64)
    projected[:, 0] = intrinsic[0, 0] * camera_points[:, 0] / np.maximum(camera_points[:, 2], 1e-6) + intrinsic[0, 2]
    projected[:, 1] = intrinsic[1, 1] * camera_points[:, 1] / np.maximum(camera_points[:, 2], 1e-6) + intrinsic[1, 2]
    color = CLASS_COLORS.get(obj["class_name"], (255, 255, 255))
    for start, end in BOX_EDGES:
        if not (valid[start] and valid[end]):
            continue
        p0 = tuple(float(v) for v in projected[start])
        p1 = tuple(float(v) for v in projected[end])
        draw.line([p0, p1], fill=color, width=4)
    draw.rectangle((6, 6, min(output.width - 6, 330), 38), fill=(8, 14, 20))
    draw.text(
        (12, 12),
        f"{obj['object_id']} | {obj['class_name']}",
        fill=color,
    )
    return output


def evidence_gallery(session: ReviewSession, state: dict[str, Any], selected_id: str | None) -> list[Any]:
    from dash import html

    obj = next(
        (item for item in active_objects(state) if item["object_id"] == selected_id),
        None,
    )
    if obj is None:
        return [html.Div("请选择对象。", className="hint")]
    obs_ids = [int(v) for v in (obj.get("provenance") or {}).get("source_obs_ids") or []]
    if not obs_ids:
        return [html.Div("该对象没有关联的原始 RGB 关键帧（可能是人工新增对象）。", className="hint")]
    if len(obs_ids) > 4:
        picks = np.linspace(0, len(obs_ids) - 1, 4).round().astype(int)
        obs_ids = [obs_ids[index] for index in picks]
    cards: list[Any] = []
    for obs_id in obs_ids:
        image_path = session.artifacts["semantic_dir"] / "rgb" / f"{obs_id:06d}.png"
        if not image_path.exists():
            continue
        image = Image.open(image_path).convert("RGB")
        poses = session.map_data.get("camera_poses") or []
        intrinsics = session.map_data.get("camera_K") or []
        if obs_id < len(poses) and obs_id < len(intrinsics):
            try:
                image = _project_review_box(image, obj, poses[obs_id], intrinsics[obs_id])
            except Exception:
                pass
        buffer = io.BytesIO()
        image.save(buffer, format="JPEG", quality=82)
        data_uri = "data:image/jpeg;base64," + base64.b64encode(buffer.getvalue()).decode("ascii")
        cards.append(
            html.Div(
                [
                    html.Img(src=data_uri),
                    html.Span(f"关键帧 {obs_id:06d}"),
                ],
                className="evidence-card",
            )
        )
    return cards or [html.Div("关联关键帧文件不可用。", className="hint")]


def quality_cards(quality: dict[str, Any]) -> list[Any]:
    from dash import html

    capture = quality["capture"]
    objects = quality["coarse_objects"]
    timing = quality["timing_and_mesh"]
    omni = quality["omnigibson"]
    cards = [
        ("总体", quality["overall"], "warn" if quality["overall"] != "PASS" else "ok"),
        ("关键帧", str(capture["processed_keyframes"]), "ok"),
        ("语义点", f"{capture['semantic_points']:,}", "ok"),
        ("粗物体", str(objects["count"]), "warn"),
        ("nvblox", str(timing["nvblox_status"]), "ok" if timing["nvblox_status"] == "PASS" else "bad"),
        ("Omni 地面", "PASS" if omni["articulation_floor_alignment_verified"] else "FAIL", "bad" if not omni["articulation_floor_alignment_verified"] else "ok"),
    ]
    return [
        html.Div([html.Span(label), html.Strong(value)], className=f"metric-card {status}")
        for label, value, status in cards
    ]


def create_app(session: ReviewSession, args: argparse.Namespace) -> Any:
    from dash import Dash, Input, Output, State, ctx, dash_table, dcc, html, no_update

    app = Dash(
        __name__,
        assets_folder=str(ROOT / "tools" / "g1_scene_review_assets"),
        title="DREAM 粗粒度场景人工核查",
    )
    initial = session.state
    first_object = next((obj["object_id"] for obj in initial["objects"]), None)
    quality = session.quality
    warnings = quality.get("warnings") or []
    app.layout = html.Div(
        [
            dcc.Store(id="review-store", data=initial),
            html.Header(
                [
                    html.Div(
                        [
                            html.H1("DREAM 粗粒度场景人工核查"),
                            html.P(str(session.artifacts["run_dir"]), className="run-path"),
                        ]
                    ),
                    html.Div(quality_cards(quality), className="metrics"),
                ],
                className="topbar",
            ),
            html.Div(
                [
                    html.Strong("质量评估："),
                    html.Span("；".join(warnings) if warnings else "未发现阻断项"),
                ],
                className="quality-warning" if warnings else "quality-ok",
            ),
            html.Main(
                [
                    html.Section(
                        [
                            html.Div(
                                [
                                    html.Div(
                                        [
                                            html.Strong("三维点云显示"),
                                            dcc.RadioItems(
                                                id="cloud-display-mode",
                                                options=[
                                                    {"label": "离地点轻度高亮", "value": "height"},
                                                    {"label": "原始 RGB", "value": "rgb"},
                                                ],
                                                value="height",
                                                inline=True,
                                                className="cloud-mode-options",
                                            ),
                                        ],
                                        className="cloud-control-mode",
                                    ),
                                    html.Div(
                                        [
                                            html.Span("离地高亮阈值 / m"),
                                            dcc.Slider(
                                                id="above-ground-threshold",
                                                min=0.0,
                                                max=0.50,
                                                step=0.01,
                                                value=0.05,
                                                marks={
                                                    0.0: "0",
                                                    0.05: "0.05",
                                                    0.10: "0.10",
                                                    0.20: "0.20",
                                                    0.30: "0.30",
                                                    0.50: "0.50",
                                                },
                                                updatemode="mouseup",
                                                tooltip={"placement": "bottom", "always_visible": False},
                                            ),
                                        ],
                                        className="cloud-threshold-control",
                                    ),
                                    html.Div(
                                        id="height-highlight-summary",
                                        className="height-highlight-summary",
                                    ),
                                ],
                                className="cloud-controls",
                            ),
                            dcc.Tabs(
                                [
                                    dcc.Tab(
                                        label="三维点云与包围盒",
                                        children=dcc.Graph(
                                            id="cloud-graph",
                                            config={"scrollZoom": True, "displaylogo": False},
                                            className="main-graph",
                                        ),
                                    ),
                                    dcc.Tab(
                                        label="二维占据图同步",
                                        children=[
                                            dcc.Graph(
                                                id="map-graph",
                                                config={"scrollZoom": True, "displaylogo": False},
                                                className="main-graph",
                                            ),
                                            html.Div(id="map-click-info", className="hint"),
                                        ],
                                    ),
                                    dcc.Tab(
                                        label="关系图",
                                        children=dcc.Graph(
                                            id="relation-graph",
                                            config={"displaylogo": False},
                                            className="main-graph",
                                        ),
                                    ),
                                ]
                            ),
                            dash_table.DataTable(
                                id="object-table",
                                columns=[
                                    {"name": "ID", "id": "object_id"},
                                    {"name": "类别", "id": "class"},
                                    {"name": "审核", "id": "status"},
                                    {"name": "点数", "id": "points"},
                                    {"name": "置信度", "id": "confidence", "type": "numeric", "format": {"specifier": ".3f"}},
                                    {"name": "中心 xyz", "id": "center"},
                                    {"name": "尺寸 LWH", "id": "size"},
                                    {"name": "yaw°", "id": "yaw"},
                                ],
                                data=table_rows(initial),
                                page_size=10,
                                sort_action="native",
                                filter_action="native",
                                row_selectable="single",
                                selected_rows=[0] if first_object else [],
                                style_table={"overflowX": "auto"},
                                style_cell={"backgroundColor": "#151d25", "color": "#eaf0f4", "border": "1px solid #2c3a46", "fontFamily": "monospace", "fontSize": 12},
                                style_header={"backgroundColor": "#202d38", "fontWeight": "bold"},
                                style_data_conditional=[
                                    {"if": {"filter_query": '{status} = "pending"'}, "backgroundColor": "#3c3217"},
                                    {"if": {"filter_query": '{status} = "accepted"'}, "backgroundColor": "#173627"},
                                    {"if": {"filter_query": '{status} = "deleted"'}, "backgroundColor": "#3c1e24", "textDecoration": "line-through"},
                                ],
                            ),
                        ],
                        className="viewer-column",
                    ),
                    html.Aside(
                        [
                            html.H2("对象编辑"),
                            html.Label("对象"),
                            dcc.Dropdown(id="object-select", value=first_object, clearable=False),
                            html.Div(id="source-evidence", className="source-evidence"),
                            html.H3("关联 RGB 证据（彩色线为当前 3D 框投影）"),
                            html.Div(id="evidence-gallery", className="evidence-gallery"),
                            html.Label("标签"),
                            dcc.Dropdown(
                                id="class-name",
                                options=[{"label": name, "value": name} for name in ALLOWED_COARSE_CLASSES],
                                clearable=False,
                            ),
                            html.H3("中心位置 / m"),
                            html.Div(
                                [
                                    dcc.Input(id="center-x", type="number", step=0.0001),
                                    dcc.Input(id="center-y", type="number", step=0.0001),
                                    dcc.Input(id="center-z", type="number", step=0.0001),
                                ],
                                className="triple-input",
                            ),
                            html.H3("定向包围盒尺寸 L × W × H / m"),
                            html.Div(
                                [
                                    dcc.Input(id="size-x", type="number", min=0.02, step=0.0001),
                                    dcc.Input(id="size-y", type="number", min=0.02, step=0.0001),
                                    dcc.Input(id="size-z", type="number", min=0.02, step=0.0001),
                                ],
                                className="triple-input",
                            ),
                            html.Label("平面旋转 yaw / deg"),
                            dcc.Input(id="yaw-deg", type="number", step=0.001),
                            html.Div(
                                [
                                    html.Div([html.Label("父节点"), dcc.Dropdown(id="parent-id", clearable=False)]),
                                    html.Div([html.Label("关系"), dcc.Dropdown(id="relation", options=[{"label": x, "value": x} for x in ("on", "inside", "belong")], clearable=False)]),
                                ],
                                className="double-input",
                            ),
                            html.Label("审核状态"),
                            dcc.Dropdown(
                                id="review-status",
                                options=[
                                    {"label": "待核查", "value": "pending"},
                                    {"label": "已确认", "value": "accepted"},
                                    {"label": "删除", "value": "deleted"},
                                ],
                                clearable=False,
                            ),
                            html.Label("核查备注"),
                            dcc.Textarea(id="notes", placeholder="例如：自动 fridge 被误分为 cabinet；依据现场照片修正。"),
                            html.Div(
                                [
                                    html.Button("应用并确认", id="apply-button", className="primary"),
                                    html.Button("按当前框新增", id="add-button"),
                                    html.Button("删除对象", id="delete-button", className="danger"),
                                    html.Button("恢复为待核查", id="restore-button"),
                                ],
                                className="button-grid",
                            ),
                            html.Hr(),
                            html.H2("提交同步版本"),
                            html.P("必须逐个确认或删除。提交会生成新版本，不覆盖原始采集数据。", className="hint"),
                            dcc.Loading(
                                html.Button("提交关系图 / 语义图 / 二维图", id="commit-button", className="commit"),
                                type="circle",
                            ),
                            html.Pre(id="action-message", className="action-message"),
                        ],
                        className="editor-column",
                    ),
                ],
                className="workspace",
            ),
        ]
    )
    lock = threading.Lock()

    @app.callback(
        Output("cloud-graph", "figure"),
        Output("map-graph", "figure"),
        Output("relation-graph", "figure"),
        Output("object-table", "data"),
        Output("object-select", "options"),
        Output("height-highlight-summary", "children"),
        Input("review-store", "data"),
        Input("object-select", "value"),
        Input("cloud-display-mode", "value"),
        Input("above-ground-threshold", "value"),
    )
    def render_all(
        state: dict[str, Any],
        selected: str | None,
        display_mode: str,
        threshold_m: float,
    ) -> tuple[Any, Any, Any, list[dict[str, Any]], list[dict[str, str]], str]:
        options = [
            {
                "label": f"{obj['object_id']} · {obj['class_name']} · {obj['review_status']}",
                "value": obj["object_id"],
            }
            for obj in active_objects(state)
        ]
        return (
            make_3d_figure(
                session,
                state,
                selected,
                args.max_cloud_points,
                display_mode=display_mode or "height",
                above_ground_threshold_m=threshold_m,
            ),
            make_2d_figure(session, state, selected),
            make_graph_figure(state, selected),
            table_rows(state),
            options,
            height_highlight_summary(session, state, threshold_m),
        )

    @app.callback(
        Output("object-select", "value", allow_duplicate=True),
        Input("object-table", "selected_rows"),
        State("object-table", "data"),
        prevent_initial_call=True,
    )
    def select_table_row(selected_rows: list[int], rows: list[dict[str, Any]]) -> Any:
        if not selected_rows or selected_rows[0] >= len(rows):
            return no_update
        return rows[selected_rows[0]]["object_id"]

    @app.callback(
        Output("class-name", "value"),
        Output("center-x", "value"),
        Output("center-y", "value"),
        Output("center-z", "value"),
        Output("size-x", "value"),
        Output("size-y", "value"),
        Output("size-z", "value"),
        Output("yaw-deg", "value"),
        Output("parent-id", "options"),
        Output("parent-id", "value"),
        Output("relation", "value"),
        Output("review-status", "value"),
        Output("notes", "value"),
        Output("source-evidence", "children"),
        Output("evidence-gallery", "children"),
        Input("object-select", "value"),
        Input("review-store", "data"),
    )
    def populate_form(selected: str | None, state: dict[str, Any]) -> tuple[Any, ...]:
        objects = active_objects(state)
        parent_options = [{"label": "floor_0 · floor", "value": "floor_0"}] + [
            {"label": f"{obj['object_id']} · {obj['class_name']}", "value": obj["object_id"]}
            for obj in objects
            if obj["review_status"] != "deleted" and obj["object_id"] != selected
        ]
        obj = next((item for item in objects if item["object_id"] == selected), None)
        if obj is None:
            floor = float(state.get("floor_height_m") or 0.0)
            return (
                "table", 0.0, 0.0, floor + 0.4, 0.8, 0.8, 0.8, 0.0,
                parent_options, "floor_0", "on", "accepted", "", "新增对象模板",
                evidence_gallery(session, state, None),
            )
        provenance = obj.get("provenance") or {}
        evidence = (
            f"自动点数: {provenance.get('num_points', '人工新增')} · "
            f"置信度: {float(provenance.get('confidence') or 0.0):.3f} · "
            f"观测帧: {len(provenance.get('source_obs_ids') or [])} · "
            f"来源: {provenance.get('source', 'unknown')}"
        )
        return (
            obj["class_name"],
            *[round(float(v), 4) for v in obj["center"]],
            *[round(float(v), 4) for v in obj["size"]],
            round(float(obj.get("yaw_deg") or 0.0), 3),
            parent_options,
            obj.get("parent_id") or "floor_0",
            obj.get("relation") or "on",
            obj.get("review_status") or "pending",
            obj.get("notes") or "",
            evidence,
            evidence_gallery(session, state, selected),
        )

    @app.callback(
        Output("map-click-info", "children"),
        Input("map-graph", "clickData"),
    )
    def show_map_click(click_data: dict[str, Any] | None) -> str:
        if not click_data or not click_data.get("points"):
            return "点击二维图可读取 map 坐标，再填入右侧中心位置。"
        point = click_data["points"][0]
        return f"点击坐标：x={float(point.get('x', 0.0)):.3f} m，y={float(point.get('y', 0.0)):.3f} m"

    @app.callback(
        Output("review-store", "data"),
        Output("action-message", "children"),
        Input("apply-button", "n_clicks"),
        Input("add-button", "n_clicks"),
        Input("delete-button", "n_clicks"),
        Input("restore-button", "n_clicks"),
        Input("commit-button", "n_clicks"),
        State("object-select", "value"),
        State("class-name", "value"),
        State("center-x", "value"),
        State("center-y", "value"),
        State("center-z", "value"),
        State("size-x", "value"),
        State("size-y", "value"),
        State("size-z", "value"),
        State("yaw-deg", "value"),
        State("parent-id", "value"),
        State("relation", "value"),
        State("review-status", "value"),
        State("notes", "value"),
        prevent_initial_call=True,
    )
    def apply_action(
        _apply: int | None,
        _add: int | None,
        _delete: int | None,
        _restore: int | None,
        _commit: int | None,
        selected: str | None,
        class_name: str,
        cx: float,
        cy: float,
        cz: float,
        sx: float,
        sy: float,
        sz: float,
        yaw: float,
        parent: str,
        relation: str,
        status: str,
        notes: str,
    ) -> tuple[dict[str, Any], str]:
        action = ctx.triggered_id
        try:
            with lock:
                if action == "commit-button":
                    bundle = session.commit(require_all_reviewed=True)
                    return session.state, json.dumps(
                        {
                            "提交成功": bundle["revision"],
                            "对象数": bundle["active_object_count"],
                            "类别": bundle["class_counts"],
                            "输出": str(
                                session.artifacts["workspace"]
                                / "revisions"
                                / f"rev_{bundle['revision']:04d}"
                            ),
                        },
                        ensure_ascii=False,
                        indent=2,
                    )
                if action == "delete-button":
                    if not selected:
                        raise ValueError("请先选择对象")
                    state = session.set_status(selected, "deleted")
                    return state, f"已软删除 {selected}；提交前仍可恢复。"
                if action == "restore-button":
                    if not selected:
                        raise ValueError("请先选择对象")
                    state = session.set_status(selected, "pending")
                    return state, f"已恢复 {selected}，状态为待核查。"
                center, size, parsed_yaw = parse_geometry_form_values(
                    cx, cy, cz, sx, sy, sz, yaw
                )
                if action == "add-button":
                    state, object_id = session.add(
                        class_name=class_name,
                        center=center,
                        size=size,
                        yaw_deg=parsed_yaw,
                        notes=notes,
                    )
                    return state, f"已新增 {object_id}；请在下拉框中选择并复核。"
                if action == "apply-button":
                    if not selected:
                        raise ValueError("请先选择对象")
                    state = session.update(
                        selected,
                        class_name=class_name,
                        center=center,
                        size=size,
                        yaw_deg=parsed_yaw,
                        parent_id=parent or "floor_0",
                        relation=relation or "on",
                        review_status="accepted" if status == "pending" else status,
                        notes=notes,
                    )
                    return state, f"已保存并确认 {selected}。"
        except Exception as exc:
            return session.reload(), f"操作失败：{type(exc).__name__}: {exc}"
        return no_update, ""

    return app


def main() -> None:
    args = parse_args()
    session = ReviewSession(args.run_dir, reset=args.reset)
    quality = session.quality
    print(
        json.dumps(
            {
                "quality": quality["overall"],
                "class_counts": quality["coarse_objects"]["class_counts"],
                "warnings": quality["warnings"],
                "workspace": str(session.artifacts["workspace"]),
            },
            ensure_ascii=False,
            indent=2,
        ),
        flush=True,
    )
    url = f"http://{args.host}:{args.port}"
    print(f"[manual-review] open: {url}", flush=True)
    if not args.no_browser:
        threading.Timer(1.2, lambda: webbrowser.open(url)).start()
    app = create_app(session, args)
    app.run(host=args.host, port=args.port, debug=False)


if __name__ == "__main__":
    main()
