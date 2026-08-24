#!/usr/bin/env python3
"""Review three matching landmarks and freeze reviewed_map_T_navigation_map.

This tool is deliberately offline: it only reads the frozen semantic and
navigation maps.  It never connects to ROS or the robot and never publishes a
motion command.  A dispatch-capable alignment is written only after the
operator has selected three non-collinear pairs and pressed the explicit
commit button.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import subprocess
import sys
import threading
import webbrowser
from pathlib import Path
from typing import Any

import numpy as np
import plotly.graph_objects as go
import yaml
from dash import Dash, Input, Output, State, ctx, dcc, html, no_update
from PIL import Image


ROOT = Path(__file__).resolve().parents[1]
ALIGNMENT_TOOL = ROOT / "tools" / "create_reviewed_navigation_map_alignment.py"
LANDMARK_IDS = ("landmark_A", "landmark_B", "landmark_C")
CONTROL_SCHEMA = "dream/reviewed-navigation-control-points/v1"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--bundle",
        default=str(ROOT / "configs/demo/g1_reviewed_coarse_active.json"),
    )
    parser.add_argument(
        "--navigation-map-yaml",
        default=str(
            ROOT
            / "configs/navigation/active_fixed_map/active_map.yaml"
        ),
    )
    parser.add_argument(
        "--control-points-output",
        default=str(
            ROOT
            / "configs/navigation/"
            "g1_reviewed_navigation_alignment_control_points.json"
        ),
    )
    parser.add_argument(
        "--output",
        default=str(
            ROOT / "configs/navigation/g1_reviewed_navigation_alignment.json"
        ),
    )
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=9880)
    parser.add_argument("--no-browser", action="store_true")
    return parser.parse_args()


def atomic_json(path: Path, value: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    temporary.write_text(
        json.dumps(value, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    os.replace(temporary, path)


def resolve_artifact(bundle: dict[str, Any], name: str) -> Path:
    path = (((bundle.get("artifacts") or {}).get(name) or {}).get("path"))
    if not path:
        raise ValueError(f"reviewed bundle has no {name} artifact")
    resolved = Path(str(path)).expanduser().resolve()
    if not resolved.is_file():
        raise FileNotFoundError(resolved)
    return resolved


def load_grid(yaml_path: Path) -> dict[str, Any]:
    yaml_path = yaml_path.expanduser().resolve()
    metadata = yaml.safe_load(yaml_path.read_text(encoding="utf-8")) or {}
    image_path = (yaml_path.parent / str(metadata["image"])).resolve()
    pixels = np.asarray(Image.open(image_path).convert("L"), dtype=np.uint8)
    resolution = float(metadata["resolution"])
    origin = [float(value) for value in metadata["origin"]]
    if resolution <= 0.0 or len(origin) != 3 or abs(origin[2]) > 1.0e-6:
        raise ValueError(f"unsupported OccupancyGrid geometry: {yaml_path}")
    known = pixels != 205
    rows, columns = np.where(known)
    if rows.size == 0:
        raise ValueError(f"map has no known cells: {yaml_path}")
    margin = 10
    row0 = max(0, int(rows.min()) - margin)
    row1 = min(pixels.shape[0], int(rows.max()) + margin + 1)
    col0 = max(0, int(columns.min()) - margin)
    col1 = min(pixels.shape[1], int(columns.max()) + margin + 1)
    cropped = pixels[row0:row1, col0:col1]
    # PGM row zero is the high-y edge.  Flip only for the graph so both axes
    # are conventional metric map axes (x right, y up).
    display = np.flipud(cropped)
    x = origin[0] + (np.arange(col0, col1, dtype=float) + 0.5) * resolution
    bottom_row = pixels.shape[0] - row1
    y = origin[1] + (bottom_row + np.arange(display.shape[0]) + 0.5) * resolution
    return {
        "yaml": yaml_path,
        "image": image_path,
        "pixels": pixels,
        "display": display,
        "x": x,
        "y": y,
        "resolution": resolution,
        "origin": origin,
    }


def object_markers(scene_objects_path: Path) -> tuple[list[float], list[float], list[str]]:
    payload = json.loads(scene_objects_path.read_text(encoding="utf-8"))
    objects = payload.get("objects") if isinstance(payload, dict) else payload
    xs: list[float] = []
    ys: list[float] = []
    labels: list[str] = []
    for item in objects or []:
        if not isinstance(item, dict):
            continue
        center = item.get("center") or item.get("center_xyz_m")
        if not isinstance(center, list) or len(center) < 2:
            continue
        xs.append(float(center[0]))
        ys.append(float(center[1]))
        labels.append(
            f"{item.get('object_id') or item.get('persistent_id')}: "
            f"{item.get('class_name') or 'object'}"
        )
    return xs, ys, labels


def make_figure(
    grid: dict[str, Any],
    *,
    title: str,
    pairs: dict[str, Any],
    selected: str,
    side: str,
    candidate: dict[str, Any] | None,
    scene_markers: tuple[list[float], list[float], list[str]] | None = None,
) -> go.Figure:
    figure = go.Figure(
        go.Heatmap(
            z=grid["display"],
            x=grid["x"],
            y=grid["y"],
            zmin=0,
            zmax=255,
            colorscale=[
                [0.0, "#000000"],
                [0.79, "#000000"],
                [0.80, "#c9c9c9"],
                [0.82, "#c9c9c9"],
                [0.98, "#ffffff"],
                [1.0, "#ffffff"],
            ],
            showscale=False,
            hovertemplate="x=%{x:.3f} m<br>y=%{y:.3f} m<extra></extra>",
        )
    )
    if scene_markers is not None:
        xs, ys, labels = scene_markers
        figure.add_trace(
            go.Scatter(
                x=xs,
                y=ys,
                text=labels,
                mode="markers+text",
                textposition="top center",
                marker={"size": 8, "color": "#22d3ee", "symbol": "diamond"},
                hovertemplate="%{text}<br>x=%{x:.3f}<br>y=%{y:.3f}<extra></extra>",
                name="审核对象中心（仅辅助辨认）",
            )
        )
    colors = {"landmark_A": "#ef4444", "landmark_B": "#22c55e", "landmark_C": "#3b82f6"}
    key = f"{side}_xy"
    for identifier in LANDMARK_IDS:
        value = (pairs.get(identifier) or {}).get(key)
        if isinstance(value, list) and len(value) == 2:
            figure.add_trace(
                go.Scatter(
                    x=[value[0]], y=[value[1]], mode="markers+text",
                    text=[identifier[-1]], textposition="top center",
                    marker={"size": 14, "color": colors[identifier], "symbol": "x"},
                    name=identifier,
                )
            )
    if (
        candidate
        and candidate.get("side") == side
        and candidate.get("landmark") == selected
        and candidate.get("xy")
    ):
        value = candidate["xy"]
        figure.add_trace(
            go.Scatter(
                x=[value[0]], y=[value[1]], mode="markers+text",
                text=[f"候选 {selected[-1]}"], textposition="bottom center",
                marker={"size": 17, "color": "#facc15", "symbol": "cross"},
                name="当前候选",
            )
        )
    figure.update_layout(
        title=title,
        template="plotly_dark",
        margin={"l": 45, "r": 15, "t": 55, "b": 45},
        height=650,
        clickmode="event+select",
        uirevision=f"{side}-map",
        legend={"orientation": "h"},
    )
    figure.update_xaxes(title="x / m", constrain="domain")
    figure.update_yaxes(title="y / m", scaleanchor="x", scaleratio=1)
    return figure


def create_app(args: argparse.Namespace) -> Dash:
    bundle_path = Path(args.bundle).expanduser().resolve()
    bundle = json.loads(bundle_path.read_text(encoding="utf-8"))
    reviewed_yaml = resolve_artifact(bundle, "reviewed_nav_map_yaml")
    reviewed_grid = load_grid(reviewed_yaml)
    navigation_grid = load_grid(Path(args.navigation_map_yaml))
    scene_markers = object_markers(resolve_artifact(bundle, "scene_objects_json"))
    control_path = Path(args.control_points_output).expanduser().resolve()
    output_path = Path(args.output).expanduser().resolve()

    initial_pairs: dict[str, Any] = {identifier: {} for identifier in LANDMARK_IDS}
    if control_path.is_file():
        old = json.loads(control_path.read_text(encoding="utf-8"))
        for item in old.get("pairs") or []:
            identifier = str(item.get("id") or "")
            if identifier in initial_pairs:
                initial_pairs[identifier] = {
                    "navigation_xy": [float(value) for value in item["navigation_xy"]],
                    "reviewed_xy": [float(value) for value in item["reviewed_xy"]],
                }

    app = Dash(__name__, title="DREAM 三地标地图对齐审核")
    app.layout = html.Div(
        [
            dcc.Store(id="pairs", data=initial_pairs),
            dcc.Store(id="navigation-candidate"),
            dcc.Store(id="reviewed-candidate"),
            html.H1("固定 LiDAR 图 ↔ 审核语义图：三地标 SE(2) 对齐"),
            html.P(
                "离线审核，不连接机器人、不发布运动。请选择三个分散且不共线的固定墙角/柱角；"
                "A/B/C 的左右两次点击必须指向同一个物理位置。机器人起始位姿不参与。"
            ),
            html.Div(
                [
                    html.Div(
                        [
                            html.Label("当前地标"),
                            dcc.Dropdown(
                                id="landmark",
                                value="landmark_A",
                                clearable=False,
                                options=[
                                    {"label": f"地标 {identifier[-1]}", "value": identifier}
                                    for identifier in LANDMARK_IDS
                                ],
                                style={"color": "#111827"},
                            ),
                            html.Button("保存当前左右点为一对", id="save-pair"),
                            html.Button("清除当前地标", id="clear-pair", style={"marginLeft": "8px"}),
                            html.Button(
                                "三对均核对无误，生成正式对齐合同",
                                id="commit",
                                style={"marginLeft": "20px", "background": "#16a34a", "color": "white"},
                            ),
                            html.Pre(id="message", style={"whiteSpace": "pre-wrap"}),
                            html.Pre(id="summary", style={"whiteSpace": "pre-wrap"}),
                        ],
                        style={"padding": "12px", "background": "#17212b"},
                    )
                ]
            ),
            html.Div(
                [
                    dcc.Graph(id="navigation-map", style={"flex": "1"}),
                    dcc.Graph(id="reviewed-map", style={"flex": "1"}),
                ],
                style={"display": "flex", "gap": "10px"},
            ),
            html.P(
                "颜色：黑=占用，灰=未知，白=自由。左图是后续导航权威；右图及青色对象中心只用于识别同一物理结构。"
            ),
        ],
        style={"background": "#0f151c", "color": "#e9eef2", "minHeight": "100vh", "padding": "12px"},
    )

    @app.callback(
        Output("navigation-candidate", "data"),
        Input("navigation-map", "clickData"),
        State("landmark", "value"),
        prevent_initial_call=True,
    )
    def navigation_click(click_data: dict[str, Any] | None, selected: str) -> Any:
        if not click_data or not click_data.get("points"):
            return no_update
        point = click_data["points"][0]
        return {
            "side": "navigation",
            "landmark": selected,
            "xy": [float(point["x"]), float(point["y"])],
        }

    @app.callback(
        Output("reviewed-candidate", "data"),
        Input("reviewed-map", "clickData"),
        State("landmark", "value"),
        prevent_initial_call=True,
    )
    def reviewed_click(click_data: dict[str, Any] | None, selected: str) -> Any:
        if not click_data or not click_data.get("points"):
            return no_update
        point = click_data["points"][0]
        return {
            "side": "reviewed",
            "landmark": selected,
            "xy": [float(point["x"]), float(point["y"])],
        }

    @app.callback(
        Output("navigation-map", "figure"),
        Output("reviewed-map", "figure"),
        Output("summary", "children"),
        Input("pairs", "data"),
        Input("landmark", "value"),
        Input("navigation-candidate", "data"),
        Input("reviewed-candidate", "data"),
    )
    def render(
        pairs: dict[str, Any],
        selected: str,
        navigation_candidate: dict[str, Any] | None,
        reviewed_candidate: dict[str, Any] | None,
    ) -> tuple[go.Figure, go.Figure, str]:
        summary = {
            identifier: {
                "navigation_xy": (pairs.get(identifier) or {}).get("navigation_xy"),
                "reviewed_xy": (pairs.get(identifier) or {}).get("reviewed_xy"),
            }
            for identifier in LANDMARK_IDS
        }
        return (
            make_figure(
                navigation_grid,
                title="左：固定 LiDAR 导航图（点击地标）",
                pairs=pairs,
                selected=selected,
                side="navigation",
                candidate=navigation_candidate,
            ),
            make_figure(
                reviewed_grid,
                title="右：审核语义占据图（点击同一地标）",
                pairs=pairs,
                selected=selected,
                side="reviewed",
                candidate=reviewed_candidate,
                scene_markers=scene_markers,
            ),
            json.dumps(summary, ensure_ascii=False, indent=2),
        )

    @app.callback(
        Output("pairs", "data"),
        Output("message", "children"),
        Input("save-pair", "n_clicks"),
        Input("clear-pair", "n_clicks"),
        Input("commit", "n_clicks"),
        State("pairs", "data"),
        State("landmark", "value"),
        State("navigation-candidate", "data"),
        State("reviewed-candidate", "data"),
        prevent_initial_call=True,
    )
    def act(
        _save: Any,
        _clear: Any,
        _commit: Any,
        pairs: dict[str, Any],
        selected: str,
        navigation_candidate: dict[str, Any] | None,
        reviewed_candidate: dict[str, Any] | None,
    ) -> tuple[Any, str]:
        pairs = dict(pairs or {})
        if ctx.triggered_id == "clear-pair":
            pairs[selected] = {}
            return pairs, f"已清除地标 {selected[-1]}。"
        if ctx.triggered_id == "save-pair":
            navigation_xy = (
                (navigation_candidate or {}).get("xy")
                if (navigation_candidate or {}).get("landmark") == selected
                else None
            )
            reviewed_xy = (
                (reviewed_candidate or {}).get("xy")
                if (reviewed_candidate or {}).get("landmark") == selected
                else None
            )
            if not navigation_xy or not reviewed_xy:
                return no_update, "左右两张图都要先点击，才能保存这一对。"
            pairs[selected] = {
                "navigation_xy": [float(value) for value in navigation_xy],
                "reviewed_xy": [float(value) for value in reviewed_xy],
            }
            return pairs, f"已保存地标 {selected[-1]} 的左右对应点。"
        if ctx.triggered_id == "commit":
            missing = [identifier[-1] for identifier in LANDMARK_IDS if not (pairs.get(identifier) or {}).get("navigation_xy") or not (pairs.get(identifier) or {}).get("reviewed_xy")]
            if missing:
                return no_update, "尚未保存完整地标：" + ", ".join(missing)
            if output_path.exists():
                return no_update, f"正式对齐已存在，拒绝覆盖：{output_path}"
            control = {
                "schema_version": CONTROL_SCHEMA,
                "navigation_map_yaml": str(navigation_grid["yaml"]),
                "reviewed_bundle": str(bundle_path),
                "pairs": [
                    {
                        "id": identifier,
                        "navigation_xy": pairs[identifier]["navigation_xy"],
                        "reviewed_xy": pairs[identifier]["reviewed_xy"],
                    }
                    for identifier in LANDMARK_IDS
                ],
            }
            atomic_json(control_path, control)
            result = subprocess.run(
                [
                    sys.executable,
                    str(ALIGNMENT_TOOL),
                    "--control-points",
                    str(control_path),
                    "--output",
                    str(output_path),
                    "--operator-reviewed",
                    "--max-rmse-m",
                    "0.15",
                    "--max-residual-m",
                    "0.25",
                ],
                cwd=ROOT,
                text=True,
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                check=False,
            )
            if result.returncode != 0:
                return no_update, (
                    "对齐门禁未通过，未生成正式合同。请重新检查是否点中了同一物理地标；"
                    "不要提高阈值。\n" + result.stdout[-4000:]
                )
            output = json.loads(output_path.read_text(encoding="utf-8"))
            return pairs, (
                f"正式对齐已生成：{output_path}\n"
                f"yaw={output['yaw_deg']:.3f} deg, "
                f"translation={output['translation_xy_m']}, "
                f"RMSE={output['rmse_m']:.4f} m, "
                f"max={output['maximum_residual_m']:.4f} m。\n"
                "现在可关闭本页并启动 1+1 细检点审核。"
            )
        return no_update, ""

    return app


def main() -> None:
    args = parse_args()
    url = f"http://{args.host}:{args.port}"
    print("[alignment-review] 离线双图审核；不连接机器人、不发布运动。", flush=True)
    print(f"[alignment-review] open: {url}", flush=True)
    print(f"[alignment-review] output: {Path(args.output).expanduser().resolve()}", flush=True)
    if not args.no_browser:
        threading.Timer(1.0, lambda: webbrowser.open(url)).start()
    create_app(args).run(host=args.host, port=args.port, debug=False)


if __name__ == "__main__":
    main()
