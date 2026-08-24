#!/usr/bin/env python3
"""Review one big-table pose and one small-table pose on the frozen 2-D map."""

from __future__ import annotations

import argparse
import base64
import hashlib
import io
import json
import math
import shutil
import sys
import threading
import webbrowser
from pathlib import Path
from typing import Any

import numpy as np
import yaml
import cv2
from PIL import Image, ImageDraw, ImageFont


ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from dream.navigation.reviewed_viewpoints import (  # noqa: E402
    DEFAULT_REQUIREMENTS,
    NAVIGATION_MAP_SCHEMA_VERSION,
    atomic_write_document,
    load_bundle,
    new_navigation_map_document,
    scene_objects_from_bundle,
    validate_document,
)
from dream.navigation.session_branch import PlanarTransform  # noqa: E402


COLORS = {"table_1": "#ff9f43", "table_2": "#4dabf7"}
CANDIDATE_COLOR = "#d946ef"
CANDIDATE_OUTLINE = "#111827"
FIELD_STYLE = {
    "width": "100%",
    "height": "38px",
    "boxSizing": "border-box",
    "backgroundColor": "#f8fafc",
    "color": "#102033",
    "fontWeight": "700",
    "fontSize": "15px",
    "border": "2px solid #64748b",
    "borderRadius": "4px",
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--bundle",
        default=str(ROOT / "configs/demo/g1_reviewed_coarse_active.json"),
    )
    parser.add_argument(
        "--output",
        default=str(ROOT / "configs/navigation/g1_reviewed_inspection_viewpoints.yaml"),
    )
    parser.add_argument(
        "--navigation-map-yaml",
        default="",
        help="Approved/session LiDAR navigation OccupancyGrid YAML. The newest real session snapshot is selected when omitted.",
    )
    parser.add_argument(
        "--navigation-map-contract",
        default="",
        help="Perception-navigation contract containing session_T_reviewed for context overlays.",
    )
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=9881)
    parser.add_argument("--robot-radius-m", type=float, default=0.30)
    parser.add_argument(
        "--require-g1map-sidecar",
        action="store_true",
        help="Require the navigation group's saved .g1map.json anchor sidecar.",
    )
    parser.add_argument("--no-browser", action="store_true")
    return parser.parse_args()


def manual_box(obj: dict[str, Any]) -> tuple[list[float], list[float], float]:
    review = ((obj.get("geometry_stats") or {}).get("manual_review") or {})
    center = review.get("center") or obj.get("center")
    size = review.get("size") or obj.get("bbox_extent")
    yaw = math.radians(float(review.get("yaw_deg") or 0.0))
    return [float(center[0]), float(center[1])], [float(size[0]), float(size[1])], yaw


def box_corners(
    obj: dict[str, Any],
    navigation_from_reviewed: PlanarTransform | None = None,
) -> np.ndarray:
    center, size, yaw = manual_box(obj)
    local = np.asarray(
        [
            [-size[0] / 2, -size[1] / 2],
            [size[0] / 2, -size[1] / 2],
            [size[0] / 2, size[1] / 2],
            [-size[0] / 2, size[1] / 2],
        ],
        dtype=float,
    )
    rotation = np.asarray(
        [[math.cos(yaw), -math.sin(yaw)], [math.sin(yaw), math.cos(yaw)]]
    )
    corners = local @ rotation.T + np.asarray(center)
    if navigation_from_reviewed is not None:
        corners = np.asarray(
            [navigation_from_reviewed.point(point) for point in corners], dtype=float
        )
    return corners


def object_center(
    obj: dict[str, Any],
    navigation_from_reviewed: PlanarTransform | None,
) -> list[float] | None:
    if navigation_from_reviewed is None:
        return None
    center, _, _ = manual_box(obj)
    return list(navigation_from_reviewed.point(center))


def map_cell_value(
    image: np.ndarray,
    origin: list[float],
    resolution: float,
    x: float,
    y: float,
) -> int | None:
    col = int(math.floor((float(x) - origin[0]) / resolution))
    row_bottom = int(math.floor((float(y) - origin[1]) / resolution))
    row = image.shape[0] - 1 - row_bottom
    if not (0 <= row < image.shape[0] and 0 <= col < image.shape[1]):
        return None
    return int(image[row, col, 0])


def navigation_safe_free_mask(
    image: np.ndarray,
    resolution: float,
    robot_radius_m: float,
) -> np.ndarray:
    known_free = image[:, :, 0] >= 250
    clearance_cells = max(1, int(math.ceil(float(robot_radius_m) / resolution)))
    distances = cv2.distanceTransform(known_free.astype(np.uint8), cv2.DIST_L2, 5)
    return known_free & (distances >= float(clearance_cells))


def map_mask_value(
    mask: np.ndarray,
    origin: list[float],
    resolution: float,
    x: float,
    y: float,
) -> bool | None:
    col = int(math.floor((float(x) - origin[0]) / resolution))
    row_bottom = int(math.floor((float(y) - origin[1]) / resolution))
    row = mask.shape[0] - 1 - row_bottom
    if not (0 <= row < mask.shape[0] and 0 <= col < mask.shape[1]):
        return None
    return bool(mask[row, col])


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def newest_navigation_map() -> tuple[Path, Path]:
    candidates: list[tuple[float, Path, Path]] = []
    pattern = "g1_reviewed_navigation_all_*/complete_stack/session_navigation_branch/session_navigation_map.yaml"
    for yaml_path in (ROOT / "debug").glob(pattern):
        map_json = yaml_path.with_suffix(".json")
        contract = yaml_path.parent / "perception_navigation_contract.json"
        if not map_json.is_file() or not contract.is_file():
            continue
        try:
            metadata = json.loads(map_json.read_text(encoding="utf-8"))
            source_metadata_path = Path(
                str(((metadata.get("source") or {}).get("metadata") or ""))
            ).expanduser()
            source_metadata = (
                json.loads(source_metadata_path.read_text(encoding="utf-8"))
                if source_metadata_path.is_file()
                else {}
            )
        except (OSError, json.JSONDecodeError, TypeError):
            continue
        if source_metadata.get("synthetic") is True:
            continue
        candidates.append((yaml_path.stat().st_mtime, yaml_path.resolve(), contract.resolve()))
    if not candidates:
        raise FileNotFoundError(
            "没有找到真实导航 LiDAR 地图快照；请先运行导航终端 1/2 或显式设置 "
            "G1_VIEWPOINT_NAVIGATION_MAP_YAML"
        )
    _, yaml_path, contract_path = max(candidates, key=lambda item: item[0])
    return yaml_path, contract_path


def resolve_navigation_sources(args: argparse.Namespace) -> tuple[Path, Path]:
    if args.navigation_map_yaml:
        yaml_path = Path(args.navigation_map_yaml).expanduser().resolve()
        contract_path = (
            Path(args.navigation_map_contract).expanduser().resolve()
            if args.navigation_map_contract
            else yaml_path.parent / "perception_navigation_contract.json"
        )
        return yaml_path, contract_path
    return newest_navigation_map()


def load_navigation_map(
    yaml_path: Path,
    contract_path: Path,
) -> tuple[
    np.ndarray,
    list[float],
    float,
    dict[str, Any],
    PlanarTransform | None,
    dict[str, Any],
]:
    if not yaml_path.is_file():
        raise FileNotFoundError(yaml_path)
    metadata = yaml.safe_load(yaml_path.read_text(encoding="utf-8")) or {}
    image_path = (yaml_path.parent / str(metadata["image"])).resolve()
    image = np.asarray(Image.open(image_path).convert("RGB"))
    map_json_path = yaml_path.with_suffix(".json")
    map_json = (
        json.loads(map_json_path.read_text(encoding="utf-8"))
        if map_json_path.is_file()
        else {}
    )
    content_sha256 = sha256_file(image_path)
    declared_sha256 = str(map_json.get("content_sha256") or "").strip()
    if declared_sha256 and declared_sha256 != content_sha256:
        raise ValueError(
            "navigation map JSON/PGM digest mismatch; refuse to review a mixed snapshot"
        )
    navigation_map = {
        "map_id": str(map_json.get("map_id") or f"sha256:{content_sha256[:12]}"),
        "content_sha256": content_sha256,
        "frame_id": str(map_json.get("frame_id") or "map"),
        "frame_semantics": str(
            map_json.get("frame_semantics")
            or "operator-approved LiDAR navigation OccupancyGrid"
        ),
        "yaml": str(yaml_path),
        "pgm": str(image_path),
        "resolution_m": float(metadata["resolution"]),
        "origin": [float(value) for value in metadata["origin"]],
        "mode": str(metadata.get("mode") or "trinary"),
        "negate": int(metadata.get("negate", 0)),
        "occupied_thresh": float(metadata.get("occupied_thresh", 0.65)),
        "free_thresh": float(metadata.get("free_thresh", 0.196)),
    }
    g1map_path = yaml_path.with_suffix(".g1map.json")
    if g1map_path.is_file():
        g1map = json.loads(g1map_path.read_text(encoding="utf-8"))
        navigation_map["g1map"] = str(g1map_path)
        navigation_map["g1map_sha256"] = sha256_file(g1map_path)
        navigation_map["g1map_format"] = str(g1map.get("format") or "")
        navigation_map["g1map_anchor_pose"] = [
            float(value) for value in (g1map.get("anchor_pose") or [])
        ]
    contract: dict[str, Any] = {}
    navigation_from_reviewed: PlanarTransform | None = None
    if contract_path.is_file():
        contract = json.loads(contract_path.read_text(encoding="utf-8"))
        matrix = contract.get("session_T_reviewed")
        if (
            matrix is None
            and contract.get("schema_version")
            == "dream/reviewed-navigation-map-alignment/v1"
            and contract.get("reviewed_map_T_navigation_map") is not None
        ):
            reviewed_from_navigation = np.asarray(
                contract["reviewed_map_T_navigation_map"], dtype=np.float64
            ).reshape(4, 4)
            matrix = np.linalg.inv(reviewed_from_navigation).tolist()
        if matrix is not None:
            navigation_from_reviewed = PlanarTransform.from_matrix(matrix)
    return (
        image,
        [float(v) for v in metadata["origin"][:2]],
        float(metadata["resolution"]),
        navigation_map,
        navigation_from_reviewed,
        contract,
    )


def load_initial(
    bundle_path: Path,
    output_path: Path,
    navigation_map: dict[str, Any],
    navigation_from_reviewed: PlanarTransform | None,
    robot_radius_m: float,
) -> tuple[dict[str, Any], str]:
    initial = new_navigation_map_document(
        bundle_path,
        navigation_map=navigation_map,
        requirements=DEFAULT_REQUIREMENTS,
    )
    initial["navigation_map"]["robot_radius_m"] = float(robot_radius_m)
    migration = "尚无已保存点位，请直接在 LiDAR 导航图上标注。"
    if output_path.is_file():
        existing = yaml.safe_load(output_path.read_text(encoding="utf-8")) or {}
        if isinstance(existing, dict):
            if existing.get("schema_version") == NAVIGATION_MAP_SCHEMA_VERSION:
                existing_map = existing.get("navigation_map") or {}
                if existing_map.get("content_sha256") == navigation_map["content_sha256"]:
                    initial["viewpoints"] = existing.get("viewpoints") or initial["viewpoints"]
                    initial["operator_reviewed"] = bool(existing.get("operator_reviewed"))
                    initial["created_at"] = existing.get("created_at") or initial["created_at"]
                    migration = "已载入与当前 LiDAR 导航图哈希一致的 1+1 点位。"
                else:
                    migration = "旧点位绑定的是另一张导航图，已禁止迁移；请在当前图重新标注。"
            elif (
                existing.get("schema_version")
                == "dream/reviewed-inspection-viewpoints/v1"
                and navigation_from_reviewed is not None
            ):
                migrated: dict[str, list[dict[str, Any]]] = {
                    key: [] for key in DEFAULT_REQUIREMENTS
                }
                for object_id in DEFAULT_REQUIREMENTS:
                    for index, item in enumerate(
                        (existing.get("viewpoints") or {}).get(object_id) or [],
                        start=1,
                    ):
                        goal = navigation_from_reviewed.xyt(item["reviewed_goal_xyt"])
                        migrated[object_id].append(
                            {
                                "viewpoint_id": f"{object_id}::navigation_fixed_{index:02d}",
                                "navigation_goal_xyt": goal,
                                "yaw_deg": math.degrees(goal[2]),
                                "fixed_orientation": True,
                                "source": "legacy_semantic_map_pose_projected_for_operator_recheck",
                            }
                        )
                initial["viewpoints"] = migrated
                initial["operator_reviewed"] = False
                migration = (
                    "已把旧语义图点位投影到当前 LiDAR 图，仅供定位参考；"
                    "必须逐点复核/替换并重新提交。"
                )
    return initial, migration


def native_map_bounds(
    image: np.ndarray,
    origin: list[float],
    resolution: float,
    objects: dict[str, dict[str, Any]],
    navigation_from_reviewed: PlanarTransform | None = None,
    *,
    margin_m: float = 1.50,
) -> tuple[float, float, float, float]:
    """Return a compact reviewed-map viewport covering evidence and tables."""

    rows, cols = np.where(np.any(image != np.asarray([205, 205, 205]), axis=2))
    if rows.size:
        evidence_x = origin[0] + (cols.astype(float) + 0.5) * resolution
        evidence_y = origin[1] + (
            image.shape[0] - 1 - rows.astype(float) + 0.5
        ) * resolution
        xs = evidence_x.tolist()
        ys = evidence_y.tolist()
    else:
        xs, ys = [], []
    if navigation_from_reviewed is not None:
        for obj in objects.values():
            corners = box_corners(obj, navigation_from_reviewed)
            xs.extend(float(value) for value in corners[:, 0])
            ys.extend(float(value) for value in corners[:, 1])
    if not xs or not ys:
        return (
            float(origin[0]),
            float(origin[0] + image.shape[1] * resolution),
            float(origin[1]),
            float(origin[1] + image.shape[0] * resolution),
        )
    map_x_max = origin[0] + image.shape[1] * resolution
    map_y_max = origin[1] + image.shape[0] * resolution
    return (
        max(origin[0], min(xs) - margin_m),
        min(map_x_max, max(xs) + margin_m),
        max(origin[1], min(ys) - margin_m),
        min(map_y_max, max(ys) + margin_m),
    )


def render_native_map(
    image: np.ndarray,
    origin: list[float],
    resolution: float,
    bounds: tuple[float, float, float, float],
    objects: dict[str, dict[str, Any]],
    document: dict[str, Any],
    selected: str,
    candidate_x: Any,
    candidate_y: Any,
    candidate_yaw_deg: Any,
    navigation_from_reviewed: PlanarTransform | None,
    safe_free: np.ndarray,
) -> str:
    """Render the exact LiDAR mission map as a directly clickable PNG."""

    x_min, x_max, y_min, y_max = bounds
    # ROS map PGM row zero is maximum world y.  The field UI convention uses
    # increasing navigation-map y downward, so flip exactly once and keep the
    # browser click bridge on that same convention.
    display = np.flipud(image).copy()
    display_safe = np.flipud(safe_free)
    # Pale mint is display-only and marks cells where the robot center clears
    # the configured inflation radius.  The underlying map remains immutable.
    display[display_safe] = np.asarray([218, 255, 230], dtype=np.uint8)
    col0 = max(0, int(math.floor((x_min - origin[0]) / resolution)))
    col1 = min(image.shape[1], int(math.ceil((x_max - origin[0]) / resolution)))
    row0 = max(0, int(math.floor((y_min - origin[1]) / resolution)))
    row1 = min(image.shape[0], int(math.ceil((y_max - origin[1]) / resolution)))
    cropped = Image.fromarray(display[row0:row1, col0:col1], mode="RGB")
    scale = max(2, min(4, int(math.ceil(1200 / max(1, cropped.width)))))
    canvas = cropped.resize(
        (cropped.width * scale, cropped.height * scale), Image.Resampling.NEAREST
    )
    draw = ImageDraw.Draw(canvas)
    font = ImageFont.load_default()

    actual_x_min = origin[0] + col0 * resolution
    actual_x_max = origin[0] + col1 * resolution
    actual_y_min = origin[1] + row0 * resolution
    actual_y_max = origin[1] + row1 * resolution

    def pixel(x: float, y: float) -> tuple[int, int]:
        return (
            int(round((x - actual_x_min) / resolution * scale)),
            int(round((y - actual_y_min) / resolution * scale)),
        )

    def arrow(
        x: float,
        y: float,
        yaw: float,
        color: str,
        label: str,
        *,
        candidate: bool = False,
    ) -> None:
        start = pixel(x, y)
        length_m = 1.25 if not candidate else 1.60
        end = pixel(x + length_m * math.cos(yaw), y + length_m * math.sin(yaw))
        outline_width = 12 if candidate else 9
        color_width = 7 if candidate else 5
        draw.line([start, end], fill=CANDIDATE_OUTLINE, width=outline_width)
        draw.line([start, end], fill=color, width=color_width)
        angle = math.atan2(end[1] - start[1], end[0] - start[0])
        head_length = 22 if candidate else 17
        for side in (-1.0, 1.0):
            point = (
                int(round(end[0] - head_length * math.cos(angle + side * 0.55))),
                int(round(end[1] - head_length * math.sin(angle + side * 0.55))),
            )
            draw.line([end, point], fill=CANDIDATE_OUTLINE, width=outline_width)
            draw.line([end, point], fill=color, width=color_width)
        radius = 13 if candidate else 10
        draw.ellipse(
            [start[0] - radius, start[1] - radius, start[0] + radius, start[1] + radius],
            fill=color,
            outline=CANDIDATE_OUTLINE,
            width=4,
        )
        text_box = draw.textbbox((0, 0), label, font=font)
        text_width = text_box[2] - text_box[0]
        text_height = text_box[3] - text_box[1]
        label_xy = (start[0] + 14, start[1] - text_height - 14)
        draw.rectangle(
            [
                label_xy[0] - 4,
                label_xy[1] - 3,
                label_xy[0] + text_width + 4,
                label_xy[1] + text_height + 3,
            ],
            fill=CANDIDATE_OUTLINE,
            outline=color,
            width=2,
        )
        draw.text(label_xy, label, fill=color, font=font)

    if navigation_from_reviewed is not None:
        for object_id, obj in objects.items():
            corners = box_corners(obj, navigation_from_reviewed)
            points = [pixel(float(x), float(y)) for x, y in corners]
            points.append(points[0])
            color = COLORS[object_id]
            draw.line(points, fill=CANDIDATE_OUTLINE, width=8)
            draw.line(points, fill=color, width=5 if object_id == selected else 3)
            center = object_center(obj, navigation_from_reviewed)
            assert center is not None
            center_px = pixel(center[0], center[1])
            label = "BIG table_1" if object_id == "table_1" else "SMALL table_2"
            draw.rectangle(
                [center_px[0] - 5, center_px[1] - 18, center_px[0] + 105, center_px[1] + 4],
                fill=CANDIDATE_OUTLINE,
                outline=color,
                width=2,
            )
            draw.text((center_px[0], center_px[1] - 15), label, fill=color, font=font)

    for object_id, items in (document.get("viewpoints") or {}).items():
        for index, item in enumerate(items, start=1):
            x, y, yaw = [float(value) for value in item["navigation_goal_xyt"]]
            arrow(x, y, yaw, COLORS.get(object_id, "#22d3ee"), f"{object_id} V{index}")
    try:
        arrow(
            float(candidate_x),
            float(candidate_y),
            math.radians(float(candidate_yaw_deg)),
            CANDIDATE_COLOR,
            "CANDIDATE",
            candidate=True,
        )
    except (TypeError, ValueError):
        pass

    buffer = io.BytesIO()
    canvas.save(buffer, format="PNG", optimize=True)
    return "data:image/png;base64," + base64.b64encode(buffer.getvalue()).decode("ascii")


def create_app(args: argparse.Namespace) -> Any:
    from dash import Dash, Input, Output, State, ctx, dcc, html, no_update

    bundle_path, bundle = load_bundle(args.bundle)
    navigation_yaml, navigation_contract_path = resolve_navigation_sources(args)
    output_path = Path(args.output).expanduser().resolve()
    objects = {
        str(item.get("object_id")): item
        for item in scene_objects_from_bundle(bundle)
        if str(item.get("object_id")) in DEFAULT_REQUIREMENTS
    }
    missing = sorted(set(DEFAULT_REQUIREMENTS) - set(objects))
    if missing:
        raise ValueError("frozen bundle is missing required tables: " + ", ".join(missing))
    (
        image,
        origin,
        resolution,
        navigation_map,
        navigation_from_reviewed,
        navigation_contract,
    ) = load_navigation_map(navigation_yaml, navigation_contract_path)
    if args.require_g1map_sidecar:
        if navigation_map.get("g1map_format") != "g1pilot-editable-map-v1":
            raise ValueError(
                "fixed-map review requires a g1pilot-editable-map-v1 .g1map.json sidecar"
            )
        anchor = navigation_map.get("g1map_anchor_pose") or []
        if len(anchor) != 3 or not all(math.isfinite(float(value)) for value in anchor):
            raise ValueError("fixed-map .g1map.json anchor_pose is invalid")
    initial, migration_status = load_initial(
        bundle_path,
        output_path,
        navigation_map,
        navigation_from_reviewed,
        args.robot_radius_m,
    )
    safe_free = navigation_safe_free_mask(
        image,
        resolution,
        args.robot_radius_m,
    )
    map_bounds = native_map_bounds(
        image,
        origin,
        resolution,
        objects,
        navigation_from_reviewed,
    )
    if (
        navigation_from_reviewed is not None
        and navigation_contract.get("schema_version")
        == "dream/reviewed-navigation-map-alignment/v1"
    ):
        if navigation_contract.get("same_session_frame_provenance_validated") is True:
            alignment_context = (
                "语义桌框仅作参考：同一次建图会话共享 map 帧，时间校正轨迹复核 "
                f"RMSE={float(navigation_contract.get('rmse_m') or 0.0):.3f} m，"
                f"最大残差={float(navigation_contract.get('maximum_residual_m') or 0.0):.3f} m；"
                "不作为点位自由区依据。"
            )
        else:
            alignment_context = (
                "语义桌框仅作参考：三地标 reviewed→navigation SE(2) 对齐 "
                f"RMSE={float(navigation_contract.get('rmse_m') or 0.0):.3f} m，"
                f"最大残差={float(navigation_contract.get('maximum_residual_m') or 0.0):.3f} m；"
                "不作为点位自由区依据。"
            )
    elif navigation_from_reviewed is not None:
        alignment_confidence = float(navigation_contract.get("confidence") or 0.0)
        alignment_context = (
            f"语义桌框仅作参考：reviewed→navigation 对齐置信度 {alignment_confidence:.3f}，"
            "不作为点位自由区依据。"
        )
    else:
        alignment_context = (
            "本快照无 reviewed→navigation 对齐；不显示语义桌框，"
            "点位仍可按 LiDAR 图人工指定。"
        )

    app = Dash(
        __name__,
        title="DREAM 固定细检位姿审核",
        assets_folder=str(ROOT / "tools" / "g1_inspection_viewpoint_review_assets"),
    )
    app.layout = html.Div(
        [
            dcc.Store(id="document", data=initial),
            dcc.Input(id="map-click-bridge", type="text", style={"display": "none"}),
            html.H1("DREAM 双桌 LiDAR 导航图固定细检位姿审核"),
            html.P("只读本地导航快照：不连接 G1，不发布任何运动指令。坐标均为该导航 OccupancyGrid 的 map 帧。"),
            html.Div(
                [
                    html.B("当前选点底图：导航实际消费的 LiDAR 占据栅格"),
                    html.Br(),
                    html.Span(f"map_id: {navigation_map['map_id']}"),
                    html.Br(),
                    html.Span(f"content sha256: {navigation_map['content_sha256']}"),
                    html.Br(),
                    html.Span(f"PGM: {navigation_map['pgm']}"),
                    html.Br(),
                    html.Span(
                        f"淡绿色=机器人中心可选安全区（LiDAR 白格按 {args.robot_radius_m:.2f} m 半径膨胀后）"
                    ),
                    html.Br(),
                    html.Span(alignment_context),
                    html.Br(),
                    html.Span(migration_status),
                ],
                style={
                    "background": "#082f49",
                    "border": "2px solid #22d3ee",
                    "padding": "10px",
                    "marginBottom": "10px",
                    "color": "#e0f2fe",
                },
            ),
            html.Div(
                [
                    html.Div(
                        [
                            html.H3(
                                "可点击 LiDAR 导航地图（黑=障碍，白=自由，灰=未知，淡绿=可选安全区）",
                                style={"margin": "0 0 8px 0"},
                            ),
                            html.Img(
                                id="native-map-image",
                                src=render_native_map(
                                    image,
                                    origin,
                                    resolution,
                                    map_bounds,
                                    objects,
                                    initial,
                                    "table_1",
                                    None,
                                    None,
                                    None,
                                    navigation_from_reviewed,
                                    safe_free,
                                ),
                                className="native-click-map",
                                **{
                                    "data-x-min": str(map_bounds[0]),
                                    "data-x-max": str(map_bounds[1]),
                                    "data-y-min": str(map_bounds[2]),
                                    "data-y-max": str(map_bounds[3]),
                                },
                            ),
                            html.Div(
                                "图像左上角为较小 y，向下为较大 y；只能在淡绿色膨胀安全区选择站位。",
                                className="native-map-caption",
                            ),
                        ],
                        style={"flex": "1", "minWidth": "0"},
                    ),
                    html.Div(
                        [
                            html.Label("细检对象"),
                            dcc.Dropdown(
                                id="object", value="table_1", clearable=False,
                                className="high-contrast-dropdown",
                                style={"color": "#102033", "fontWeight": "700"},
                                options=[
                                    {"label": "大桌 table_1（1 点）", "value": "table_1"},
                                    {"label": "小桌 table_2（1 点）", "value": "table_2"},
                                ],
                            ),
                            html.Label("观测点槽位"),
                            dcc.Dropdown(
                                id="slot", value=1, clearable=False,
                                className="high-contrast-dropdown",
                                style={"color": "#102033", "fontWeight": "700"},
                            ),
                            html.P("先选对象和槽位，再在左图淡绿色安全区点击站位。若有对齐参考，默认朝向桌子中心；仍可手工修正 yaw。"),
                            html.Div(
                                "等待点击地图……",
                                id="click-status",
                                style={
                                    "margin": "8px 0 12px 0",
                                    "padding": "9px 10px",
                                    "background": "#312e81",
                                    "color": "#f5d0fe",
                                    "border": "2px solid #d946ef",
                                    "borderRadius": "4px",
                                    "fontWeight": "700",
                                },
                            ),
                            html.Label("X / m"), dcc.Input(
                                id="x", type="number", step=0.001, style=FIELD_STYLE,
                            ),
                            html.Label("Y / m"), dcc.Input(
                                id="y", type="number", step=0.001, style=FIELD_STYLE,
                            ),
                            html.Label("固定 yaw / deg"), dcc.Input(
                                id="yaw", type="number", step=0.1, style=FIELD_STYLE,
                            ),
                            html.Button("保存/替换当前槽位", id="save", style={"marginTop": "16px"}),
                            html.Button("删除当前槽位", id="delete", style={"marginLeft": "8px"}),
                            html.Hr(),
                            html.Button("确认并提交 1+1 固定位姿合同", id="commit"),
                            html.Pre(id="message", style={"whiteSpace": "pre-wrap"}),
                            html.Pre(id="summary", style={"whiteSpace": "pre-wrap"}),
                        ],
                        style={"width": "370px", "padding": "16px", "background": "#17212b"},
                    ),
                ], style={"display": "flex", "gap": "12px"}
            ),
        ], style={"background": "#0f151c", "color": "#e9eef2", "minHeight": "100vh", "padding": "12px"}
    )

    @app.callback(
        Output("slot", "options"), Output("slot", "value"),
        Input("object", "value"), State("slot", "value"),
    )
    def slots(object_id: str, current: Any) -> tuple[list[dict[str, Any]], int]:
        count = DEFAULT_REQUIREMENTS[object_id]
        value = int(current or 1)
        return ([{"label": f"第 {index} 个观测点", "value": index} for index in range(1, count + 1)], min(value, count))

    @app.callback(
        Output("x", "value"), Output("y", "value"), Output("yaw", "value"),
        Output("click-status", "children"),
        Input("object", "value"), Input("slot", "value"),
        Input("map-click-bridge", "value"),
        State("document", "data"), prevent_initial_call=False,
    )
    def candidate(
        object_id: str,
        slot: int,
        native_click: str | None,
        document: dict[str, Any],
    ) -> tuple[Any, Any, Any, str]:
        clicked_xy: tuple[float, float] | None = None
        if ctx.triggered_id == "map-click-bridge" and native_click:
            try:
                native_payload = json.loads(native_click)
                clicked_xy = (float(native_payload["x"]), float(native_payload["y"]))
            except (json.JSONDecodeError, KeyError, TypeError, ValueError):
                return (
                    no_update,
                    no_update,
                    no_update,
                    "浏览器点击坐标解析失败，请重新点击地图。",
                )
        if clicked_xy is not None:
            x, y = clicked_xy
            cell_value = map_cell_value(image, origin, resolution, x, y)
            if cell_value is None:
                return (
                    no_update,
                    no_update,
                    no_update,
                    "该位置超出导航地图，未设置点位。",
                )
            if cell_value < 250:
                region = "灰色未知区" if 180 <= cell_value <= 230 else "黑色障碍区"
                return (
                    no_update,
                    no_update,
                    no_update,
                    f"该位置属于{region}，导航禁止通行，未设置点位；请点击白色已知自由区。",
                )
            if map_mask_value(
                safe_free, origin, resolution, x, y
            ) is not True:
                return (
                    no_update,
                    no_update,
                    no_update,
                    f"该白格距障碍/未知区不足 {args.robot_radius_m:.2f} m，"
                    "不满足导航膨胀门禁；请点击淡绿色安全区。",
                )
            center = object_center(objects[object_id], navigation_from_reviewed)
            if center is None:
                yaw = 0.0
                yaw_status = "无桌框对齐，yaw 暂置 0°，请手工填写固定朝向"
            else:
                yaw = math.degrees(math.atan2(center[1] - y, center[0] - x))
                yaw_status = f"已按参考桌框自动朝向 {object_id}"
            return (
                round(x, 4),
                round(y, 4),
                round(yaw, 2),
                f"点击成功：navigation map x={x:.3f} m，y={y:.3f} m；{yaw_status}。",
            )
        items = (document.get("viewpoints") or {}).get(object_id) or []
        index = int(slot or 1) - 1
        if 0 <= index < len(items):
            x, y, yaw = [float(v) for v in items[index]["navigation_goal_xyt"]]
            return (
                round(x, 4),
                round(y, 4),
                round(math.degrees(yaw), 2),
                f"已载入 {object_id} 第 {int(slot or 1)} 个观测点；可点击地图替换。",
            )
        return None, None, None, f"请选择 {object_id} 第 {int(slot or 1)} 个观测点的站位。"

    @app.callback(
        Output("native-map-image", "src"), Output("summary", "children"),
        Input("document", "data"), Input("object", "value"),
        Input("x", "value"), Input("y", "value"), Input("yaw", "value"),
    )
    def render(document: dict[str, Any], object_id: str, x: Any, y: Any, yaw: Any) -> tuple[Any, str]:
        counts = {key: len((document.get("viewpoints") or {}).get(key) or []) for key in DEFAULT_REQUIREMENTS}
        return render_native_map(
            image,
            origin,
            resolution,
            map_bounds,
            objects,
            document,
            object_id,
            x,
            y,
            yaw,
            navigation_from_reviewed,
            safe_free,
        ), json.dumps(
            {
                "底图类型": "LiDAR navigation OccupancyGrid",
                "map_id": navigation_map["map_id"],
                "地图哈希": navigation_map["content_sha256"],
                "机器人膨胀半径_m": args.robot_radius_m,
                "已保存": counts,
                "要求": DEFAULT_REQUIREMENTS,
                "已正式提交": bool(document.get("operator_reviewed")),
                "输出": str(output_path),
            },
            ensure_ascii=False, indent=2,
        )

    @app.callback(
        Output("document", "data"), Output("message", "children"),
        Input("save", "n_clicks"), Input("delete", "n_clicks"), Input("commit", "n_clicks"),
        State("document", "data"), State("object", "value"), State("slot", "value"),
        State("x", "value"), State("y", "value"), State("yaw", "value"),
        prevent_initial_call=True,
    )
    def act(_save: Any, _delete: Any, _commit: Any, document: dict[str, Any], object_id: str,
            slot: int, x: Any, y: Any, yaw_deg: Any) -> tuple[dict[str, Any], str]:
        try:
            if ctx.triggered_id == "save":
                pose = [float(x), float(y), math.radians(float(yaw_deg))]
                if not all(math.isfinite(v) for v in pose):
                    raise ValueError("X/Y/yaw 必须是有限数字")
                if map_mask_value(
                    safe_free, origin, resolution, pose[0], pose[1]
                ) is not True:
                    raise ValueError(
                        f"站位不在 {args.robot_radius_m:.2f} m 膨胀后的 LiDAR 已知自由安全区"
                    )
                items = list((document.get("viewpoints") or {}).get(object_id) or [])
                index = int(slot) - 1
                item = {
                    "viewpoint_id": f"{object_id}::navigation_fixed_{int(slot):02d}",
                    "navigation_goal_xyt": pose,
                    "yaw_deg": float(yaw_deg),
                    "fixed_orientation": True,
                    "source": "operator_click_on_bound_lidar_navigation_map",
                }
                while len(items) < index:
                    raise ValueError("请按槽位顺序保存，不能跳过前一个观测点")
                if len(items) == index:
                    items.append(item)
                else:
                    items[index] = item
                document.setdefault("viewpoints", {})[object_id] = items
                document["operator_reviewed"] = False
                return document, f"已保存 {item['viewpoint_id']}；全部完成后再点击正式提交。"
            if ctx.triggered_id == "delete":
                items = list((document.get("viewpoints") or {}).get(object_id) or [])
                index = int(slot) - 1
                if 0 <= index < len(items):
                    removed = items.pop(index)
                    for number, item in enumerate(items, start=1):
                        item["viewpoint_id"] = f"{object_id}::navigation_fixed_{number:02d}"
                    document.setdefault("viewpoints", {})[object_id] = items
                    document["operator_reviewed"] = False
                    return document, f"已删除 {removed['viewpoint_id']}。"
                return document, "当前槽位没有已保存观测点。"
            if ctx.triggered_id == "commit":
                candidate_document = dict(document)
                candidate_document["operator_reviewed"] = True
                errors = validate_document(candidate_document, bundle=bundle, required_counts=DEFAULT_REQUIREMENTS)
                for reviewed_object_id in DEFAULT_REQUIREMENTS:
                    for reviewed_item in (
                        candidate_document.get("viewpoints") or {}
                    ).get(reviewed_object_id) or []:
                        if reviewed_item.get("source") != (
                            "operator_click_on_bound_lidar_navigation_map"
                        ):
                            errors.append(
                                f"{reviewed_item.get('viewpoint_id')}: 仍是旧语义图投影参考，"
                                "请在淡绿色区点击并保存/替换"
                            )
                            continue
                        reviewed_pose = reviewed_item.get("navigation_goal_xyt") or []
                        if len(reviewed_pose) < 2 or map_mask_value(
                            safe_free,
                            origin,
                            resolution,
                            float(reviewed_pose[0]),
                            float(reviewed_pose[1]),
                        ) is not True:
                            errors.append(
                                f"{reviewed_item.get('viewpoint_id')}: 不在当前 LiDAR 膨胀安全区"
                            )
                if errors:
                    raise ValueError("；".join(errors))
                if output_path.is_file():
                    previous = yaml.safe_load(output_path.read_text(encoding="utf-8")) or {}
                    if previous.get("schema_version") != NAVIGATION_MAP_SCHEMA_VERSION:
                        backup = output_path.with_name(
                            output_path.stem + ".semantic-map-v1-backup" + output_path.suffix
                        )
                        if not backup.exists():
                            backup.parent.mkdir(parents=True, exist_ok=True)
                            shutil.copy2(output_path, backup)
                atomic_write_document(output_path, candidate_document)
                return candidate_document, (
                    f"提交成功：{output_path}\n"
                    f"已绑定导航地图 {navigation_map['content_sha256'][:12]}；"
                    "运行时地图哈希不一致将拒绝派发，不会自动搜索替代点。"
                )
        except Exception as exc:
            return no_update, f"操作失败：{type(exc).__name__}: {exc}"
        return no_update, ""

    return app


def main() -> None:
    args = parse_args()
    url = f"http://{args.host}:{args.port}"
    print(f"[inspection-viewpoint-review] open: {url}", flush=True)
    print(f"[inspection-viewpoint-review] output: {Path(args.output).expanduser().resolve()}", flush=True)
    try:
        navigation_yaml, _ = resolve_navigation_sources(args)
        print(f"[inspection-viewpoint-review] LiDAR navigation map: {navigation_yaml}", flush=True)
    except Exception as exc:
        print(f"[inspection-viewpoint-review] navigation map resolution failed: {exc}", flush=True)
    if not args.no_browser:
        threading.Timer(1.0, lambda: webbrowser.open(url)).start()
    create_app(args).run(host=args.host, port=args.port, debug=False)


if __name__ == "__main__":
    main()
