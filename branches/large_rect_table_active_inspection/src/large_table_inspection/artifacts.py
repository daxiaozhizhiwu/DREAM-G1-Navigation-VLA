"""Artifact serialization and MP4 rendering for the branch demo."""

from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path
from typing import Any, Mapping, Sequence

import cv2
import numpy as np

from .geometry import SurfaceGrid
from .mission import InspectionStep, MissionResult


def _jsonable(value: Any) -> Any:
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, (set, frozenset, tuple)):
        return [_jsonable(item) for item in value]
    if isinstance(value, list):
        return [_jsonable(item) for item in value]
    if isinstance(value, Mapping):
        return {str(key): _jsonable(item) for key, item in value.items()}
    return value


def write_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(_jsonable(value), ensure_ascii=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )


def _map_pixel(
    xy: Sequence[float],
    *,
    room_xyxy: Sequence[float],
    panel_xyxy: Sequence[int],
) -> tuple[int, int]:
    rx0, ry0, rx1, ry1 = (float(value) for value in room_xyxy)
    px0, py0, px1, py1 = (int(value) for value in panel_xyxy)
    x = px0 + (float(xy[0]) - rx0) / (rx1 - rx0) * (px1 - px0)
    y = py1 - (float(xy[1]) - ry0) / (ry1 - ry0) * (py1 - py0)
    return int(round(x)), int(round(y))


def _draw_map(
    canvas: np.ndarray,
    *,
    step: InspectionStep,
    result: MissionResult,
    config: Mapping[str, Any],
    grid: SurfaceGrid,
    robot_xy: Sequence[float],
    phase: str,
) -> None:
    panel = (22, 92, 626, 690)
    cv2.rectangle(canvas, panel[:2], panel[2:], (38, 44, 52), -1)
    room = config["room"]
    room_bounds = (
        float(room["x_limits_m"][0]),
        float(room["y_limits_m"][0]),
        float(room["x_limits_m"][1]),
        float(room["y_limits_m"][1]),
    )
    map_panel = (45, 118, 604, 654)
    cv2.rectangle(canvas, map_panel[:2], map_panel[2:], (56, 62, 70), -1)
    table = config["table"]
    center = np.asarray(table["true_center_xy_m"], dtype=np.float64)
    size = np.asarray(table["true_size_xy_m"], dtype=np.float64)
    true_bounds = (
        center[0] - size[0] / 2,
        center[1] - size[1] / 2,
        center[0] + size[0] / 2,
        center[1] + size[1] / 2,
    )
    p0 = _map_pixel(true_bounds[:2], room_xyxy=room_bounds, panel_xyxy=map_panel)
    p1 = _map_pixel(true_bounds[2:], room_xyxy=room_bounds, panel_xyxy=map_panel)
    cv2.rectangle(canvas, (p0[0], p1[1]), (p1[0], p0[1]), (92, 117, 139), -1)

    inspected = set(step.cumulative_inspected_indices)
    domain = set(step.active_table_domain_indices)
    points = grid.points
    for index in domain:
        point = _map_pixel(points[index, :2], room_xyxy=room_bounds, panel_xyxy=map_panel)
        color = (62, 212, 164) if index in inspected else (102, 110, 118)
        cv2.circle(canvas, point, 2, color, -1, cv2.LINE_AA)
    if step.refined_table_bounds_xyxy:
        bounds = step.refined_table_bounds_xyxy
        b0 = _map_pixel(bounds[:2], room_xyxy=room_bounds, panel_xyxy=map_panel)
        b1 = _map_pixel(bounds[2:], room_xyxy=room_bounds, panel_xyxy=map_panel)
        cv2.rectangle(canvas, (b0[0], b1[1]), (b1[0], b0[1]), (70, 230, 255), 2)

    graph = result.graph["nodes"]
    for node_id, node in graph.items():
        if node_id == table["table_id"] or node.get("class_name") != "coke can":
            continue
        observations = [
            value
            for value in (node.get("evidence") or {}).get("observations", [])
            if isinstance(value, Mapping)
            and str(value.get("capture_id") or "").startswith("capture_")
            and int(str(value["capture_id"]).rsplit("_", 1)[-1]) <= step.index
        ]
        if not observations:
            continue
        progressive_center = np.mean(
            np.asarray([value["center_map"] for value in observations], dtype=np.float64),
            axis=0,
        )
        point = _map_pixel(
            progressive_center[:2], room_xyxy=room_bounds, panel_xyxy=map_panel
        )
        cv2.circle(canvas, point, 7, (35, 45, 230), -1, cv2.LINE_AA)
        cv2.circle(canvas, point, 9, (235, 240, 245), 1, cv2.LINE_AA)

    path = list(step.robot_path_xy)
    for first, second in zip(path, path[1:]):
        cv2.line(
            canvas,
            _map_pixel(first, room_xyxy=room_bounds, panel_xyxy=map_panel),
            _map_pixel(second, room_xyxy=room_bounds, panel_xyxy=map_panel),
            (80, 190, 255),
            2,
            cv2.LINE_AA,
        )
    robot = _map_pixel(robot_xy, room_xyxy=room_bounds, panel_xyxy=map_panel)
    cv2.circle(canvas, robot, 11, (70, 210, 255), -1, cv2.LINE_AA)
    cv2.circle(canvas, robot, 14, (245, 245, 245), 2, cv2.LINE_AA)
    selected = step.decision.selected
    if selected:
        target = _map_pixel(selected.aim_xy, room_xyxy=room_bounds, panel_xyxy=map_panel)
        cv2.line(canvas, robot, target, (80, 210, 255), 1, cv2.LINE_AA)
    cv2.putText(
        canvas,
        f"ACTIVE MAP / {phase}",
        (48, 112),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.50,
        (235, 240, 245),
        1,
        cv2.LINE_AA,
    )
    cv2.putText(
        canvas,
        "green=RGB-D+VLM inspected | yellow=refined table extent",
        (52, 678),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.39,
        (205, 210, 218),
        1,
        cv2.LINE_AA,
    )


def render_step_frame(
    *,
    step: InspectionStep,
    result: MissionResult,
    config: Mapping[str, Any],
    grid: SurfaceGrid,
    robot_xy: Sequence[float],
    phase: str,
) -> np.ndarray:
    canvas = np.full((720, 1280, 3), (21, 25, 31), dtype=np.uint8)
    cv2.putText(
        canvas,
        "DREAM 6m x 2m adaptive multi-view fine inspection",
        (24, 39),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.82,
        (246, 247, 249),
        2,
        cv2.LINE_AA,
    )
    selected_id = step.decision.selected.candidate_id if step.decision.selected else "none"
    cv2.putText(
        canvas,
        f"view {step.index}/{len(result.steps)} | online-selected {selected_id} | no fixed waypoint list",
        (25, 68),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.52,
        (95, 215, 255),
        1,
        cv2.LINE_AA,
    )
    _draw_map(
        canvas,
        step=step,
        result=result,
        config=config,
        grid=grid,
        robot_xy=robot_xy,
        phase=phase,
    )
    image = cv2.resize(step.observation.annotated_rgb, (640, 360), interpolation=cv2.INTER_AREA)
    canvas[92:452, 640:1280] = image
    cv2.putText(
        canvas,
        "SIMULATED G1 HEAD RGB-D (numbered metric proposals sent to VLM)",
        (650, 113),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.42,
        (245, 245, 245),
        1,
        cv2.LINE_AA,
    )
    x0, y0 = 656, 486
    lines = [
        f"state: {phase}",
        f"actual fine coverage: {100.0 * step.cumulative_fine_coverage:5.1f}% / required {100.0 * float(config['inspection']['required_fine_coverage']):.1f}%",
        f"RGB-D proposals: {len(step.observation.proposals)} | VLM: {step.vlm.backend} / {'OK' if step.vlm.ok else 'FAIL'}",
        f"persistent coke-can nodes: {step.fusion_audit['persistent_object_count']} | matched this view: {step.fusion_audit['matched_count']}",
        f"table boundary stable: {step.boundary_stable} | no-new-object streak: {step.no_new_object_streak}",
        "long-side bins: "
        + " | ".join(
            f"{side}={len(values)}" for side, values in sorted(step.long_side_evidence.items())
        ),
        "loop: SELECT -> NAVIGATE -> CAPTURE -> VLM -> FUSE -> DECIDE",
    ]
    for index, line in enumerate(lines):
        color = (85, 225, 255) if index in {0, 1} else (218, 222, 228)
        cv2.putText(
            canvas,
            line,
            (x0, y0 + 34 * index),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.51 if index < 5 else 0.41,
            color,
            1 if index != 1 else 2,
            cv2.LINE_AA,
        )
    return canvas


def _interpolate_path(path: Sequence[Sequence[float]], alpha: float) -> tuple[float, float]:
    if not path:
        return 0.0, 0.0
    if len(path) == 1:
        return float(path[0][0]), float(path[0][1])
    segments = [
        math.hypot(float(b[0]) - float(a[0]), float(b[1]) - float(a[1]))
        for a, b in zip(path, path[1:])
    ]
    total = sum(segments)
    if total <= 1.0e-9:
        return float(path[-1][0]), float(path[-1][1])
    remaining = float(np.clip(alpha, 0.0, 1.0)) * total
    for index, length in enumerate(segments):
        if remaining <= length or index == len(segments) - 1:
            local = remaining / max(length, 1.0e-9)
            a, b = path[index], path[index + 1]
            return (
                float(a[0]) + local * (float(b[0]) - float(a[0])),
                float(a[1]) + local * (float(b[1]) - float(a[1])),
            )
        remaining -= length
    return float(path[-1][0]), float(path[-1][1])


def render_demo_video(
    output_path: Path,
    *,
    result: MissionResult,
    config: Mapping[str, Any],
    grid: SurfaceGrid,
) -> tuple[np.ndarray, np.ndarray]:
    fps = max(1, int(config["demo"]["fps"]))
    nav_frames = max(1, int(round(float(config["demo"]["navigation_seconds_per_view"]) * fps)))
    capture_frames = max(1, int(round(float(config["demo"]["capture_seconds_per_view"]) * fps)))
    writer = cv2.VideoWriter(
        str(output_path), cv2.VideoWriter_fourcc(*"mp4v"), fps, (1280, 720)
    )
    if not writer.isOpened():
        raise RuntimeError("OpenCV could not create demo MP4")
    first: np.ndarray | None = None
    last: np.ndarray | None = None
    try:
        for step in result.steps:
            path = list(step.robot_path_xy)
            for frame_index in range(nav_frames):
                frame = render_step_frame(
                    step=step,
                    result=result,
                    config=config,
                    grid=grid,
                    robot_xy=_interpolate_path(path, (frame_index + 1) / nav_frames),
                    phase="NAVIGATE_TO_REPLANNED_NBV",
                )
                if first is None:
                    first = frame.copy()
                writer.write(frame)
            for frame_index in range(capture_frames):
                phases = (
                    "HOLD_AND_CAPTURE_RGBD",
                    "VLM_FINE_INSPECTION",
                    "FUSE_GRAPH_AND_REPLAN",
                )
                phase = phases[min(len(phases) - 1, 3 * frame_index // capture_frames)]
                frame = render_step_frame(
                    step=step,
                    result=result,
                    config=config,
                    grid=grid,
                    robot_xy=step.capture.robot_xyt[:2],
                    phase=phase,
                )
                writer.write(frame)
                last = frame.copy()
        if last is None:
            raise RuntimeError("mission produced no frames")
        final_frames = max(1, int(round(float(config["demo"]["final_seconds"]) * fps)))
        final = last.copy()
        passed = result.status == "PASS"
        panel_color = (18, 55, 42) if passed else (42, 28, 75)
        status_color = (80, 240, 150) if passed else (80, 105, 255)
        cv2.rectangle(final, (640, 452), (1279, 719), panel_color, -1)
        cv2.putText(final, f"MISSION {result.status}", (670, 512), cv2.FONT_HERSHEY_SIMPLEX, 1.05, status_color, 3, cv2.LINE_AA)
        cv2.putText(final, result.stop_reason, (670, 565), cv2.FONT_HERSHEY_SIMPLEX, 0.52, (230, 235, 238), 1, cv2.LINE_AA)
        cv2.putText(
            final,
            f"coverage {100.0 * result.report['result']['final_actual_fine_coverage']:.1f}% | predicted reachable ceiling {100.0 * result.report['policy']['maximum_reachable_predicted_coverage']:.1f}%",
            (670, 608),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.46,
            (230, 235, 238),
            1,
            cv2.LINE_AA,
        )
        cv2.putText(
            final,
            f"graph tracks {result.report['result']['persistent_coke_can_count']} | multiview confirmed {result.report['result']['confirmed_coke_can_count']} | reinspection {result.report['result']['needs_reinspection_coke_can_count']}",
            (670, 647),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.45,
            (230, 235, 238),
            1,
            cv2.LINE_AA,
        )
        cv2.putText(final, "Fail-closed: no truth count or predicted coverage can declare completion.", (670, 686), cv2.FONT_HERSHEY_SIMPLEX, 0.43, (95, 215, 255), 1, cv2.LINE_AA)
        for _ in range(final_frames):
            writer.write(final)
        last = final
    finally:
        writer.release()
    assert first is not None and last is not None
    return first, last


def save_mission_artifacts(
    output_dir: Path,
    *,
    result: MissionResult,
    config: Mapping[str, Any],
    grid: SurfaceGrid,
) -> dict[str, str]:
    output_dir.mkdir(parents=True, exist_ok=True)
    captures_dir = output_dir / "captures"
    captures_dir.mkdir(parents=True, exist_ok=True)
    replay: dict[str, Any] = {}
    decisions = []
    for step in result.steps:
        step_dir = captures_dir / step.capture.capture_id
        step_dir.mkdir(parents=True, exist_ok=True)
        cv2.imwrite(str(step_dir / "rgb.png"), step.capture.rgb)
        cv2.imwrite(str(step_dir / "rgb_vlm_proposals.png"), step.observation.annotated_rgb)
        depth_mm = np.clip(step.capture.depth_m * 1000.0, 0, 65535).astype(np.uint16)
        cv2.imwrite(str(step_dir / "depth_mm.png"), depth_mm)
        valid = step.capture.depth_m > 0
        normalized = np.zeros_like(step.capture.depth_m, dtype=np.uint8)
        if np.any(valid):
            normalized[valid] = np.clip(
                255.0 * step.capture.depth_m[valid] / max(0.1, float(np.max(step.capture.depth_m[valid]))),
                0,
                255,
            ).astype(np.uint8)
        cv2.imwrite(str(step_dir / "depth_color.png"), cv2.applyColorMap(normalized, cv2.COLORMAP_TURBO))
        vlm_record = {
            "capture_id": step.capture.capture_id,
            "backend": step.vlm.backend,
            "model": step.vlm.model,
            "ok": step.vlm.ok,
            "latency_sec": step.vlm.latency_sec,
            "usage": step.vlm.usage,
            "raw_response": step.vlm.raw_response,
            "error": step.vlm.error,
        }
        write_json(step_dir / "vlm_result.json", vlm_record)
        replay[step.capture.capture_id] = vlm_record
        decisions.append(result.report["steps"][step.index - 1])
    write_json(output_dir / "resolved_config.json", config)
    write_json(output_dir / "active_decision_log.json", decisions)
    write_json(output_dir / "vlm_replay.json", replay)
    write_json(output_dir / "fused_relation_graph.json", result.graph)
    write_json(output_dir / "inspection_report.json", result.report)
    video = output_dir / "large_rect_table_active_inspection_demo.mp4"
    first, final = render_demo_video(video, result=result, config=config, grid=grid)
    cv2.imwrite(str(output_dir / "first_view.png"), first)
    cv2.imwrite(str(output_dir / "final_fused_view.png"), final)
    files = [path for path in output_dir.rglob("*") if path.is_file()]
    manifest = {
        str(path.relative_to(output_dir)): {
            "size_bytes": path.stat().st_size,
            "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
        }
        for path in sorted(files)
        if path.name != "artifact_manifest.json"
    }
    write_json(output_dir / "artifact_manifest.json", manifest)
    return {
        "video": str(video),
        "report": str(output_dir / "inspection_report.json"),
        "relation_graph": str(output_dir / "fused_relation_graph.json"),
        "decision_log": str(output_dir / "active_decision_log.json"),
        "vlm_replay": str(output_dir / "vlm_replay.json"),
    }


__all__ = ["render_demo_video", "save_mission_artifacts", "write_json"]
