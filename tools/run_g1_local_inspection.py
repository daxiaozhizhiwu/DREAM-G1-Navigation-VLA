#!/usr/bin/env python3
"""Run local fine-grained inspection after G1 reaches a support/container goal.

This tool is the demo glue between live global mapping and local image
recognition. It waits for an inspection target to be reached, captures the
latest RGB-D frame, runs the local detector, then attaches the retained local
objects directly to the inspected global support/container object.
"""

from __future__ import annotations

import argparse
import copy
import hashlib
import json
import math
import os
import pickle
import shutil
import socket
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np
import cv2
from PIL import Image
import yaml


ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from dream.scene_graph.instance_extractor import (  # noqa: E402
    canonical_class_name,
    estimate_horizontal_support_surface_z,
)
from dream.scene_graph.fine_graph import (  # noqa: E402
    fine_object_max_center_above_support_surface_m,
    parent_support_class_min_horizontal_margin_m,
    parent_support_horizontal_margin_m,
    sanitize_fine_scene_graph,
    validated_parent_fine_support_envelope,
)
from dream.scene_graph.taxonomy import is_support_self_alias  # noqa: E402
from dream.scene_graph.inspection_progress import (  # noqa: E402
    atomic_write_inspection_progress,
    load_inspection_progress,
    register_inspection_view,
)
from dream.scene_graph.multiview_fusion import fuse_current_capture_nodes  # noqa: E402


DEFAULT_LOCAL_DROP_CLASSES = (
    "floor,wall,ceiling,table,desk,counter,countertop,fridge,refrigerator,"
    "television,tv,monitor,cabinet,shelf,door,window,person,chair,"
    "equipment,material,electronic"
)
DEFAULT_LOCAL_KEEP_CLASSES = (
    "bottle,water bottle,can,cup,mug,pen,pencil,marker,scissors,screwdriver,"
    "plier,tool,utensil,plate,bowl,book,paper,remote,phone,cloth,towel,box,basket"
)
CONTAINER_PARENTS = {"fridge", "refrigerator", "cabinet", "drawer", "box", "basket", "bin"}
GLOBAL_SUPPORT_PARENT_CLASSES = {
    "table",
    "desk",
    "counter",
    "countertop",
    "nightstand",
    "stand",
    "shelf",
    "bed",
    "chair",
    "sofa",
    *CONTAINER_PARENTS,
}
def load_json(path: Path, default: Any | None = None) -> Any:
    if not path.exists():
        if default is not None:
            return default
        raise FileNotFoundError(path)
    return json.loads(path.read_text(encoding="utf-8"))


def write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")


def split_names(raw: str | None) -> set[str]:
    return {canonical_class_name(item) for item in str(raw or "").split(",") if canonical_class_name(item)}


def latest_jsonl_record(path: Path) -> dict[str, Any]:
    if not path.exists():
        return {}
    last = ""
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                last = line
    return json.loads(last) if last else {}


def jsonl_records(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    records: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            if not line.strip():
                continue
            try:
                item = json.loads(line)
            except json.JSONDecodeError:
                continue
            if isinstance(item, dict):
                records.append(item)
    return records


def stamp_dict_to_sec(stamp: Any) -> float | None:
    if not isinstance(stamp, dict):
        return None
    try:
        return float(stamp.get("sec", 0)) + float(stamp.get("nanosec", 0)) * 1e-9
    except (TypeError, ValueError):
        return None


def normalize_angle(angle: float) -> float:
    while angle > math.pi:
        angle -= 2.0 * math.pi
    while angle < -math.pi:
        angle += 2.0 * math.pi
    return angle


def recompute_arrival(output_dir: Path, nav_goal: dict[str, Any], distance_m: float, yaw_deg: float) -> dict[str, Any]:
    nav_map = load_json(output_dir / "nav_map_latest.json", {})
    robot_xyt = nav_map.get("robot_xyt")
    goal_xyt = nav_goal.get("goal_xyt")
    if not (isinstance(robot_xyt, list) and len(robot_xyt) >= 3 and isinstance(goal_xyt, list) and len(goal_xyt) >= 3):
        return {"known": False, "arrived": False, "reason": "robot_or_goal_pose_unknown"}
    dx = float(goal_xyt[0]) - float(robot_xyt[0])
    dy = float(goal_xyt[1]) - float(robot_xyt[1])
    dist = math.hypot(dx, dy)
    yaw_err = abs(math.degrees(normalize_angle(float(goal_xyt[2]) - float(robot_xyt[2]))))
    return {
        "known": True,
        "arrived": bool(dist <= distance_m and yaw_err <= yaw_deg),
        "distance_m": dist,
        "yaw_error_deg": yaw_err,
        "distance_threshold_m": distance_m,
        "yaw_threshold_deg": yaw_deg,
        "robot_xyt": [float(robot_xyt[0]), float(robot_xyt[1]), float(robot_xyt[2])],
        "nav_map_updated_at": nav_map.get("updated_at"),
    }


def inspection_target_id(nav_goal: dict[str, Any]) -> str:
    target = nav_goal.get("target_object") if isinstance(nav_goal.get("target_object"), dict) else {}
    return str(target.get("object_id") or "").strip()


def load_visited_ids(output_dir: Path) -> set[str]:
    path = output_dir / "inspection_visited_ids.txt"
    if not path.exists():
        return set()
    return {line.strip().lower() for line in path.read_text(encoding="utf-8").splitlines() if line.strip()}


def load_operator_continue_ids(output_dir: Path, raw_path: str) -> set[str]:
    if not str(raw_path or "").strip():
        return set()
    path = Path(raw_path).expanduser()
    if not path.is_absolute():
        path = output_dir / path
    if not path.is_file():
        return set()
    target_ids: set[str] = set()
    for line in path.read_text(encoding="utf-8").splitlines():
        try:
            item = json.loads(line)
        except json.JSONDecodeError:
            continue
        if (
            isinstance(item, dict)
            and item.get("event") == "operator_continue_to_next_navigation"
        ):
            target_id = str(item.get("target_object_id") or "").strip().lower()
            if target_id:
                target_ids.add(target_id)
    return target_ids


def wait_for_inspection_goal(
    args: argparse.Namespace,
    excluded_target_ids: set[str] | None = None,
) -> dict[str, Any]:
    timeout_sec = float(args.wait_timeout_sec)
    deadline = None if timeout_sec <= 0 else time.time() + timeout_sec
    excluded = {item.strip().lower() for item in (excluded_target_ids or set()) if item.strip()}
    required_stable_samples = (
        max(1, int(getattr(args, "arrival_confirm_samples", 3)))
        if bool(getattr(args, "wait_until_arrived", False))
        else 1
    )
    minimum_stable_sec = (
        max(
            0.0,
            float(getattr(args, "arrival_min_stable_sec", 1.0)),
        )
        if bool(getattr(args, "wait_until_arrived", False))
        else 0.0
    )
    maximum_translation_speed = max(
        0.0,
        float(getattr(args, "arrival_max_translation_speed_mps", 0.08)),
    )
    maximum_yaw_speed = max(
        0.0,
        float(getattr(args, "arrival_max_yaw_speed_degps", 8.0)),
    )
    stable_samples = 0
    stable_since: float | None = None
    previous_pose: list[float] | None = None
    previous_pose_time: float | None = None
    previous_nav_token: tuple[Any, ...] | None = None
    while True:
        output_dir = Path(args.output_dir)
        nav_map_path = output_dir / "nav_map_latest.json"
        nav_goal = load_json(
            output_dir
            / str(
                getattr(
                    args, "navigation_goal_file", "navigation_goal_latest.json"
                )
            ),
            {},
        )
        arrival = recompute_arrival(
            output_dir,
            nav_goal,
            float(args.arrival_distance_m),
            float(args.arrival_yaw_deg),
        )
        nav_goal["arrival_recomputed_by_local_inspection"] = arrival
        try:
            nav_map_mtime_ns = nav_map_path.stat().st_mtime_ns
        except OSError:
            nav_map_mtime_ns = -1
        nav_token = (
            arrival.get("nav_map_updated_at"),
            nav_map_mtime_ns,
            tuple(arrival.get("robot_xyt") or []),
        )
        target_id = inspection_target_id(nav_goal)
        retry_target_id = str(
            getattr(args, "retry_processed_target_once", "") or ""
        ).strip().lower()
        explicit_retry = bool(
            target_id and target_id.lower() == retry_target_id
        )
        target_already_processed = bool(
            target_id
            and not bool(getattr(args, "allow_processed_target", False))
            and not explicit_retry
            and (
                target_id.lower() in excluded
                or target_id.lower() in load_visited_ids(output_dir)
                or target_id.lower()
                in load_operator_continue_ids(
                    output_dir,
                    str(getattr(args, "operator_decision_file", "") or ""),
                )
            )
        )
        if nav_goal.get("mode") != "inspect_support_object":
            if not args.wait_until_arrived:
                raise RuntimeError(f"navigation_goal_latest.json is not an inspection target: {nav_goal.get('mode')}")
        elif target_already_processed:
            if not args.wait_until_arrived:
                raise RuntimeError(f"Inspection target was already processed: {target_id}")
        elif not args.require_arrived:
            target = nav_goal.get("target_object") if isinstance(nav_goal.get("target_object"), dict) else {}
            target_class = canonical_class_name(target.get("class_name") or "")
            allowed_parent_classes = split_names(args.allowed_parent_classes)
            if allowed_parent_classes and target_class not in allowed_parent_classes:
                raise RuntimeError(
                    "Inspection target class is not allowed: "
                    f"class={target_class!r}, allowed={sorted(allowed_parent_classes)}"
                )
            return nav_goal
        elif arrival.get("arrived"):
            now = time.monotonic()
            pose = arrival.get("robot_xyt")
            new_navigation_sample = nav_token != previous_nav_token
            translation_speed = 0.0
            yaw_speed = 0.0
            low_motion = True
            if (
                new_navigation_sample
                and isinstance(pose, list)
                and len(pose) >= 3
                and previous_pose is not None
                and previous_pose_time is not None
            ):
                elapsed = max(1.0e-3, now - previous_pose_time)
                translation_speed = math.hypot(
                    float(pose[0]) - float(previous_pose[0]),
                    float(pose[1]) - float(previous_pose[1]),
                ) / elapsed
                yaw_speed = abs(
                    math.degrees(
                        normalize_angle(float(pose[2]) - float(previous_pose[2]))
                    )
                ) / elapsed
                low_motion = bool(
                    translation_speed <= maximum_translation_speed
                    and yaw_speed <= maximum_yaw_speed
                )
            if new_navigation_sample:
                if low_motion:
                    stable_samples += 1
                    if stable_since is None:
                        stable_since = now
                else:
                    stable_samples = 0
                    stable_since = None
                if isinstance(pose, list) and len(pose) >= 3:
                    previous_pose = [float(value) for value in pose[:3]]
                    previous_pose_time = now
                previous_nav_token = nav_token
            stable_duration = (
                max(0.0, now - stable_since)
                if stable_since is not None
                else 0.0
            )
            stability = {
                "required_samples": required_stable_samples,
                "accepted_samples": stable_samples,
                "minimum_duration_sec": minimum_stable_sec,
                "stable_duration_sec": stable_duration,
                "translation_speed_mps": translation_speed,
                "yaw_speed_degps": yaw_speed,
                "maximum_translation_speed_mps": maximum_translation_speed,
                "maximum_yaw_speed_degps": maximum_yaw_speed,
                "new_navigation_sample": new_navigation_sample,
                "passed": bool(
                    stable_samples >= required_stable_samples
                    and stable_duration >= minimum_stable_sec
                ),
            }
            nav_goal["arrival_stability"] = stability
            if stability["passed"]:
                target = (
                    nav_goal.get("target_object")
                    if isinstance(nav_goal.get("target_object"), dict)
                    else {}
                )
                target_class = canonical_class_name(
                    target.get("class_name") or ""
                )
                allowed_parent_classes = split_names(
                    args.allowed_parent_classes
                )
                if (
                    allowed_parent_classes
                    and target_class not in allowed_parent_classes
                ):
                    raise RuntimeError(
                        "Inspection target class is not allowed: "
                        f"class={target_class!r}, "
                        f"allowed={sorted(allowed_parent_classes)}"
                    )
                return nav_goal
            print(
                "[local-inspect] arrival pose is inside tolerance; "
                f"stability={stable_samples}/{required_stable_samples}, "
                f"dwell={stable_duration:.2f}/{minimum_stable_sec:.2f}s, "
                f"speed={translation_speed:.3f}m/s, yaw={yaw_speed:.2f}deg/s",
                flush=True,
            )
        else:
            stable_samples = 0
            stable_since = None
            previous_pose = None
            previous_pose_time = None
            previous_nav_token = None
        if not args.wait_until_arrived or (deadline is not None and time.time() >= deadline):
            raise RuntimeError(f"Inspection target not reached yet: {arrival}")
        if target_already_processed:
            print(f"[local-inspect] waiting for mapper to advance past inspected target: {target_id}", flush=True)
        else:
            print(f"[local-inspect] waiting for inspection target/arrival: {arrival}", flush=True)
        time.sleep(max(0.2, float(args.wait_poll_sec)))


def find_latest_scene_graph_dir(scene_graph_root: Path) -> Path:
    candidates: list[Path] = []
    if (scene_graph_root / "scene_graph.json").exists():
        candidates.append(scene_graph_root)
    candidates.extend(path.parent for path in scene_graph_root.glob("**/scene_graph.json"))
    if not candidates:
        raise FileNotFoundError(f"No scene_graph.json found under {scene_graph_root}")
    return max(sorted(set(candidates)), key=lambda path: (path / "scene_graph.json").stat().st_mtime)


def object_records(path: Path) -> list[dict[str, Any]]:
    payload = load_json(path, {})
    if isinstance(payload, list):
        return [item for item in payload if isinstance(item, dict)]
    if isinstance(payload, dict) and isinstance(payload.get("objects"), list):
        return [item for item in payload["objects"] if isinstance(item, dict)]
    return []


def resolve_parent_id(global_graph: dict[str, Any], graph_dir: Path, nav_goal: dict[str, Any]) -> str:
    nodes = global_graph.get("nodes", {})
    target = nav_goal.get("target_object") if isinstance(nav_goal.get("target_object"), dict) else {}
    target_id = str(target.get("object_id") or "")
    target_class = canonical_class_name(target.get("class_name") or "")
    if target_id in nodes:
        return target_id
    for name in ("persistent_scene_objects.json", "scene_objects.json"):
        path = graph_dir / name
        if not path.exists():
            continue
        for obj in object_records(path):
            ids = {
                str(obj.get("persistent_id") or ""),
                str(obj.get("object_id") or ""),
                str(obj.get("latest_object_id") or ""),
            }
            latest = obj.get("latest_object")
            if isinstance(latest, dict):
                ids.add(str(latest.get("object_id") or ""))
            if target_id and target_id in ids:
                for candidate in ids:
                    if candidate in nodes:
                        return candidate
    target_center = target.get("center_xy")
    best: tuple[float, str] | None = None
    if isinstance(target_center, list) and len(target_center) >= 2:
        for node_id, node in nodes.items():
            if target_class and canonical_class_name(node.get("class_name", "")) != target_class:
                continue
            center = node.get("center")
            if not (isinstance(center, list) and len(center) >= 2):
                continue
            dist = math.hypot(float(center[0]) - float(target_center[0]), float(center[1]) - float(target_center[1]))
            if best is None or dist < best[0]:
                best = (dist, node_id)
    if best is not None:
        return best[1]
    raise RuntimeError(f"Could not resolve global parent for target object {target_id!r}")


def request_capture_burst(args: argparse.Namespace, request_id: str) -> dict[str, Any]:
    payload = {
        "command": "capture_burst",
        "request_id": request_id,
        "count": int(args.capture_burst_count),
        "interval_sec": float(args.capture_burst_interval_sec),
        "jpeg_quality": int(args.capture_burst_jpeg_quality),
        "width": int(args.capture_width),
        "height": int(args.capture_height),
    }
    with socket.create_connection(
        (args.capture_control_host, int(args.capture_control_port)),
        timeout=float(args.capture_control_timeout_sec),
    ) as sock:
        sock.sendall((json.dumps(payload) + "\n").encode("utf-8"))
        sock.shutdown(socket.SHUT_WR)
        response = sock.recv(65536)
    if not response:
        raise RuntimeError("G1 capture control returned an empty response")
    result = json.loads(response.decode("utf-8").strip())
    if not result.get("ok"):
        raise RuntimeError(f"G1 capture control rejected request: {result}")
    return result


def score_relay_frame(
    frame_dir: Path,
    min_valid_depth_ratio: float,
    min_width: int,
    min_height: int,
) -> dict[str, Any] | None:
    rgb_path = frame_dir / "rgb.png"
    depth_path = frame_dir / "depth.png"
    meta_path = frame_dir / "meta.json"
    if not (rgb_path.exists() and depth_path.exists() and meta_path.exists()):
        return None
    rgb_bgr = cv2.imread(str(rgb_path), cv2.IMREAD_COLOR)
    depth = cv2.imread(str(depth_path), cv2.IMREAD_UNCHANGED)
    if rgb_bgr is None or depth is None:
        return None
    gray = cv2.cvtColor(rgb_bgr, cv2.COLOR_BGR2GRAY)
    sharpness = float(cv2.Laplacian(gray, cv2.CV_64F).var())
    valid = np.isfinite(depth) & (depth > 50) & (depth < 8000)
    valid_depth_ratio = float(valid.mean()) if valid.size else 0.0
    brightness = float(gray.mean())
    exposure_penalty = max(0.0, 35.0 - brightness) + max(0.0, brightness - 220.0)
    depth_penalty = 500.0 if valid_depth_ratio < float(min_valid_depth_ratio) else 0.0
    resolution_ok = rgb_bgr.shape[1] >= int(min_width) and rgb_bgr.shape[0] >= int(min_height)
    resolution_penalty = 1000000.0 if not resolution_ok else 0.0
    quality_score = sharpness + valid_depth_ratio * 150.0 - exposure_penalty * 2.0 - depth_penalty - resolution_penalty
    meta = load_json(meta_path, {})
    return {
        "frame_dir": str(frame_dir),
        "seq": int(meta.get("seq", -1)),
        "request_id": str(meta.get("capture_request_id") or ""),
        "capture_mode": meta.get("capture_mode"),
        "rgb_stamp_sec": stamp_dict_to_sec(meta.get("rgb_stamp")),
        "rgb_shape": list(rgb_bgr.shape),
        "depth_shape": list(depth.shape),
        "resolution_ok": resolution_ok,
        "sharpness_laplacian_var": sharpness,
        "valid_depth_ratio": valid_depth_ratio,
        "mean_brightness": brightness,
        "quality_score": quality_score,
        "meta": meta,
    }


def wait_for_burst_candidates(
    relay_frame_root: Path,
    request_id: str,
    expected_count: int,
    timeout_sec: float,
    min_valid_depth_ratio: float,
    min_width: int,
    min_height: int,
) -> list[dict[str, Any]]:
    recent_dir = relay_frame_root / "relay_recent"
    deadline = time.time() + max(0.0, float(timeout_sec))
    candidates: list[dict[str, Any]] = []
    while time.time() <= deadline:
        candidates = []
        for frame_dir in sorted(recent_dir.glob("frame_*")):
            scored = score_relay_frame(
                frame_dir,
                min_valid_depth_ratio,
                min_width,
                min_height,
            )
            if scored is not None and scored["request_id"] == request_id:
                candidates.append(scored)
        if len(candidates) >= int(expected_count):
            break
        time.sleep(0.15)
    return candidates


def capture_minimum_resolution(args: argparse.Namespace) -> tuple[int, int]:
    """Return a quality floor independently from the requested burst size.

    A requested width/height of zero means "preserve the camera's native
    source resolution" in the G1 relay protocol.  Keeping a separate quality
    floor lets the same inspection command work on the current 640x480 USB2
    stream and a later 1280x720 USB3 stream without ever upsampling evidence.
    """

    requested_width = max(0, int(getattr(args, "capture_width", 0)))
    requested_height = max(0, int(getattr(args, "capture_height", 0)))
    minimum_width = max(
        1,
        int(
            getattr(args, "capture_min_width", 0)
            or requested_width
            or 640
        ),
    )
    minimum_height = max(
        1,
        int(
            getattr(args, "capture_min_height", 0)
            or requested_height
            or 360
        ),
    )
    return minimum_width, minimum_height


def score_rgbd_paths(
    rgb_path: Path,
    depth_path: Path,
    *,
    min_valid_depth_ratio: float,
    min_width: int,
    min_height: int,
) -> dict[str, Any] | None:
    """Return comparable local quality evidence for one registered RGB-D pair."""

    rgb_bgr = cv2.imread(str(rgb_path), cv2.IMREAD_COLOR)
    depth = cv2.imread(str(depth_path), cv2.IMREAD_UNCHANGED)
    if rgb_bgr is None or depth is None:
        return None
    gray = cv2.cvtColor(rgb_bgr, cv2.COLOR_BGR2GRAY)
    sharpness = float(cv2.Laplacian(gray, cv2.CV_64F).var())
    valid = np.isfinite(depth) & (depth > 50) & (depth < 8000)
    valid_depth_ratio = float(valid.mean()) if valid.size else 0.0
    brightness = float(gray.mean())
    exposure_quality = float(
        np.clip(1.0 - abs(brightness - 127.5) / 127.5, 0.0, 1.0)
    )
    shape_registered = bool(
        tuple(rgb_bgr.shape[:2]) == tuple(depth.shape[:2])
    )
    resolution_ok = bool(
        rgb_bgr.shape[1] >= int(min_width)
        and rgb_bgr.shape[0] >= int(min_height)
    )
    quality_normalized = float(
        0.45 * np.clip(sharpness / 300.0, 0.0, 1.0)
        + 0.35
        * np.clip(
            valid_depth_ratio / max(float(min_valid_depth_ratio) * 4.0, 0.20),
            0.0,
            1.0,
        )
        + 0.20 * exposure_quality
    )
    return {
        "rgb_shape": list(rgb_bgr.shape),
        "depth_shape": list(depth.shape),
        "rgb_depth_shape_registered": shape_registered,
        "resolution_ok": resolution_ok,
        "sharpness_laplacian_var": sharpness,
        "valid_depth_ratio": valid_depth_ratio,
        "mean_brightness": brightness,
        "exposure_quality": exposure_quality,
        "quality_normalized": quality_normalized,
    }


def target_record_ids(record: dict[str, Any]) -> set[str]:
    ids = {
        str(record.get("persistent_id") or ""),
        str(record.get("object_id") or ""),
        str(record.get("latest_object_id") or ""),
        str(record.get("node_id") or ""),
    }
    latest = record.get("latest_object")
    if isinstance(latest, dict):
        ids.update(
            {
                str(latest.get("object_id") or ""),
                str(latest.get("node_id") or ""),
            }
        )
    return {item for item in ids if item}


def resolve_target_scene_record(
    graph_dir: Path,
    nav_goal: dict[str, Any],
) -> dict[str, Any]:
    """Resolve the inspected fixture without consulting simulator ground truth."""

    target = (
        nav_goal.get("target_object")
        if isinstance(nav_goal.get("target_object"), dict)
        else {}
    )
    target_id = str(target.get("object_id") or "")
    target_class = canonical_class_name(target.get("class_name") or "")
    records: list[dict[str, Any]] = []
    for name in ("persistent_scene_objects.json", "scene_objects.json"):
        path = graph_dir / name
        if path.is_file():
            records.extend(object_records(path))
    for record in records:
        if target_id and target_id in target_record_ids(record):
            return record
    target_center = np.asarray(
        target.get("center")
        or target.get("center_xy")
        or [],
        dtype=np.float64,
    ).reshape(-1)
    best: tuple[float, dict[str, Any]] | None = None
    for record in records:
        record_class = canonical_class_name(record.get("class_name") or "")
        if target_class and record_class != target_class:
            continue
        center = np.asarray(record.get("center") or [], dtype=np.float64).reshape(-1)
        if target_center.size < 2 or center.size < 2:
            continue
        distance = float(np.linalg.norm(center[:2] - target_center[:2]))
        if best is None or distance < best[0]:
            best = (distance, record)
    return best[1] if best is not None else {}


def target_source_obs_ids(target_record: dict[str, Any]) -> list[int]:
    raw_ids = target_record.get("source_obs_ids")
    latest = target_record.get("latest_object")
    if not raw_ids and isinstance(latest, dict):
        raw_ids = latest.get("source_obs_ids")
    result: list[int] = []
    for value in raw_ids or []:
        try:
            obs_id = int(value)
        except (TypeError, ValueError):
            continue
        if obs_id >= 0 and obs_id not in result:
            result.append(obs_id)
    return result


def target_bbox_corners(target_record: dict[str, Any]) -> np.ndarray | None:
    source = target_record
    if not source.get("bbox_min") and isinstance(source.get("latest_object"), dict):
        source = source["latest_object"]
    lower = np.asarray(source.get("bbox_min") or [], dtype=np.float64)
    upper = np.asarray(source.get("bbox_max") or [], dtype=np.float64)
    if (
        lower.shape != (3,)
        or upper.shape != (3,)
        or not np.all(np.isfinite(lower))
        or not np.all(np.isfinite(upper))
        or np.any(upper <= lower)
    ):
        return None
    return np.asarray(
        [
            [x, y, z, 1.0]
            for x in (lower[0], upper[0])
            for y in (lower[1], upper[1])
            for z in (lower[2], upper[2])
        ],
        dtype=np.float64,
    )


def project_target_record(
    target_record: dict[str, Any],
    camera_pose: np.ndarray,
    intrinsics: np.ndarray,
    width: int,
    height: int,
) -> dict[str, Any] | None:
    corners = target_bbox_corners(target_record)
    if corners is None or camera_pose.shape != (4, 4) or intrinsics.shape != (3, 3):
        return None
    try:
        world_to_camera = np.linalg.inv(camera_pose.astype(np.float64))
    except np.linalg.LinAlgError:
        return None
    camera_points = (world_to_camera @ corners.T).T[:, :3]
    camera_points = camera_points[camera_points[:, 2] > 1.0e-4]
    if camera_points.size == 0:
        return None
    u = (
        intrinsics[0, 0] * camera_points[:, 0] / camera_points[:, 2]
        + intrinsics[0, 2]
    )
    v = (
        intrinsics[1, 1] * camera_points[:, 1] / camera_points[:, 2]
        + intrinsics[1, 2]
    )
    left = float(np.clip(np.min(u), 0.0, float(width)))
    right = float(np.clip(np.max(u), 0.0, float(width)))
    top = float(np.clip(np.min(v), 0.0, float(height)))
    bottom = float(np.clip(np.max(v), 0.0, float(height)))
    visible_area = max(0.0, right - left) * max(0.0, bottom - top)
    if visible_area <= 0.0:
        return None
    center_u = 0.5 * (left + right)
    center_v = 0.5 * (top + bottom)
    centrality = float(
        1.0
        - min(
            1.0,
            math.hypot(
                (center_u - width * 0.5) / max(width * 0.5, 1.0),
                (center_v - height * 0.5) / max(height * 0.5, 1.0),
            )
            / math.sqrt(2.0),
        )
    )
    area_ratio = float(visible_area / max(1.0, float(width * height)))
    relevance = float(
        0.70 * np.clip(area_ratio / 0.20, 0.0, 1.0)
        + 0.30 * centrality
    )
    return {
        "projected_bbox_xyxy": [left, top, right, bottom],
        "projected_center_uv": [center_u, center_v],
        "projected_area_ratio": area_ratio,
        "centrality": centrality,
        "target_relevance_normalized": relevance,
        "projection_source": "online_fixture_geometry_reprojected_into_candidate",
        "ground_truth_used": False,
    }


def candidate_pose_from_relay(
    candidate: dict[str, Any],
    robot_config: Path,
    max_odom_delta_sec: float,
) -> None:
    try:
        base_pose, camera_pose, source = capture_pose_from_relay_metadata(
            candidate.get("meta") or {},
            robot_config,
            max_odom_delta_sec,
        )
    except Exception as exc:
        candidate["pose_error"] = repr(exc)
        return
    candidate["_base_pose_matrix"] = base_pose
    candidate["_camera_pose_matrix"] = camera_pose
    candidate["pose_source"] = source


def matrix_from_pose_record(record: dict[str, Any]) -> np.ndarray:
    position = np.asarray(record.get("position_m"), dtype=np.float64).reshape(3)
    quaternion = np.asarray(
        record.get("quaternion_xyzw"), dtype=np.float64
    ).reshape(4)
    norm = float(np.linalg.norm(quaternion))
    if not np.isfinite(position).all() or not np.isfinite(quaternion).all() or norm <= 0.0:
        raise ValueError("invalid pose-stream position/quaternion")
    x, y, z, w = quaternion / norm
    rotation = np.asarray(
        [
            [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
            [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
            [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
        ],
        dtype=np.float64,
    )
    result = np.eye(4, dtype=np.float64)
    result[:3, :3] = rotation
    result[:3, 3] = position
    return result


def load_camera_pose_stream(path: Path) -> list[tuple[int, np.ndarray, dict[str, Any]]]:
    records: list[tuple[int, np.ndarray, dict[str, Any]]] = []
    if not path.is_file():
        return records
    for line in path.read_text(encoding="utf-8").splitlines():
        try:
            item = json.loads(line)
            stamp_ns = int(item["stamp_ns"])
            matrix = matrix_from_pose_record(item)
        except (KeyError, TypeError, ValueError, json.JSONDecodeError):
            continue
        records.append((stamp_ns, matrix, item))
    return records


def attach_candidate_camera_pose_from_stream(
    candidate: dict[str, Any],
    records: list[tuple[int, np.ndarray, dict[str, Any]]],
    maximum_delta_sec: float,
) -> None:
    if isinstance(candidate.get("_camera_pose_matrix"), np.ndarray) or not records:
        return
    meta = candidate.get("meta") or {}
    stamp = stamp_dict_to_sec(meta.get("rgb_stamp"))
    if stamp is None:
        try:
            stamp = float((meta.get("camera_info") or {}).get("stamp_sec"))
        except (TypeError, ValueError):
            return
    target_ns = int(round(float(stamp) * 1.0e9))
    pose_stamp_ns, matrix, record = min(
        records, key=lambda item: abs(item[0] - target_ns)
    )
    delta_sec = abs(pose_stamp_ns - target_ns) * 1.0e-9
    if delta_sec > float(maximum_delta_sec):
        candidate["pose_error"] = (
            f"nearest camera pose delta {delta_sec:.6f}s exceeds "
            f"{float(maximum_delta_sec):.6f}s"
        )
        return
    candidate["_camera_pose_matrix"] = matrix
    candidate["camera_pose_delta_sec"] = delta_sec
    candidate["pose_source"] = {
        "source": "candidate_timestamp_matched_full_twin_pose_stream",
        "pose_stream_stamp_ns": pose_stamp_ns,
        "rgb_stamp_ns": target_ns,
        "delta_sec": delta_sec,
        "frame_id": record.get("frame_id"),
        "child_frame_id": record.get("child_frame_id"),
    }


def finalize_evidence_candidate(
    candidate: dict[str, Any],
    *,
    target_record: dict[str, Any],
    min_valid_depth_ratio: float,
    min_target_area_ratio: float,
) -> dict[str, Any]:
    rgb_path = Path(str(candidate.get("rgb_path") or ""))
    depth_path = Path(str(candidate.get("depth_path") or ""))
    intrinsics_path = Path(str(candidate.get("intrinsics_path") or ""))
    quality = score_rgbd_paths(
        rgb_path,
        depth_path,
        min_valid_depth_ratio=min_valid_depth_ratio,
        min_width=int(candidate.get("minimum_width") or 640),
        min_height=int(candidate.get("minimum_height") or 360),
    )
    if quality is None:
        candidate.update(
            {
                "eligible_as_primary": False,
                "rejection_reasons": ["unreadable_rgb_or_depth"],
                "selection_score": -1.0,
            }
        )
        return candidate
    candidate.update(quality)
    camera_pose = candidate.get("_camera_pose_matrix")
    if camera_pose is None and candidate.get("camera_pose_path"):
        try:
            camera_pose = np.load(
                Path(str(candidate["camera_pose_path"]))
            ).astype(np.float32)
            candidate["_camera_pose_matrix"] = camera_pose
        except Exception as exc:
            candidate["pose_error"] = repr(exc)
    intrinsics: np.ndarray | None = None
    if intrinsics_path.is_file():
        try:
            intrinsics = np.load(intrinsics_path).astype(np.float32)
        except Exception as exc:
            candidate["intrinsics_error"] = repr(exc)
    projection = None
    if (
        isinstance(camera_pose, np.ndarray)
        and isinstance(intrinsics, np.ndarray)
    ):
        projection = project_target_record(
            target_record,
            camera_pose,
            intrinsics,
            int(quality["rgb_shape"][1]),
            int(quality["rgb_shape"][0]),
        )
    candidate["target_projection"] = projection
    has_geometry = bool(
        rgb_path.is_file()
        and depth_path.is_file()
        and intrinsics_path.is_file()
        and isinstance(camera_pose, np.ndarray)
        and camera_pose.shape == (4, 4)
    )
    target_visible = bool(
        projection is not None
        and float(projection.get("projected_area_ratio") or 0.0)
        >= float(min_target_area_ratio)
    )
    source_kind = str(candidate.get("source_kind") or "")
    # A freshly triggered arrival burst remains admissible when the current
    # coarse extent is too immature to project. Historical/process frames,
    # however, must visibly contain the target to become the 3D primary.
    projection_required = bool(target_bbox_corners(target_record) is not None)
    if source_kind == "arrival_burst" and projection is None:
        target_visible = True
    rejection_reasons: list[str] = []
    if not has_geometry:
        rejection_reasons.append("incomplete_rgbd_intrinsics_pose")
    if not bool(quality["rgb_depth_shape_registered"]):
        rejection_reasons.append("rgb_depth_shape_mismatch")
    if not bool(quality["resolution_ok"]):
        rejection_reasons.append("below_primary_resolution")
    if float(quality["valid_depth_ratio"]) < float(min_valid_depth_ratio):
        rejection_reasons.append("insufficient_valid_depth")
    if projection_required and not target_visible:
        rejection_reasons.append("target_not_sufficiently_visible")
    relevance = (
        float(projection.get("target_relevance_normalized") or 0.0)
        if projection is not None
        else (0.45 if source_kind == "arrival_burst" else 0.0)
    )
    temporal_freshness = float(
        np.clip(
            candidate.get(
                "temporal_freshness",
                {
                    "arrival_burst": 1.0,
                    "recent_process_frame": 0.65,
                    "semantic_source_observation": 0.20,
                }.get(source_kind, 0.0),
            ),
            0.0,
            1.0,
        )
    )
    candidate["complete_registered_geometry"] = has_geometry
    candidate["target_visible"] = target_visible
    candidate["eligible_as_primary"] = not rejection_reasons
    candidate["rejection_reasons"] = rejection_reasons
    candidate["temporal_freshness"] = temporal_freshness
    candidate["selection_score"] = float(
        0.38 * float(quality["quality_normalized"])
        + 0.37 * relevance
        + 0.25 * temporal_freshness
    )
    candidate["geometry_policy"] = (
        "candidate_owns_rgb_depth_intrinsics_and_pose; "
        "no_depth_or_pose_is_shared_across_candidates"
    )
    return candidate


def evidence_candidate_audit(candidate: dict[str, Any]) -> dict[str, Any]:
    return {
        key: value
        for key, value in candidate.items()
        if not key.startswith("_") and key != "meta"
    }


def collect_inspection_evidence_pool(
    args: argparse.Namespace,
    *,
    output_dir: Path,
    graph_dir: Path,
    nav_goal: dict[str, Any],
    burst_candidates: list[dict[str, Any]],
    request_id: str,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Collect burst, recent-process and semantic-source RGB-D candidates."""

    target_record = resolve_target_scene_record(graph_dir, nav_goal)
    robot_config = Path(args.robot_config).expanduser().resolve()
    capture_min_width, capture_min_height = capture_minimum_resolution(args)
    relay_frame_root = (
        Path(getattr(args, "relay_frame_dir", "")).expanduser().resolve()
        if str(getattr(args, "relay_frame_dir", "")).strip()
        else output_dir
    )
    camera_pose_records = load_camera_pose_stream(
        relay_frame_root.parent / "pose_tf" / "poses.jsonl"
    )
    arrival_navigation_pose: tuple[np.ndarray, np.ndarray, dict[str, Any]] | None = None
    nav_map = load_json(output_dir / "nav_map_latest.json", {})
    try:
        nav_map_age_sec = time.time() - float(nav_map["updated_wall_time"])
    except (KeyError, TypeError, ValueError):
        nav_map_age_sec = math.inf
    if 0.0 <= nav_map_age_sec <= 0.75:
        try:
            arrival_navigation_pose = capture_pose_from_xyt(
                nav_map.get("robot_xyt"),
                robot_config,
                {
                    "source": (
                        "arrival_stable_fresh_nav_map_robot_xyt_plus_"
                        "calibrated_base_to_camera"
                    ),
                    "nav_map_updated_at": nav_map.get("updated_at"),
                    "nav_map_age_sec": nav_map_age_sec,
                    "arrival_hold_required": True,
                },
            )
        except Exception:
            arrival_navigation_pose = None
    candidates: list[dict[str, Any]] = []
    for burst in burst_candidates:
        frame_dir = Path(str(burst["frame_dir"]))
        candidate = {
            **burst,
            "candidate_id": f"burst_{int(burst.get('seq', -1)):09d}",
            "source_kind": "arrival_burst",
            "rgb_path": str(frame_dir / "rgb.png"),
            "depth_path": str(frame_dir / "depth.png"),
            "intrinsics_path": str(frame_dir / "intrinsics.npy"),
            "minimum_width": capture_min_width,
            "minimum_height": capture_min_height,
            "temporal_freshness": 1.0,
            "meta": burst.get("meta") or {},
        }
        candidate_pose_from_relay(
            candidate,
            robot_config,
            float(args.capture_max_odom_delta_sec),
        )
        attach_candidate_camera_pose_from_stream(
            candidate,
            camera_pose_records,
            float(getattr(args, "capture_pose_max_delta_sec", 0.75)),
        )
        if (
            not isinstance(candidate.get("_camera_pose_matrix"), np.ndarray)
            and arrival_navigation_pose is not None
        ):
            base_pose, camera_pose, pose_source = arrival_navigation_pose
            candidate["_base_pose_matrix"] = base_pose.copy()
            candidate["_camera_pose_matrix"] = camera_pose.copy()
            candidate["pose_source"] = dict(pose_source)
        candidates.append(candidate)

    recent_limit = max(
        0,
        int(getattr(args, "evidence_recent_process_frames", 12)),
    )
    def recent_frame_mtime_ns(path: Path) -> int:
        try:
            return path.stat().st_mtime_ns
        except OSError:
            return -1

    recent_dirs = sorted(
        (relay_frame_root / "relay_recent").glob("frame_*"),
        key=recent_frame_mtime_ns,
        reverse=True,
    )
    recent_added = 0
    for frame_dir in recent_dirs:
        if recent_added >= recent_limit:
            break
        scored = score_relay_frame(
            frame_dir,
            float(args.capture_min_valid_depth_ratio),
            640,
            360,
        )
        if scored is None or scored.get("request_id") == request_id:
            continue
        candidate = {
            **scored,
            "candidate_id": f"process_{int(scored.get('seq', -1)):09d}",
            "source_kind": "recent_process_frame",
            "rgb_path": str(frame_dir / "rgb.png"),
            "depth_path": str(frame_dir / "depth.png"),
            "intrinsics_path": str(frame_dir / "intrinsics.npy"),
            "minimum_width": 640,
            "minimum_height": 360,
            "temporal_freshness": max(
                0.45,
                0.75 - 0.025 * float(recent_added),
            ),
            "meta": scored.get("meta") or {},
        }
        candidate_pose_from_relay(
            candidate,
            robot_config,
            float(args.capture_max_odom_delta_sec),
        )
        attach_candidate_camera_pose_from_stream(
            candidate,
            camera_pose_records,
            float(getattr(args, "capture_pose_max_delta_sec", 0.75)),
        )
        candidates.append(candidate)
        recent_added += 1

    source_limit = max(
        0,
        int(getattr(args, "evidence_semantic_source_frames", 12)),
    )
    for obs_id in target_source_obs_ids(target_record)[:source_limit]:
        stem = f"{obs_id:06d}"
        rgb_path = output_dir / "rgb" / f"{stem}.png"
        depth_path = output_dir / "depth" / f"{stem}.png"
        intrinsics_path = output_dir / "intrinsics" / f"{stem}.npy"
        camera_pose_path = output_dir / "camera_pose" / f"{stem}.npy"
        base_pose_path = output_dir / "base_pose" / f"{stem}.npy"
        if not (
            rgb_path.is_file()
            and depth_path.is_file()
            and intrinsics_path.is_file()
            and camera_pose_path.is_file()
        ):
            continue
        candidates.append(
            {
                "candidate_id": f"semantic_obs_{obs_id:06d}",
                "source_kind": "semantic_source_observation",
                "obs_id": obs_id,
                "rgb_path": str(rgb_path),
                "depth_path": str(depth_path),
                "intrinsics_path": str(intrinsics_path),
                "camera_pose_path": str(camera_pose_path),
                "base_pose_path": (
                    str(base_pose_path) if base_pose_path.is_file() else ""
                ),
                "minimum_width": 640,
                "minimum_height": 360,
                "temporal_freshness": 0.20,
                "pose_source": {
                    "source": "immutable_mapping_source_observation_pose",
                    "obs_id": obs_id,
                },
            }
        )

    finalized = [
        finalize_evidence_candidate(
            candidate,
            target_record=target_record,
            min_valid_depth_ratio=float(args.capture_min_valid_depth_ratio),
            min_target_area_ratio=float(
                getattr(args, "evidence_min_target_area_ratio", 0.004)
            ),
        )
        for candidate in candidates
    ]
    finalized.sort(
        key=lambda item: (
            bool(item.get("eligible_as_primary")),
            float(item.get("selection_score") or -1.0),
            int(item.get("seq") or item.get("obs_id") or -1),
        ),
        reverse=True,
    )
    target_audit = {
        "resolved": bool(target_record),
        "ids": sorted(target_record_ids(target_record)),
        "class_name": target_record.get("class_name"),
        "source_obs_ids": target_source_obs_ids(target_record),
        "bbox_min": target_record.get("bbox_min"),
        "bbox_max": target_record.get("bbox_max"),
        "ground_truth_used": False,
    }
    return finalized, target_audit


def candidate_pose_xyt(candidate: dict[str, Any]) -> list[float] | None:
    base_pose = candidate.get("_base_pose_matrix")
    if base_pose is None and candidate.get("base_pose_path"):
        try:
            base_pose = np.load(Path(str(candidate["base_pose_path"])))
        except Exception:
            return None
    if not isinstance(base_pose, np.ndarray) or base_pose.shape != (4, 4):
        return None
    return [
        float(base_pose[0, 3]),
        float(base_pose[1, 3]),
        float(math.atan2(base_pose[1, 0], base_pose[0, 0])),
    ]


def select_semantic_context_views(
    candidates: list[dict[str, Any]],
    primary: dict[str, Any],
    maximum: int,
) -> list[dict[str, Any]]:
    """Choose diverse context RGBs for VLM only, never for 3D fusion."""

    contexts: list[dict[str, Any]] = []
    accepted_poses: list[list[float]] = []
    primary_pose = candidate_pose_xyt(primary)
    for candidate in candidates:
        if candidate is primary or len(contexts) >= max(0, int(maximum)):
            continue
        projection = candidate.get("target_projection")
        rgb_path = Path(str(candidate.get("rgb_path") or ""))
        if (
            not isinstance(projection, dict)
            or not rgb_path.is_file()
            or float(projection.get("projected_area_ratio") or 0.0) <= 0.0
        ):
            continue
        pose = candidate_pose_xyt(candidate)
        if pose is not None:
            comparison_poses = [
                item for item in [primary_pose, *accepted_poses] if item is not None
            ]
            if any(
                math.hypot(pose[0] - other[0], pose[1] - other[1]) < 0.05
                and abs(
                    math.degrees(normalize_angle(pose[2] - other[2]))
                )
                < 5.0
                for other in comparison_poses
            ):
                continue
            accepted_poses.append(pose)
        fixed_base = bool(
            pose is not None
            and primary_pose is not None
            and math.hypot(
                pose[0] - primary_pose[0],
                pose[1] - primary_pose[1],
            )
            < 0.05
            and abs(
                math.degrees(normalize_angle(pose[2] - primary_pose[2]))
            )
            < 5.0
        )
        contexts.append(
            {
                "candidate_id": candidate.get("candidate_id"),
                "source_kind": candidate.get("source_kind"),
                "rgb_path": str(rgb_path),
                "projected_bbox_xyxy": projection.get(
                    "projected_bbox_xyxy"
                ),
                "projected_area_ratio": projection.get(
                    "projected_area_ratio"
                ),
                "target_relevance_normalized": projection.get(
                    "target_relevance_normalized"
                ),
                "rank_score": candidate.get("selection_score"),
                "fixed_base_position": fixed_base,
                "semantic_context_only": True,
                "geometry_fusion_allowed": False,
                "depth_backprojection_allowed": False,
                "ground_truth_used": False,
            }
        )
    return contexts


def nearest_mapping_frame(output_dir: Path, rgb_stamp_sec: float | None, wait_sec: float) -> tuple[dict[str, Any], float | None]:
    deadline = time.time() + max(0.0, float(wait_sec))
    best: dict[str, Any] = {}
    best_delta: float | None = None
    while True:
        records = jsonl_records(output_dir / "frames.jsonl")
        if rgb_stamp_sec is None:
            return (records[-1] if records else {}), None
        for record in records:
            try:
                delta = abs(float(record.get("rgb_stamp")) - float(rgb_stamp_sec))
            except (TypeError, ValueError):
                continue
            if best_delta is None or delta < best_delta:
                best = record
                best_delta = delta
        if best_delta is not None and best_delta <= 0.35:
            return best, best_delta
        if time.time() >= deadline:
            return best, best_delta
        time.sleep(0.2)


def capture_pose_from_xyt(
    robot_xyt: Any,
    robot_config: Path,
    source: dict[str, Any],
) -> tuple[np.ndarray, np.ndarray, dict[str, Any]]:
    if not (isinstance(robot_xyt, list) and len(robot_xyt) >= 3):
        raise RuntimeError("capture pose requires robot_xyt=[x,y,yaw]")
    config = yaml.safe_load(robot_config.read_text(encoding="utf-8")) or {}
    matrix = ((config.get("extrinsics") or {}).get("base_to_camera") or {}).get("matrix")
    t_base_camera = np.asarray(matrix, dtype=np.float32)
    if t_base_camera.shape != (4, 4):
        raise RuntimeError(f"robot config has no 4x4 extrinsics.base_to_camera.matrix: {robot_config}")
    x, y, yaw = float(robot_xyt[0]), float(robot_xyt[1]), float(robot_xyt[2])
    cosine, sine = math.cos(yaw), math.sin(yaw)
    base_pose = np.eye(4, dtype=np.float32)
    base_pose[:3, :3] = np.asarray(
        [[cosine, -sine, 0.0], [sine, cosine, 0.0], [0.0, 0.0, 1.0]],
        dtype=np.float32,
    )
    base_pose[:3, 3] = [x, y, 0.0]
    camera_pose = base_pose @ t_base_camera
    return base_pose, camera_pose, {
        **source,
        "robot_xyt": [x, y, yaw],
        "robot_config": str(robot_config),
    }


def capture_pose_from_navigation_state(
    output_dir: Path,
    robot_config: Path,
) -> tuple[np.ndarray, np.ndarray, dict[str, Any]]:
    nav_map = load_json(output_dir / "nav_map_latest.json", {})
    return capture_pose_from_xyt(
        nav_map.get("robot_xyt"),
        robot_config,
        {
            "source": "nav_map_robot_xyt_plus_calibrated_base_to_camera",
            "nav_map_updated_at": nav_map.get("updated_at"),
        },
    )


def capture_pose_from_relay_metadata(
    metadata: dict[str, Any],
    robot_config: Path,
    max_odom_delta_sec: float,
) -> tuple[np.ndarray, np.ndarray, dict[str, Any]]:
    delta = metadata.get("rgb_odom_delta_sec")
    if delta is None or float(delta) > float(max_odom_delta_sec):
        raise RuntimeError(
            "relay odom is missing or too far from RGB: "
            f"delta={delta!r}, max={float(max_odom_delta_sec):.3f}s"
        )
    config = yaml.safe_load(robot_config.read_text(encoding="utf-8")) or {}
    camera_matrix = (
        ((config.get("extrinsics") or {}).get("base_to_camera") or {}).get(
            "matrix"
        )
    )
    t_base_camera = np.asarray(camera_matrix, dtype=np.float32)
    if t_base_camera.shape != (4, 4):
        raise RuntimeError(
            "robot config has no 4x4 extrinsics.base_to_camera.matrix: "
            f"{robot_config}"
        )
    full_base_pose = np.asarray(
        metadata.get("base_pose_matrix"),
        dtype=np.float32,
    )
    if (
        full_base_pose.shape == (4, 4)
        and np.isfinite(full_base_pose).all()
        and np.allclose(
            full_base_pose[3],
            np.asarray([0.0, 0.0, 0.0, 1.0], dtype=np.float32),
            atol=1.0e-4,
        )
    ):
        return full_base_pose, full_base_pose @ t_base_camera, {
            "source": (
                "relay_rgb_timestamp_matched_full_6dof_odom_plus_"
                "calibrated_base_to_camera"
            ),
            "base_pose_stamp_sec": metadata.get("base_pose_stamp_sec"),
            "rgb_odom_delta_sec": float(delta),
            "base_pose_z_m": float(full_base_pose[2, 3]),
            "full_6dof_pose_preserved": True,
        }
    # Compatibility for already-recorded relay packets.  New packets always
    # carry base_pose_matrix; the legacy x/y/yaw path must not be described as
    # full metric 3D evidence because it discards odometry z/roll/pitch.
    base_pose, camera_pose, source = capture_pose_from_xyt(
        metadata.get("base_pose_xyt"),
        robot_config,
        {
            "source": (
                "relay_rgb_timestamp_matched_odom_plus_calibrated_"
                "base_to_camera"
            ),
            "base_pose_stamp_sec": metadata.get("base_pose_stamp_sec"),
            "rgb_odom_delta_sec": float(delta),
            "full_6dof_pose_preserved": False,
            "pose_limitation": "legacy_packet_missing_odom_z_roll_pitch",
        },
    )
    return base_pose, camera_pose, source


def capture_best_arrival_frame(
    args: argparse.Namespace,
    output_dir: Path,
    capture_dir: Path,
    nav_goal: dict[str, Any],
    graph_dir: Path,
) -> dict[str, Any]:
    if args.disable_forced_capture:
        return capture_latest_frame(
            output_dir,
            capture_dir,
            nav_goal,
            graph_dir,
            navigation_goal_file=str(args.navigation_goal_file),
        )

    capture_dir.mkdir(parents=True, exist_ok=True)
    if args.capture_settle_sec > 0:
        print(f"[local-inspect] arrival confirmed; waiting {args.capture_settle_sec:.2f}s for camera stability", flush=True)
        time.sleep(float(args.capture_settle_sec))
    request_id = f"inspect-{capture_dir.name}-{time.time_ns()}"
    try:
        response = request_capture_burst(args, request_id)
        print(f"[local-inspect] requested forced RGB-D burst: {response}", flush=True)
        capture_min_width, capture_min_height = capture_minimum_resolution(args)
        relay_frame_root = (
            Path(getattr(args, "relay_frame_dir", "")).expanduser().resolve()
            if str(getattr(args, "relay_frame_dir", "")).strip()
            else output_dir
        )
        candidates = wait_for_burst_candidates(
            relay_frame_root,
            request_id,
            int(args.capture_burst_count),
            float(args.capture_wait_timeout_sec),
            float(args.capture_min_valid_depth_ratio),
            capture_min_width,
            capture_min_height,
        )
        if not candidates:
            raise RuntimeError(
                f"No forced burst frames with request_id={request_id} appeared "
                f"under {relay_frame_root / 'relay_recent'}"
            )
    except Exception as exc:
        if args.require_forced_capture:
            raise
        print(f"[local-inspect] warning: forced capture unavailable, falling back to latest mapping frame: {exc!r}", flush=True)
        return capture_latest_frame(
            output_dir,
            capture_dir,
            nav_goal,
            graph_dir,
            navigation_goal_file=str(args.navigation_goal_file),
        )

    evidence_candidates, target_record_audit = collect_inspection_evidence_pool(
        args,
        output_dir=output_dir,
        graph_dir=graph_dir,
        nav_goal=nav_goal,
        burst_candidates=candidates,
        request_id=request_id,
    )
    eligible = [
        item
        for item in evidence_candidates
        if bool(item.get("eligible_as_primary"))
    ]
    if not eligible:
        write_json(
            capture_dir / "inspection_evidence_pool.json",
            {
                "schema_version": "dream/g1_inspection_evidence_pool/v1",
                "created_at": datetime.now().isoformat(timespec="seconds"),
                "request_id": request_id,
                "status": "no_eligible_primary",
                "target_record": target_record_audit,
                "primary_frame_count": 0,
                "candidates": [
                    evidence_candidate_audit(item)
                    for item in evidence_candidates
                ],
                "ground_truth_used": False,
            },
        )
        raise RuntimeError(
            "No evidence candidate has a complete registered RGB-D/K/T tuple "
            "with sufficient image quality and target visibility. See the "
            "evidence-pool audit for per-candidate rejection reasons."
        )
    selected = eligible[0]
    copied: dict[str, str] = {}
    for key, path_key, destination_name in (
        ("rgb", "rgb_path", "rgb.png"),
        ("depth", "depth_path", "depth.png"),
        ("intrinsics", "intrinsics_path", "intrinsics.npy"),
    ):
        src = Path(str(selected[path_key]))
        dst = capture_dir / destination_name
        shutil.copy2(src, dst)
        copied[key] = str(dst)

    records = jsonl_records(output_dir / "frames.jsonl")
    selected_obs_id = int(selected.get("obs_id", -1))
    frame = next(
        (
            item
            for item in records
            if int(item.get("obs_id", -1)) == selected_obs_id
        ),
        {},
    )
    pose_delta: float | None = None
    if not frame:
        frame, pose_delta = nearest_mapping_frame(
            output_dir,
            selected.get("rgb_stamp_sec"),
            0.0,
        )
    obs_id = (
        selected_obs_id
        if selected.get("source_kind") == "semantic_source_observation"
        else -1
    )
    pose_source = (
        selected.get("pose_source")
        if isinstance(selected.get("pose_source"), dict)
        else {"source": "candidate_owned_pose"}
    )
    camera_pose = selected.get("_camera_pose_matrix")
    base_pose = selected.get("_base_pose_matrix")
    if isinstance(camera_pose, np.ndarray) and camera_pose.shape == (4, 4):
        np.save(capture_dir / "camera_pose.npy", camera_pose.astype(np.float32))
        copied["camera_pose"] = str(capture_dir / "camera_pose.npy")
    elif selected.get("camera_pose_path"):
        shutil.copy2(
            Path(str(selected["camera_pose_path"])),
            capture_dir / "camera_pose.npy",
        )
        copied["camera_pose"] = str(capture_dir / "camera_pose.npy")
    if isinstance(base_pose, np.ndarray) and base_pose.shape == (4, 4):
        np.save(capture_dir / "base_pose.npy", base_pose.astype(np.float32))
        copied["base_pose"] = str(capture_dir / "base_pose.npy")
    elif selected.get("base_pose_path"):
        base_pose_path = Path(str(selected["base_pose_path"]))
        if base_pose_path.is_file():
            shutil.copy2(base_pose_path, capture_dir / "base_pose.npy")
            copied["base_pose"] = str(capture_dir / "base_pose.npy")
    if "camera_pose" not in copied and args.require_capture_pose:
        raise RuntimeError(
            "Selected evidence primary has no candidate-owned camera pose; "
            "cross-frame pose substitution is forbidden."
        )

    semantic_contexts = select_semantic_context_views(
        evidence_candidates,
        selected,
        int(getattr(args, "evidence_vlm_context_frames", 2)),
    )

    for name in {
        "navigation_goal_latest.json",
        str(args.navigation_goal_file),
        "inspection_goal_queue_latest.json",
        "session_navigation_queue_latest.json",
        "nav_map_latest.json",
    }:
        src = output_dir / name
        if src.exists():
            shutil.copy2(src, capture_dir / name)
    replay_report_path = output_dir / "simulation_inspection_replay.json"
    replay_report: dict[str, Any] = {}
    if replay_report_path.is_file():
        try:
            replay_report = load_json(replay_report_path)
            shutil.copy2(
                replay_report_path,
                capture_dir / "simulation_inspection_replay.json",
            )
        except (OSError, ValueError, json.JSONDecodeError):
            replay_report = {}
    legacy_fixed_contexts = [
        item
        for item in (replay_report.get("camera_sweep_contexts") or [])
        if isinstance(item, dict)
    ]
    context_views = (
        semantic_contexts + legacy_fixed_contexts
    )[: max(0, int(getattr(args, "evidence_vlm_context_frames", 2)))]
    evidence_pool_report = {
        "schema_version": "dream/g1_inspection_evidence_pool/v1",
        "created_at": datetime.now().isoformat(timespec="seconds"),
        "request_id": request_id,
        "status": "primary_selected",
        "target_record": target_record_audit,
        "selection_policy": {
            "primary_frame_count": 1,
            "primary_requirements": (
                "registered RGB/depth, intrinsics K, candidate-owned camera "
                "pose T, valid depth, target visibility when projectable"
            ),
            "ranking": (
                "image/depth quality + online-target projection relevance + "
                "temporal freshness"
            ),
            "auxiliary_policy": (
                "VLM semantic/parent cross-check only; auxiliary RGB, depth, "
                "intrinsics and pose are never fused with the primary frame"
            ),
            "ground_truth_used": False,
        },
        "selected_primary_candidate_id": selected.get("candidate_id"),
        "selected_primary_source_kind": selected.get("source_kind"),
        "selected_primary_geometry_owned": True,
        "semantic_contexts": context_views,
        "candidates": [
            evidence_candidate_audit(item) for item in evidence_candidates
        ],
    }
    write_json(capture_dir / "inspection_evidence_pool.json", evidence_pool_report)
    quality_report = {
        "request_id": request_id,
        "selected": evidence_candidate_audit(selected),
        "candidates": [
            evidence_candidate_audit(item) for item in evidence_candidates
        ],
        "mapping_pose_stamp_delta_sec": pose_delta,
        "pose_source": pose_source,
        "evidence_pool_path": str(capture_dir / "inspection_evidence_pool.json"),
    }
    write_json(capture_dir / "capture_quality_report.json", quality_report)
    capture_info = {
        "created_at": datetime.now().isoformat(timespec="seconds"),
        "obs_id": obs_id,
        "frame": frame,
        "copied": copied,
        "navigation_goal": nav_goal,
        "global_scene_graph_dir": str(graph_dir),
        "capture_source": (
            "multi_source_evidence_selected_"
            f"{selected.get('source_kind')}"
        ),
        "primary_evidence_candidate_id": selected.get("candidate_id"),
        "primary_target_projection": selected.get("target_projection"),
        "geometry_contract": {
            "primary_frame_count": 1,
            "rgb_depth_intrinsics_pose_owned_by_primary": True,
            "auxiliary_geometry_fusion_allowed": False,
            "ground_truth_used": False,
        },
        "inspection_evidence_pool": str(
            capture_dir / "inspection_evidence_pool.json"
        ),
        "capture_quality": quality_report,
        "camera_sweep_contexts": context_views,
    }
    write_json(capture_dir / "capture_info.json", capture_info)
    return capture_info


def capture_latest_frame(
    output_dir: Path,
    capture_dir: Path,
    nav_goal: dict[str, Any],
    graph_dir: Path,
    *,
    navigation_goal_file: str = "navigation_goal_latest.json",
) -> dict[str, Any]:
    frame = latest_jsonl_record(output_dir / "frames.jsonl")
    obs_id = int(frame.get("obs_id", -1))
    capture_dir.mkdir(parents=True, exist_ok=True)
    copied: dict[str, str] = {}
    if obs_id >= 0:
        stem = f"{obs_id:06d}"
        mapping = {
            "rgb": output_dir / "rgb" / f"{stem}.png",
            "depth": output_dir / "depth" / f"{stem}.png",
            "intrinsics": output_dir / "intrinsics" / f"{stem}.npy",
            "camera_pose": output_dir / "camera_pose" / f"{stem}.npy",
            "base_pose": output_dir / "base_pose" / f"{stem}.npy",
        }
        for key, src in mapping.items():
            if src.exists():
                suffix = ".npy" if src.suffix == ".npy" else ".png"
                dst = capture_dir / f"{key}{suffix}"
                shutil.copy2(src, dst)
                copied[key] = str(dst)
    if "rgb" not in copied and (output_dir / "rgb_latest.png").exists():
        dst = capture_dir / "rgb.png"
        shutil.copy2(output_dir / "rgb_latest.png", dst)
        copied["rgb"] = str(dst)
    if "depth" not in copied and (output_dir / "depth_latest.png").exists():
        dst = capture_dir / "depth.png"
        shutil.copy2(output_dir / "depth_latest.png", dst)
        copied["depth"] = str(dst)
    latest_aux = {
        "intrinsics": output_dir / "intrinsics_latest.npy",
        "camera_pose": output_dir / "camera_pose_latest.npy",
        "base_pose": output_dir / "base_pose_latest.npy",
    }
    for key, src in latest_aux.items():
        if key not in copied and src.exists():
            dst = capture_dir / f"{key}.npy"
            shutil.copy2(src, dst)
            copied[key] = str(dst)
    for name in {
        "navigation_goal_latest.json",
        navigation_goal_file,
        "inspection_goal_queue_latest.json",
        "session_navigation_queue_latest.json",
        "nav_map_latest.json",
    }:
        src = output_dir / name
        if src.exists():
            shutil.copy2(src, capture_dir / name)
    replay_report_path = output_dir / "simulation_inspection_replay.json"
    replay_report: dict[str, Any] = {}
    if replay_report_path.is_file():
        try:
            replay_report = load_json(replay_report_path)
            shutil.copy2(
                replay_report_path,
                capture_dir / "simulation_inspection_replay.json",
            )
        except (OSError, ValueError, json.JSONDecodeError):
            replay_report = {}
    capture_info = {
        "created_at": datetime.now().isoformat(timespec="seconds"),
        "obs_id": obs_id,
        "frame": frame,
        "copied": copied,
        "navigation_goal": nav_goal,
        "global_scene_graph_dir": str(graph_dir),
        "capture_source": "latest_mapping_keyframe_fallback",
        "camera_sweep_contexts": (
            replay_report.get("camera_sweep_contexts") or []
        ),
    }
    write_json(capture_dir / "capture_info.json", capture_info)
    if "rgb" not in copied:
        raise FileNotFoundError("No RGB image available for local inspection.")
    return capture_info


def prepare_manual_image_capture(
    args: argparse.Namespace,
    capture_dir: Path,
    graph_dir: Path,
) -> tuple[dict[str, Any], dict[str, Any]]:
    image_path = Path(args.manual_image).expanduser().resolve()
    if not image_path.is_file():
        raise FileNotFoundError(f"Manual inspection image does not exist: {image_path}")
    graph = load_json(graph_dir / "scene_graph.json")
    nodes = graph.get("nodes", {}) if isinstance(graph.get("nodes"), dict) else {}
    parent_id = str(args.manual_parent_id or "").strip()
    if not parent_id:
        raise ValueError("--manual-parent-id is required with --manual-image")
    parent = nodes.get(parent_id)
    if not isinstance(parent, dict):
        raise ValueError(f"Manual parent {parent_id!r} is not present in {graph_dir / 'scene_graph.json'}")
    parent_class = canonical_class_name(parent.get("class_name") or "")
    allowed_parent_classes = split_names(args.allowed_parent_classes)
    if allowed_parent_classes and parent_class not in allowed_parent_classes:
        raise ValueError(
            f"Manual parent class is not allowed: class={parent_class!r}, allowed={sorted(allowed_parent_classes)}"
        )
    center = parent.get("center") if isinstance(parent.get("center"), list) else []
    nav_goal = {
        "ok": True,
        "mode": "inspect_support_object",
        "source": "manual_image_override",
        "target_object": {
            "object_id": parent_id,
            "class_name": parent_class,
            "center_xy": center[:2] if len(center) >= 2 else None,
        },
        "arrival": {"known": False, "arrived": True, "reason": "manual_image_override"},
    }
    capture_dir.mkdir(parents=True, exist_ok=True)
    copied_image = capture_dir / f"rgb{image_path.suffix.lower() or '.jpg'}"
    shutil.copy2(image_path, copied_image)
    capture_info = {
        "created_at": datetime.now().isoformat(timespec="seconds"),
        "obs_id": -1,
        "frame": {},
        "copied": {"rgb": str(copied_image)},
        "navigation_goal": nav_goal,
        "global_scene_graph_dir": str(graph_dir),
        "capture_source": "manual_rgb_image_without_depth_or_pose",
        "manual_source_image": str(image_path),
    }
    write_json(capture_dir / "capture_info.json", capture_info)
    return nav_goal, capture_info


def target_support_projection_cli(
    bbox_xyxy: str,
    center_uv: str,
) -> list[str]:
    """Forward projected fixture evidence without interpreting pixel values."""

    command: list[str] = []
    if str(bbox_xyxy or "").strip():
        command.extend(["--target-support-bbox-xyxy", str(bbox_xyxy)])
    if str(center_uv or "").strip():
        command.extend(["--target-support-center-uv", str(center_uv)])
    return command


def run_local_relation(args: argparse.Namespace, capture_info: dict[str, Any], capture_dir: Path) -> Path:
    local_dir = capture_dir / "local_relation_mllm" if args.use_mllm_verify else capture_dir / "local_relation"
    cmd = [
        sys.executable,
        str(ROOT / "tools" / "build_local_image_relation_graph.py"),
        "--backend",
        args.backend,
        "--dovsg-root",
        args.dovsg_root,
        "--image",
        capture_info["copied"]["rgb"],
        "--output-dir",
        str(local_dir),
        "--box-threshold",
        str(args.box_threshold),
        "--text-threshold",
        str(args.text_threshold),
        "--nms-iou",
        str(args.nms_iou),
        "--local-min-confidence",
        str(args.local_min_confidence),
        "--local-min-box-area-ratio",
        str(args.local_min_box_area_ratio),
        "--local-max-box-area-ratio",
        str(args.local_max_box_area_ratio),
        "--local-drop-classes",
        args.local_drop_classes,
        "--local-keep-classes",
        args.local_keep_classes,
        "--focus-roi",
        args.focus_roi,
        "--focus-min-overlap-ratio",
        str(args.focus_min_overlap_ratio),
        "--device",
        args.device,
    ]
    if args.backend == "ram_grounded_sam2":
        cmd.extend(
            [
                "--ram-checkpoint",
                args.ram_checkpoint,
                "--ram-bert",
                args.ram_bert,
                "--siglip-version",
                args.siglip_version,
                "--max-ram-classes",
                str(args.max_ram_classes),
                "--grounding-max-classes-per-pass",
                str(args.grounding_max_classes_per_pass),
            ]
        )
    if args.local_classes:
        cmd.extend(["--classes", str(Path(args.local_classes).expanduser().resolve())])
    if args.local_taxonomy:
        cmd.extend(["--taxonomy", str(Path(args.local_taxonomy).expanduser().resolve())])
    navigation_goal = capture_info.get("navigation_goal") if isinstance(capture_info.get("navigation_goal"), dict) else {}
    target_object = navigation_goal.get("target_object") if isinstance(navigation_goal.get("target_object"), dict) else {}
    target_support_class = canonical_class_name(args.target_support_class or target_object.get("class_name") or "")
    target_support_object_id = str(target_object.get("object_id") or "").strip()
    if target_support_class:
        cmd.extend(
            [
                "--target-support-class",
                target_support_class,
                "--allowed-parent-reclassification-classes",
                args.allowed_parent_classes,
                "--target-support-horizontal-margin-ratio",
                str(args.target_support_horizontal_margin_ratio),
                "--target-support-top-margin-ratio",
                str(args.target_support_top_margin_ratio),
                "--target-support-min-horizontal-containment",
                str(args.target_support_min_horizontal_containment),
                "--inventory-support-upward-ratio",
                str(args.inventory_support_upward_ratio),
                "--inventory-support-horizontal-margin-ratio",
                str(args.inventory_support_horizontal_margin_ratio),
                "--cross-class-nms-iou",
                str(args.cross_class_nms_iou),
            ]
        )
        if target_support_object_id:
            cmd.extend(
                ["--target-support-object-id", target_support_object_id]
            )
        primary_projection = (
            capture_info.get("primary_target_projection")
            if isinstance(capture_info.get("primary_target_projection"), dict)
            else {}
        )
        projected_bbox = primary_projection.get("projected_bbox_xyxy")
        projected_center = primary_projection.get("projected_center_uv")
        target_support_bbox_xyxy = str(
            args.target_support_bbox_xyxy or ""
        ).strip()
        target_support_center_uv = str(
            getattr(args, "target_support_center_uv", "") or ""
        ).strip()
        if (
            not target_support_bbox_xyxy
            and isinstance(projected_bbox, list)
            and len(projected_bbox) >= 4
        ):
            target_support_bbox_xyxy = ",".join(
                f"{float(value):.3f}" for value in projected_bbox[:4]
            )
        if (
            not target_support_center_uv
            and isinstance(projected_center, list)
            and len(projected_center) >= 2
        ):
            target_support_center_uv = ",".join(
                f"{float(value):.3f}" for value in projected_center[:2]
            )
        cmd.extend(
            target_support_projection_cli(
                target_support_bbox_xyxy,
                target_support_center_uv,
            )
        )
        if args.require_target_support_anchor:
            cmd.extend(
                [
                    "--require-target-support-anchor",
                    "--target-support-min-projected-iou",
                    str(args.target_support_min_projected_iou),
                ]
            )
        if getattr(
            args,
            "allow_sensor_projected_support_vlm_fallback",
            False,
        ):
            cmd.append("--allow-sensor-projected-support-vlm-fallback")
        context_views = capture_info.get("camera_sweep_contexts")
        if isinstance(context_views, list) and context_views:
            context_path = capture_dir / "target_support_context_views.json"
            write_json(
                context_path,
                {
                    "schema_version": (
                        "dream/target_support_context_views/v2"
                    ),
                    "views": context_views,
                    "fixed_base_position": all(
                        bool(item.get("fixed_base_position"))
                        for item in context_views
                        if isinstance(item, dict)
                    ),
                    "semantic_context_only": True,
                    "geometry_fusion_allowed": False,
                    "depth_backprojection_allowed": False,
                    "ground_truth_used": False,
                },
            )
            cmd.extend(
                ["--target-support-context-json", str(context_path)]
            )
    if args.require_center_in_focus_roi:
        cmd.append("--require-center-in-focus-roi")
    uses_mllm = args.use_mllm_inventory or args.use_mllm_verify
    child_env = os.environ.copy()
    # GroundingDINO's BERT tokenizer and detector weights are installed in the
    # local Hugging Face cache during environment setup.  A normal
    # ``from_pretrained`` call still performs a remote HEAD request by default;
    # an unstable proxy can therefore abort an otherwise fully local detector
    # before Qwen is ever invoked.  Keep detector assets offline while leaving
    # the explicitly configured MLLM endpoint available.
    child_env.setdefault("TRANSFORMERS_OFFLINE", "1")
    child_env.setdefault("HF_HUB_OFFLINE", "1")
    if uses_mllm:
        if args.mllm_api_key:
            key_name = {
                "qwen": "DASHSCOPE_API_KEY",
                "deepseek": "DEEPSEEK_API_KEY",
                "openai": "OPENAI_API_KEY",
            }.get(args.mllm_provider.strip().lower())
            if key_name:
                child_env[key_name] = args.mllm_api_key
        cmd.extend(
            [
                "--mllm-provider",
                args.mllm_provider,
                "--mllm-model",
                args.mllm_model,
                "--mllm-base-url",
                args.mllm_base_url,
                "--mllm-timeout-sec",
                str(args.mllm_timeout_sec),
            ]
        )
    if args.use_mllm_inventory:
        cmd.extend(
            [
                "--use-mllm-inventory",
                "--mllm-inventory-model",
                args.mllm_inventory_model or args.mllm_model,
                "--mllm-inventory-max-extra-classes",
                str(args.mllm_inventory_max_extra_classes),
                "--mllm-inventory-review-passes",
                str(args.mllm_inventory_review_passes),
            ]
        )
    if args.use_mllm_verify:
        cmd.extend(
            [
                "--use-mllm-verify",
                "--mllm-confidence-threshold",
                str(args.mllm_confidence_threshold),
                "--mllm-crop-padding",
                str(args.mllm_crop_padding),
            ]
        )
        if args.mllm_drop_rejected:
            cmd.append("--mllm-drop-rejected")
        if args.mllm_drop_unverified:
            cmd.append("--mllm-drop-unverified")
        if args.mllm_accept_corrections:
            cmd.extend(
                [
                    "--mllm-accept-corrections",
                    "--mllm-correction-confidence-threshold",
                    str(args.mllm_correction_confidence_threshold),
                ]
            )
        if args.mllm_verify_ambiguous_only:
            cmd.extend(
                [
                    "--mllm-verify-ambiguous-only",
                    "--mllm-ambiguity-detector-confidence",
                    str(args.mllm_ambiguity_detector_confidence),
                    "--mllm-ambiguity-competitor-ratio",
                    str(args.mllm_ambiguity_competitor_ratio),
                ]
            )
        if args.mllm_max_objects > 0:
            cmd.extend(["--mllm-max-objects", str(args.mllm_max_objects)])
    print("[local-inspect] running local detector:")
    print(" ".join(cmd), flush=True)
    proc = subprocess.run(cmd, cwd=str(ROOT), text=True, capture_output=True, env=child_env)
    local_dir.mkdir(parents=True, exist_ok=True)
    (local_dir / "command.txt").write_text(" ".join(cmd) + "\n", encoding="utf-8")
    (local_dir / "stdout.log").write_text(proc.stdout, encoding="utf-8")
    (local_dir / "stderr.log").write_text(proc.stderr, encoding="utf-8")
    if proc.returncode != 0:
        print(proc.stdout)
        print(proc.stderr, file=sys.stderr)
        raise RuntimeError(f"Local relation graph failed with code {proc.returncode}")
    print(proc.stdout)
    return local_dir


def image_size_for_graph(local_graph: dict[str, Any]) -> tuple[int, int]:
    images = local_graph.get("images")
    if isinstance(images, list) and images:
        try:
            return Image.open(Path(images[0])).size
        except Exception:
            pass
    return (1, 1)


def validate_target_support_parent_verification(
    args: argparse.Namespace,
    local_graph: dict[str, Any],
    capture_info: dict[str, Any],
) -> dict[str, Any]:
    """Enforce independent VLM confirmation of the active parent fixture.

    Fine-object inventory or an ``accepted_qwen_inventory`` child status cannot
    satisfy this contract.  The graph builder must publish the dedicated
    parent-fixture report produced from its separate crop/full-image VLM call.
    """

    navigation_goal = (
        capture_info.get("navigation_goal")
        if isinstance(capture_info.get("navigation_goal"), dict)
        else {}
    )
    target_object = (
        navigation_goal.get("target_object")
        if isinstance(navigation_goal.get("target_object"), dict)
        else {}
    )
    parent_aliases = {
        "bed frame": "bed",
        "bedframe": "bed",
        "bedstead": "bed",
        "bedside table": "nightstand",
        "night stand": "nightstand",
        "book shelf": "shelf",
        "bookshelf": "shelf",
        "bookcase": "shelf",
        "refrigerator": "fridge",
    }

    def normalize_parent_class(value: Any) -> str:
        normalized = canonical_class_name(value or "")
        return parent_aliases.get(normalized, normalized)

    expected_class = normalize_parent_class(
        getattr(args, "target_support_class", "")
        or target_object.get("class_name")
        or ""
    )
    vlm_mode = bool(
        getattr(args, "use_mllm_inventory", False)
        or getattr(args, "use_mllm_verify", False)
        or getattr(args, "backend", "") == "qwen_grounded_sam2"
    )
    required = bool(
        vlm_mode
        and expected_class
        and getattr(args, "require_target_support_anchor", False)
    )
    if not required:
        return {
            "required": False,
            "passed": None,
            "status": "not_required",
            "expected_class": expected_class,
        }

    contract = (
        local_graph.get("target_support_verification")
        if isinstance(local_graph.get("target_support_verification"), dict)
        else {}
    )
    # Zero-API reconciliation may replay immutable graphs produced before this
    # contract existed.  Preserve that historical result without relabelling it
    # as independently verified; all fresh active inspections are fail-closed.
    if not contract and bool(getattr(args, "local_scene_graph_json", "")) and bool(
        getattr(args, "allow_processed_target", False)
    ):
        return {
            "required": True,
            "passed": None,
            "status": "legacy_immutable_replay_without_parent_verification",
            "expected_class": expected_class,
            "completion_gate_enforced": False,
            "legacy_replay_only": True,
        }

    requested_label = normalize_parent_class(contract.get("requested_label") or "")
    identified_label = normalize_parent_class(contract.get("identified_label") or "")
    evidence_source = str(contract.get("evidence_source") or "")
    independently_verified_statuses = {
        "verified",
        "verified_context_equivalent_correction",
        "verified_authoritative_reclassification",
    }
    allowed_parent_classes = {
        normalize_parent_class(item)
        for item in split_names(
            getattr(args, "allowed_parent_classes", "")
        )
        if normalize_parent_class(item)
    }
    authoritative_reclassification = bool(
        contract.get("authoritative_reclassification") is True
        and contract.get("alternate_fixture_evidence_eligible") is True
        and requested_label == expected_class
        and identified_label
        and identified_label != requested_label
        and (
            not allowed_parent_classes
            or identified_label in allowed_parent_classes
        )
    )
    valid = bool(
        contract.get("passed") is True
        and contract.get("status") in independently_verified_statuses
        and contract.get("independent_of_small_object_inventory") is True
        and evidence_source
        == "independent_target_support_crop_and_full_image_mllm"
        and requested_label == expected_class
        and (
            identified_label == expected_class
            or authoritative_reclassification
        )
    )
    audit = {
        **contract,
        "required": True,
        "expected_class": expected_class,
        "completion_gate_enforced": True,
        "accepted_independent_verification_statuses": sorted(
            independently_verified_statuses
        ),
        "authoritative_reclassification_accepted": (
            authoritative_reclassification
        ),
        "resolved_class_name": (
            identified_label
            if authoritative_reclassification
            else expected_class
        ),
        "contract_valid": valid,
    }
    if not valid:
        raise RuntimeError(
            "active inspection parent fixture is not independently VLM-verified: "
            f"expected={expected_class!r}, status={contract.get('status')!r}, "
            f"identified={identified_label or 'unknown'!r}; small-object inventory "
            "does not confirm the parent and this inspection cannot complete"
        )
    return audit


def parse_roi(raw: str, image_size: tuple[int, int]) -> tuple[float, float, float, float] | None:
    if not raw:
        return None
    values = [float(item.strip()) for item in raw.split(",") if item.strip()]
    if len(values) != 4:
        return None
    width, height = image_size
    x1, y1, x2, y2 = values
    if all(0.0 <= value <= 1.0 for value in values):
        x1 *= width
        x2 *= width
        y1 *= height
        y2 *= height
    x1, x2 = sorted((max(0.0, x1), min(float(width), x2)))
    y1, y2 = sorted((max(0.0, y1), min(float(height), y2)))
    if x2 <= x1 or y2 <= y1:
        return None
    return x1, y1, x2, y2


def load_local_min_confidence_overrides(
    taxonomy_path: str | Path | None,
) -> dict[str, float]:
    if not taxonomy_path:
        return {}
    path = Path(taxonomy_path).expanduser().resolve()
    payload = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    overrides: dict[str, float] = {}
    for entry in payload.get("fine_grained_objects") or []:
        if not isinstance(entry, dict) or "local_min_confidence_override" not in entry:
            continue
        prompts = [
            canonical_class_name(value)
            for value in entry.get("detector_prompts") or []
            if canonical_class_name(value)
        ]
        if not prompts:
            continue
        value = float(entry["local_min_confidence_override"])
        if not math.isfinite(value) or not 0.0 <= value <= 1.0:
            raise ValueError(
                f"local_min_confidence_override for {prompts[0]} must be in [0, 1]"
            )
        overrides[prompts[0]] = value
    return overrides


def local_object_allowed(
    obj: dict[str, Any],
    args: argparse.Namespace,
    image_size: tuple[int, int],
    *,
    parent_class: str = "",
    class_min_confidence_overrides: dict[str, float] | None = None,
) -> tuple[bool, str]:
    attributes = obj.get("attributes") if isinstance(obj.get("attributes"), dict) else {}
    if attributes.get("proposal_group") == "support_anchor":
        return False, "support_anchor_not_a_fine_object"
    class_name = canonical_class_name(obj.get("class_name", ""))
    if parent_class and is_support_self_alias(class_name, parent_class):
        return False, "target_support_self_alias"
    if args.require_mllm_confirmed_for_merge:
        verification = attributes.get("mllm_verification") if isinstance(attributes.get("mllm_verification"), dict) else {}
        if verification.get("status") not in {"verified", "corrected", "accepted_qwen_inventory"}:
            return False, "mllm_not_confirmed"
    keep_classes = split_names(args.local_keep_classes)
    drop_classes = split_names(args.local_drop_classes)
    if keep_classes and class_name not in keep_classes:
        return False, "not_in_keep_classes"
    if class_name in drop_classes:
        return False, "drop_class"
    confidence = float(obj.get("confidence", 0.0))
    effective_min_confidence = float(
        (class_min_confidence_overrides or {}).get(
            class_name,
            args.local_min_confidence,
        )
    )
    if confidence < effective_min_confidence:
        return False, "low_confidence"
    bbox = obj.get("bbox_xyxy")
    if not (isinstance(bbox, list) and len(bbox) >= 4):
        return False, "missing_bbox"
    area = max(0.0, float(bbox[2]) - float(bbox[0])) * max(0.0, float(bbox[3]) - float(bbox[1]))
    area_ratio = area / max(1.0, float(image_size[0] * image_size[1]))
    if area_ratio < float(args.local_min_box_area_ratio):
        return False, "box_too_small"
    if float(args.local_max_box_area_ratio) > 0 and area_ratio > float(args.local_max_box_area_ratio):
        return False, "box_too_large"
    roi = parse_roi(args.focus_roi, image_size)
    if roi is not None:
        cx = (float(bbox[0]) + float(bbox[2])) * 0.5
        cy = (float(bbox[1]) + float(bbox[3])) * 0.5
        center_inside = roi[0] <= cx <= roi[2] and roi[1] <= cy <= roi[3]
        ix1 = max(float(bbox[0]), roi[0])
        iy1 = max(float(bbox[1]), roi[1])
        ix2 = min(float(bbox[2]), roi[2])
        iy2 = min(float(bbox[3]), roi[3])
        overlap_ratio = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1) / max(area, 1e-6)
        if args.require_center_in_focus_roi and not center_inside:
            return False, "center_outside_focus_roi"
        if overlap_ratio < float(args.focus_min_overlap_ratio):
            return False, "low_focus_roi_overlap"
    return True, "kept"


def filter_weak_inventory_overflow(
    objects: list[dict[str, Any]],
    *,
    minimum_relative_confidence: float = 0.80,
    minimum_count_prior_confidence: float = 0.90,
    extreme_area_ratio: float = 12.0,
    extreme_linear_ratio: float = 4.0,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Suppress weak extra localizations without treating a VLM count as ground truth.

    Whole-image inventory counts are useful priors, but they can under-count
    repeated objects.  A count can suppress an overflow only when the count
    prior itself is high confidence and the overflow has independent strong
    evidence: substantially weaker detector confidence, or an extreme
    multi-axis bbox and mask scale outlier relative to reserved instances.
    Similar-confidence, similar-scale repeated objects survive an under-count.
    """

    ratio = float(np.clip(minimum_relative_confidence, 0.0, 1.0))
    count_prior_floor = float(np.clip(minimum_count_prior_confidence, 0.0, 1.0))
    area_ratio_floor = max(1.0, float(extreme_area_ratio))
    linear_ratio_floor = max(1.0, float(extreme_linear_ratio))

    def finite_float(value: Any, default: float = 0.0) -> float:
        try:
            parsed = float(value)
        except (TypeError, ValueError):
            return default
        return parsed if np.isfinite(parsed) else default

    def bbox_geometry(item: dict[str, Any]) -> dict[str, float] | None:
        bbox = item.get("bbox_xyxy")
        if not isinstance(bbox, (list, tuple)) or len(bbox) < 4:
            return None
        values = np.asarray(bbox[:4], dtype=np.float64)
        if not np.all(np.isfinite(values)):
            return None
        width = max(0.0, float(values[2] - values[0]))
        height = max(0.0, float(values[3] - values[1]))
        if width <= 0.0 or height <= 0.0:
            return None
        attributes = (
            item.get("attributes")
            if isinstance(item.get("attributes"), dict)
            else {}
        )
        return {
            "width": width,
            "height": height,
            "bbox_area": width * height,
            "mask_area": max(
                0.0,
                finite_float(attributes.get("mask_area"), 0.0),
            ),
        }

    groups: dict[str, list[dict[str, Any]]] = {}
    for obj in objects:
        attributes = obj.get("attributes") if isinstance(obj.get("attributes"), dict) else {}
        if attributes.get("proposal_group") != "inventory_confirmed":
            continue
        try:
            expected_count = int(attributes.get("inventory_expected_count") or 0)
        except (TypeError, ValueError):
            expected_count = 0
        if expected_count <= 0:
            continue
        groups.setdefault(canonical_class_name(obj.get("class_name") or ""), []).append(obj)

    dropped_ids: set[int] = set()
    dropped: list[dict[str, Any]] = []
    for class_name, candidates in groups.items():
        expected_count = max(
            int(
                (item.get("attributes") or {}).get("inventory_expected_count") or 1
            )
            for item in candidates
        )
        ranked = sorted(
            candidates,
            key=lambda item: float(item.get("confidence") or 0.0),
            reverse=True,
        )
        if len(ranked) <= expected_count:
            continue
        count_prior_confidence = min(
            finite_float(
                (item.get("attributes") or {}).get("inventory_confidence"),
                0.0,
            )
            for item in candidates
        )
        count_prior_is_strong = count_prior_confidence >= count_prior_floor
        reserved_geometry = [
            geometry
            for geometry in (
                bbox_geometry(item) for item in ranked[:expected_count]
            )
            if geometry is not None
        ]
        geometry_reference = (
            {
                key: float(
                    np.median(
                        [geometry[key] for geometry in reserved_geometry]
                    )
                )
                for key in ("width", "height", "bbox_area", "mask_area")
            }
            if reserved_geometry
            else None
        )
        reference_confidence = float(
            ranked[max(0, expected_count - 1)].get("confidence") or 0.0
        )
        minimum_extra_confidence = reference_confidence * ratio
        for rank, item in enumerate(ranked[expected_count:], start=expected_count + 1):
            confidence = float(item.get("confidence") or 0.0)
            relative_confidence = (
                confidence / reference_confidence
                if reference_confidence > 1.0e-9
                else 0.0
            )
            weak_detector_evidence = bool(
                confidence + 1.0e-9 < minimum_extra_confidence
            )
            item_geometry = bbox_geometry(item)
            geometry_evidence: dict[str, Any] = {
                "available": bool(
                    item_geometry is not None
                    and geometry_reference is not None
                ),
                "extreme_scale_outlier": False,
            }
            if item_geometry is not None and geometry_reference is not None:
                width_ratio = item_geometry["width"] / max(
                    geometry_reference["width"], 1e-6
                )
                height_ratio = item_geometry["height"] / max(
                    geometry_reference["height"], 1e-6
                )
                bbox_area_ratio = item_geometry["bbox_area"] / max(
                    geometry_reference["bbox_area"], 1e-6
                )
                mask_area_ratio = item_geometry["mask_area"] / max(
                    geometry_reference["mask_area"], 1e-6
                )
                extreme_scale_outlier = bool(
                    geometry_reference["mask_area"] > 0.0
                    and item_geometry["mask_area"] > 0.0
                    and width_ratio >= linear_ratio_floor
                    and height_ratio >= linear_ratio_floor
                    and bbox_area_ratio >= area_ratio_floor
                    and mask_area_ratio >= area_ratio_floor
                    and confidence <= reference_confidence + 1e-9
                )
                geometry_evidence.update(
                    {
                        "extreme_scale_outlier": extreme_scale_outlier,
                        "overflow_width_px": item_geometry["width"],
                        "overflow_height_px": item_geometry["height"],
                        "overflow_bbox_area_px": item_geometry["bbox_area"],
                        "overflow_mask_area_px": item_geometry["mask_area"],
                        "reserved_width_px": geometry_reference["width"],
                        "reserved_height_px": geometry_reference["height"],
                        "reserved_bbox_area_px": geometry_reference["bbox_area"],
                        "reserved_mask_area_px": geometry_reference["mask_area"],
                        "width_ratio": width_ratio,
                        "height_ratio": height_ratio,
                        "bbox_area_ratio": bbox_area_ratio,
                        "mask_area_ratio": mask_area_ratio,
                        "minimum_linear_ratio": linear_ratio_floor,
                        "minimum_area_ratio": area_ratio_floor,
                    }
                )
            extreme_geometry_evidence = bool(
                geometry_evidence["extreme_scale_outlier"]
            )
            if not count_prior_is_strong or not (
                weak_detector_evidence or extreme_geometry_evidence
            ):
                continue
            dropped_ids.add(id(item))
            reason = (
                "weak_inventory_overflow_localization"
                if weak_detector_evidence
                else "extreme_scale_inventory_overflow_localization"
            )
            dropped.append(
                {
                    "object_id": item.get("object_id"),
                    "class_name": class_name,
                    "confidence": confidence,
                    "reason": reason,
                    "inventory_expected_count": expected_count,
                    "inventory_count_confidence": count_prior_confidence,
                    "minimum_inventory_count_confidence": count_prior_floor,
                    "count_prior_is_strong": count_prior_is_strong,
                    "inventory_localization_rank": rank,
                    "reference_detector_confidence": reference_confidence,
                    "minimum_relative_confidence": ratio,
                    "relative_detector_confidence": relative_confidence,
                    "weak_detector_evidence": weak_detector_evidence,
                    "geometry_outlier_evidence": geometry_evidence,
                    "drop_evidence": [
                        name
                        for name, present in (
                            (
                                "high_confidence_count_prior",
                                count_prior_is_strong,
                            ),
                            (
                                "weak_relative_detector_confidence",
                                weak_detector_evidence,
                            ),
                            (
                                "extreme_scale_outlier",
                                extreme_geometry_evidence,
                            ),
                        )
                        if present
                    ],
                    "policy": (
                        "count_prior_is_not_a_hard_cap; require_high_"
                        "confidence_count_plus_independent_strong_"
                        "overflow_evidence"
                    ),
                }
            )
    return [item for item in objects if id(item) not in dropped_ids], dropped


def node_support_surface_z(node: dict[str, Any]) -> float | None:
    evidence = node.get("evidence") if isinstance(node.get("evidence"), dict) else {}
    geometry = (
        evidence.get("geometry_stats")
        if isinstance(evidence.get("geometry_stats"), dict)
        else {}
    )
    for raw_value in (
        node.get("support_surface_z"),
        evidence.get("support_surface_z"),
        geometry.get("support_surface_z"),
    ):
        try:
            value = float(raw_value)
        except (TypeError, ValueError):
            continue
        if np.isfinite(value):
            return value
    return None


def backfill_parent_support_surface(
    parent_node: dict[str, Any],
    graph_dir: Path,
    parent_id: str,
) -> float | None:
    """Backfill support height for scene graphs created before it was serialized."""

    existing = node_support_surface_z(parent_node)
    if existing is not None:
        return existing
    objects_path = graph_dir / "scene_objects.pkl"
    if not objects_path.exists():
        return None
    try:
        with objects_path.open("rb") as handle:
            payload = pickle.load(handle)
        candidates = payload.values() if isinstance(payload, dict) else payload
        scene_object = next(
            (
                item
                for item in candidates
                if str(
                    getattr(item, "object_id", "")
                    or (item.get("object_id") if isinstance(item, dict) else "")
                )
                == str(parent_id)
            ),
            None,
        )
        points = (
            scene_object.get("points")
            if isinstance(scene_object, dict)
            else getattr(scene_object, "points", None)
        )
        support_z = estimate_horizontal_support_surface_z(np.asarray(points))
    except Exception:
        return None
    evidence = parent_node.setdefault("evidence", {})
    if not isinstance(evidence, dict):
        return support_z
    geometry = evidence.setdefault("geometry_stats", {})
    if isinstance(geometry, dict):
        geometry["support_surface_z"] = round(float(support_z), 6)
        geometry["support_surface_source"] = "scene_objects_point_cloud_backfill"
    return support_z


def estimate_center_3d(obj: dict[str, Any], capture_dir: Path, parent_node: dict[str, Any], image_size: tuple[int, int]) -> tuple[list[float], dict[str, Any]]:
    depth_path = capture_dir / "depth.png"
    k_path = capture_dir / "intrinsics.npy"
    pose_path = capture_dir / "camera_pose.npy"
    if depth_path.exists() and k_path.exists() and pose_path.exists():
        try:
            depth = np.asarray(Image.open(depth_path), dtype=np.float32) / 1000.0
            k = np.load(k_path).astype(np.float32)
            camera_pose = np.load(pose_path).astype(np.float32)
            x1, y1, x2, y2 = [int(round(float(v))) for v in obj["bbox_xyxy"]]
            h, w = depth.shape[:2]
            x1, x2 = sorted((max(0, min(w - 1, x1)), max(0, min(w - 1, x2))))
            y1, y2 = sorted((max(0, min(h - 1, y1)), max(0, min(h - 1, y2))))
            patch = depth[y1 : y2 + 1, x1 : x2 + 1]
            attributes = obj.get("attributes") if isinstance(obj.get("attributes"), dict) else {}
            mask_path_raw = str(attributes.get("mask_path") or "")
            mask = None
            if mask_path_raw:
                mask_path = Path(mask_path_raw).expanduser()
                if mask_path.exists():
                    loaded_mask = cv2.imread(str(mask_path), cv2.IMREAD_GRAYSCALE)
                    if loaded_mask is not None and loaded_mask.shape[:2] == depth.shape[:2]:
                        mask = loaded_mask > 0
            valid_patch = np.isfinite(patch) & (patch > 0.05) & (patch < 8.0)
            if mask is not None:
                valid_patch &= mask[y1 : y2 + 1, x1 : x2 + 1]
            valid = patch[valid_patch]
            if valid.size:
                z = float(np.median(valid))
                if mask is not None:
                    ys, xs = np.nonzero(valid_patch)
                    cx = float(np.median(xs + x1))
                    cy = float(np.median(ys + y1))
                else:
                    cx, cy = obj.get("center_xy") or [(x1 + x2) * 0.5, (y1 + y2) * 0.5]
                point_camera = np.array([(float(cx) - k[0, 2]) * z / k[0, 0], (float(cy) - k[1, 2]) * z / k[1, 1], z, 1.0], dtype=np.float32)
                point_world = camera_pose @ point_camera
                return [float(point_world[0]), float(point_world[1]), float(point_world[2])], {
                    "method": "depth_sam2_mask_median_backprojection" if mask is not None else "depth_bbox_median_backprojection",
                    "valid_depth_pixels": int(valid.size),
                    "median_depth_m": z,
                    "mask_path": mask_path_raw if mask is not None else "",
                }
        except Exception as exc:
            depth_error = repr(exc)
        else:
            depth_error = "no_valid_depth"
    else:
        depth_error = "missing_depth_intrinsics_or_pose"
    parent_center = parent_node.get("center", [0.0, 0.0, 0.0])
    bbox = obj.get("bbox_xyxy", [0, 0, 0, 0])
    cx = ((float(bbox[0]) + float(bbox[2])) * 0.5 / max(1.0, float(image_size[0]))) - 0.5
    cy = ((float(bbox[1]) + float(bbox[3])) * 0.5 / max(1.0, float(image_size[1]))) - 0.5
    return [
        float(parent_center[0]) + cx * 0.45,
        float(parent_center[1]) - 0.18,
        float(parent_center[2]) + 0.08 - cy * 0.20,
    ], {"method": "parent_proxy_layout", "depth_error": depth_error}


def center_matches_parent_support(
    center: list[float],
    projection: dict[str, Any],
    parent_node: dict[str, Any],
    relation: str,
    *,
    global_nodes: dict[str, Any] | None = None,
    parent_id: str = "",
    object_class: str = "",
) -> tuple[bool, dict[str, Any]]:
    """Reject depth-localized objects that belong to a neighboring fixture.

    The inspected fixture keeps priority when the point lies strictly inside
    its footprint.  The generous outer margin remains available for noisy
    depth near an exposed edge, but it may not steal an object that lies
    strictly inside a different mapped support (for example, a lamp on the
    nightstand beside an inspected bed).  When an observed support surface is
    available, conservative class-height priors also reject semantically
    impossible masks such as a notebook centered on a vertical headboard.
    """

    lower = parent_node.get("bbox_min")
    upper = parent_node.get("bbox_max")
    method = str(projection.get("method") or "")
    evidence = {
        "checked": False,
        "method": method,
        "relation": relation,
        "reason": "parent_bounds_unavailable",
    }
    if not (
        isinstance(lower, (list, tuple))
        and isinstance(upper, (list, tuple))
        and len(lower) >= 3
        and len(upper) >= 3
    ):
        return True, evidence
    # Proxy coordinates are intentionally synthesized around the selected
    # parent, so this gate is meaningful only for real depth backprojection.
    if not method.startswith("depth_"):
        evidence["reason"] = "proxy_position_not_geometry_checked"
        return True, evidence
    point = np.asarray(center[:3], dtype=np.float64)
    bounds_min = np.asarray(lower[:3], dtype=np.float64)
    bounds_max = np.asarray(upper[:3], dtype=np.float64)
    horizontal_margin = parent_support_horizontal_margin_m(parent_node)
    strict_inside_xy = bool(
        bounds_min[0] <= point[0] <= bounds_max[0]
        and bounds_min[1] <= point[1] <= bounds_max[1]
    )
    inside_current_margin_xy = bool(
        bounds_min[0] - horizontal_margin <= point[0] <= bounds_max[0] + horizontal_margin
        and bounds_min[1] - horizontal_margin <= point[1] <= bounds_max[1] + horizontal_margin
    )
    fine_support_bounds, fine_support_envelope_audit = (
        validated_parent_fine_support_envelope(parent_node)
    )
    inside_fine_support_envelope_xy = bool(
        fine_support_bounds is not None
        and fine_support_bounds[0][0] <= point[0] <= fine_support_bounds[1][0]
        and fine_support_bounds[0][1] <= point[1] <= fine_support_bounds[1][1]
    )
    inside_xy = bool(
        inside_current_margin_xy or inside_fine_support_envelope_xy
    )
    support_surface_z = node_support_surface_z(parent_node)
    max_center_above_support_m = (
        fine_object_max_center_above_support_surface_m(object_class)
    )
    vertical_delta_from_support_m: float | None = None
    vertical_reference = "parent_bbox"
    if relation == "inside":
        vertical_ok = bool(bounds_min[2] - 0.15 <= point[2] <= bounds_max[2] + 0.15)
    elif support_surface_z is not None:
        vertical_reference = "estimated_horizontal_support_surface"
        vertical_delta_from_support_m = float(point[2] - support_surface_z)
        vertical_ok = bool(
            -0.30
            <= vertical_delta_from_support_m
            <= max_center_above_support_m
        )
    elif strict_inside_xy:
        # Older graphs did not serialize an observed support surface.  For a
        # point strictly inside the selected footprint, the full parent Z
        # extent is safer than assuming bbox_max is a tabletop/mattress: a
        # headboard or chair back can make bbox_max much too high.
        vertical_reference = "legacy_parent_extent"
        vertical_ok = bool(bounds_min[2] - 0.15 <= point[2] <= bounds_max[2] + 1.50)
    else:
        vertical_ok = bool(bounds_max[2] - 0.30 <= point[2] <= bounds_max[2] + 1.50)
    vertical_failure_reason = "outside_parent_support_volume"
    if (
        not vertical_ok
        and relation != "inside"
        and vertical_delta_from_support_m is not None
        and max_center_above_support_m < 1.50
        and vertical_delta_from_support_m > max_center_above_support_m
    ):
        vertical_failure_reason = "object_center_above_class_support_limit"
    compatible = inside_xy and vertical_ok
    competing_support: dict[str, Any] | None = None
    if compatible and not strict_inside_xy and isinstance(global_nodes, dict):
        candidates: list[tuple[float, float, str, dict[str, Any]]] = []
        for candidate_id, candidate in global_nodes.items():
            if str(candidate_id) == str(parent_id) or not isinstance(candidate, dict):
                continue
            if is_local_fine_node(str(candidate_id), candidate):
                continue
            candidate_class = canonical_class_name(candidate.get("class_name") or "")
            if candidate_class not in GLOBAL_SUPPORT_PARENT_CLASSES:
                continue
            candidate_lower = candidate.get("bbox_min")
            candidate_upper = candidate.get("bbox_max")
            if not all(
                isinstance(value, (list, tuple)) and len(value) >= 3
                for value in (candidate_lower, candidate_upper)
            ):
                continue
            candidate_min = np.asarray(candidate_lower[:3], dtype=np.float64)
            candidate_max = np.asarray(candidate_upper[:3], dtype=np.float64)
            if not np.all(np.isfinite(np.concatenate([candidate_min, candidate_max]))):
                continue
            candidate_inside_xy = bool(
                candidate_min[0] <= point[0] <= candidate_max[0]
                and candidate_min[1] <= point[1] <= candidate_max[1]
            )
            if not candidate_inside_xy:
                continue
            candidate_support_z = node_support_surface_z(candidate)
            vertical_reference_z = (
                candidate_support_z
                if candidate_support_z is not None
                else float(candidate_max[2])
            )
            vertical_delta = float(point[2] - vertical_reference_z)
            if candidate_class in CONTAINER_PARENTS:
                candidate_vertical_ok = bool(
                    candidate_min[2] - 0.15 <= point[2] <= candidate_max[2] + 0.50
                )
            else:
                candidate_vertical_ok = bool(-0.30 <= vertical_delta <= 1.50)
            if not candidate_vertical_ok:
                continue
            candidate_extent = np.maximum(candidate_max[:2] - candidate_min[:2], 0.05)
            candidate_center = 0.5 * (candidate_min[:2] + candidate_max[:2])
            normalized_center_distance = float(
                np.linalg.norm((point[:2] - candidate_center) / candidate_extent)
            )
            candidate_evidence = {
                "parent_id": str(candidate_id),
                "class_name": candidate_class,
                "bbox_min": candidate_min.astype(float).tolist(),
                "bbox_max": candidate_max.astype(float).tolist(),
                "strict_inside_xy": True,
                "support_surface_z": candidate_support_z,
                "vertical_delta_from_top_m": vertical_delta,
                "normalized_center_distance": normalized_center_distance,
            }
            candidates.append(
                (
                    abs(vertical_delta),
                    normalized_center_distance,
                    str(candidate_id),
                    candidate_evidence,
                )
            )
        if candidates:
            competing_support = min(candidates, key=lambda item: item[:3])[3]
            compatible = False
    evidence.update(
        {
            "checked": True,
            "compatible": compatible,
            "reason": (
                "compatible"
                if compatible
                else (
                    "better_matching_global_support"
                    if competing_support is not None
                    else vertical_failure_reason
                )
            ),
            "horizontal_margin_m": horizontal_margin,
            "class_min_horizontal_margin_m": (
                parent_support_class_min_horizontal_margin_m(parent_node)
            ),
            "parent_bbox_min": bounds_min.astype(float).tolist(),
            "parent_bbox_max": bounds_max.astype(float).tolist(),
            "object_center": point.astype(float).tolist(),
            "strict_inside_xy": strict_inside_xy,
            "inside_xy": inside_xy,
            "inside_current_margin_xy": inside_current_margin_xy,
            "inside_fine_support_envelope_xy": (
                inside_fine_support_envelope_xy
            ),
            "fine_support_envelope": fine_support_envelope_audit,
            "vertical_ok": vertical_ok,
            "vertical_reference": vertical_reference,
            "parent_support_surface_z": support_surface_z,
            "vertical_delta_from_support_m": vertical_delta_from_support_m,
            "object_max_center_above_support_m": max_center_above_support_m,
            "competing_global_support": competing_support,
        }
    )
    return compatible, evidence


def corroborate_with_online_capture_geometry(
    *,
    output_dir: Path,
    capture_dir: Path,
    parent_id: str,
    local_object_id: str,
    object_class: str,
    center: list[float],
    finalized_support_check: dict[str, Any],
) -> tuple[bool, dict[str, Any]]:
    """Recover a fine node when only the finalized support estimate drifted.

    Online execution already backprojected the same immutable RGB-D capture
    against the then-current sensor-derived parent geometry. Reconciliation
    may later replace that parent with a batch cluster whose XY footprint is
    sound but whose support statistic is contaminated by legs or floor points.
    In that narrow case, retain the independent online geometry decision.
    """

    audit: dict[str, Any] = {
        "checked": True,
        "accepted": False,
        "source": "online_runtime_immutable_rgbd_geometry",
    }
    if (
        str(finalized_support_check.get("reason") or "")
        != "object_center_above_class_support_limit"
        or finalized_support_check.get("strict_inside_xy") is not True
    ):
        audit["reason"] = "finalized_failure_not_support_height_drift"
        return False, audit

    online_path = output_dir / "online_runtime" / "total_scene_graph_latest.json"
    online_graph = load_json(online_path, {})
    online_nodes = (
        online_graph.get("nodes", {})
        if isinstance(online_graph.get("nodes"), dict)
        else {}
    )
    expected_suffix = f"::{capture_dir.name}::{local_object_id}"
    matches = [
        (str(node_id), node)
        for node_id, node in online_nodes.items()
        if str(node_id).endswith(expected_suffix)
        and isinstance(node, dict)
        and str(node.get("parent_id") or "") == str(parent_id)
        and canonical_class_name(node.get("class_name") or "")
        == canonical_class_name(object_class)
    ]
    if len(matches) != 1:
        audit.update(
            {
                "reason": "unique_online_local_node_not_found",
                "online_graph_path": str(online_path),
                "matching_node_count": len(matches),
            }
        )
        return False, audit

    node_id, node = matches[0]
    evidence = node.get("evidence") if isinstance(node.get("evidence"), dict) else {}
    projection = (
        evidence.get("projection")
        if isinstance(evidence.get("projection"), dict)
        else {}
    )
    online_check = (
        projection.get("parent_support_check")
        if isinstance(projection.get("parent_support_check"), dict)
        else {}
    )
    online_center = np.asarray(node.get("center") or [], dtype=np.float64).reshape(-1)
    current_center = np.asarray(center, dtype=np.float64).reshape(-1)
    center_delta_m = (
        float(np.linalg.norm(online_center[:3] - current_center[:3]))
        if online_center.size >= 3
        and current_center.size >= 3
        and np.all(np.isfinite(online_center[:3]))
        and np.all(np.isfinite(current_center[:3]))
        else math.inf
    )
    capture_matches = (
        Path(str(evidence.get("capture_dir") or "")).name == capture_dir.name
    )

    def finite_float(value: Any) -> float | None:
        try:
            result = float(value)
        except (TypeError, ValueError):
            return None
        return result if math.isfinite(result) else None

    online_support_z = finite_float(online_check.get("parent_support_surface_z"))
    finalized_support_z = finite_float(
        finalized_support_check.get("parent_support_surface_z")
    )
    support_drift_m = (
        abs(online_support_z - finalized_support_z)
        if online_support_z is not None and finalized_support_z is not None
        else None
    )
    accepted = bool(
        capture_matches
        and str(projection.get("method") or "").startswith("depth_")
        and online_check.get("compatible") is True
        and online_check.get("strict_inside_xy") is True
        and online_check.get("vertical_ok") is True
        and center_delta_m <= 0.08
        and support_drift_m is not None
        and support_drift_m >= 0.08
    )
    audit.update(
        {
            "accepted": accepted,
            "reason": (
                "capture_time_depth_geometry_corroborates_object"
                if accepted
                else "online_geometry_contract_failed"
            ),
            "online_graph_path": str(online_path),
            "online_node_id": node_id,
            "capture_matches": capture_matches,
            "center_delta_m": center_delta_m,
            "online_support_surface_z": online_support_z,
            "finalized_support_surface_z": finalized_support_z,
            "support_surface_drift_m": support_drift_m,
            "online_parent_support_check": copy.deepcopy(online_check),
            "ground_truth_used": False,
        }
    )
    return accepted, audit


def add_child(nodes: dict[str, Any], parent_id: str, child_id: str) -> None:
    parent = nodes.get(parent_id)
    if isinstance(parent, dict):
        children = parent.setdefault("children", [])
        if child_id not in children:
            children.append(child_id)


def is_local_fine_node(node_id: str, node: Any) -> bool:
    return "::local::" in str(node_id) or (isinstance(node, dict) and node.get("source") == "local_fine_grained_image")


def edge_identity(edge: dict[str, Any]) -> tuple[str, str, str]:
    return (
        str(edge.get("child_id") or edge.get("target") or ""),
        str(edge.get("parent_id") or edge.get("source") or ""),
        str(edge.get("relation") or ""),
    )


def algorithm_verified_for_geometry_retry(obj: dict[str, Any]) -> bool:
    """Whether an excluded depth point has enough semantic evidence to defer.

    This is intentionally stricter than the normal local-object merge gate:
    the object must come from Qwen's full-image inventory, have a detector/SAM
    localization, and have an affirmative crop-level Qwen verification.
    """

    attributes = obj.get("attributes") if isinstance(obj.get("attributes"), dict) else {}
    verification = (
        attributes.get("mllm_verification")
        if isinstance(attributes.get("mllm_verification"), dict)
        else {}
    )
    try:
        verification_confidence = float(verification.get("confidence") or 0.0)
    except (TypeError, ValueError):
        return False
    return bool(
        attributes.get("proposal_group") == "inventory_confirmed"
        and str(attributes.get("semantic_source") or "").startswith("qwen_")
        and "groundingdino" in str(obj.get("source") or "")
        and verification.get("answer") is True
        and str(verification.get("status") or "") in {"verified", "corrected"}
        and np.isfinite(verification_confidence)
        and verification_confidence >= 0.80
    )


def build_local_fine_node(
    *,
    node_id: str,
    local_id: str,
    obj: dict[str, Any],
    parent_id: str,
    parent_relation: str,
    center: list[float],
    projection: dict[str, Any],
    capture_dir: Path,
) -> dict[str, Any]:
    extent = [0.06, 0.06, 0.08]
    return {
        "node_id": node_id,
        "object_id": local_id,
        "class_name": canonical_class_name(obj.get("class_name") or "object"),
        "parent_id": parent_id,
        "parent_relation": parent_relation,
        "children": [],
        "is_part": False,
        "center": center,
        "bbox_min": [
            center[0] - extent[0] * 0.5,
            center[1] - extent[1] * 0.5,
            center[2] - extent[2] * 0.5,
        ],
        "bbox_max": [
            center[0] + extent[0] * 0.5,
            center[1] + extent[1] * 0.5,
            center[2] + extent[2] * 0.5,
        ],
        "confidence": float(obj.get("confidence", 0.0)),
        "source": "local_fine_grained_image",
        "evidence": {
            "bbox_xyxy": obj.get("bbox_xyxy"),
            "center_xy": obj.get("center_xy"),
            "image_path": obj.get("image_path"),
            "capture_dir": str(capture_dir),
            "global_parent_id": parent_id,
            "projection": projection,
            "attributes": obj.get("attributes", {}),
        },
    }


def build_local_fine_edge(
    *,
    node_id: str,
    local_id: str,
    parent_id: str,
    parent_relation: str,
    confidence: float,
    capture_dir: Path,
) -> dict[str, Any]:
    return {
        "child_id": node_id,
        "parent_id": parent_id,
        "relation": parent_relation,
        "confidence": confidence,
        "evidence": {
            "source_stage": "local_fine_grained_image",
            "local_object_id": local_id,
            "no_intermediate_surface_node": True,
            "capture_dir": str(capture_dir),
        },
    }


def materialize_foundationpose_update_bundle(
    args: argparse.Namespace,
    *,
    capture_dir: Path,
    local_dir: Path,
    parent_id: str,
    detector_to_persistent_id: dict[str, str],
) -> dict[str, Any] | None:
    root_value = str(getattr(args, "foundationpose_update_dir", "") or "").strip()
    if not root_value or not detector_to_persistent_id:
        return None
    update_root = Path(root_value).expanduser().resolve()
    update_dir = update_root / capture_dir.name
    id_map_path = capture_dir / "foundationpose_object_id_map.json"
    write_json(id_map_path, detector_to_persistent_id)
    for name in ("rgb.png", "depth.png", "intrinsics.npy"):
        if not (capture_dir / name).is_file():
            raise FileNotFoundError(
                f"FoundationPose dynamic registration requires {capture_dir / name}"
            )
    command = [
        sys.executable,
        str(ROOT / "tools" / "prepare_g1_coke_targets_from_rgbd.py"),
        "--rgb",
        str(capture_dir / "rgb.png"),
        "--depth",
        str(capture_dir / "depth.png"),
        "--intrinsics",
        str(capture_dir / "intrinsics.npy"),
        "--output-dir",
        str(update_dir),
        "--local-scene-graph",
        str(local_dir / "local_scene_graph.json"),
        "--object-id-map-json",
        str(id_map_path),
        "--asset-registry",
        str(Path(args.foundationpose_asset_registry).expanduser().resolve()),
        "--asset-id",
        str(args.foundationpose_asset_id),
        "--parent-id",
        parent_id,
        "--minimum-objects",
        "1",
        "--maximum-objects",
        "32",
        "--minimum-confidence",
        str(max(0.0, float(args.local_min_confidence))),
    ]
    completed = subprocess.run(
        command,
        cwd=ROOT,
        text=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        check=False,
    )
    log_path = capture_dir / "foundationpose_update_bundle.log"
    log_path.write_text(completed.stdout, encoding="utf-8")
    if completed.returncode != 0:
        raise RuntimeError(
            "FoundationPose dynamic target bundle creation failed; see "
            f"{log_path}"
        )
    config_path = update_dir / "g1_coke_targets.json"
    if not config_path.is_file():
        raise FileNotFoundError(config_path)
    return {
        "target_config": str(config_path),
        "detector_to_foundationpose_object_id": detector_to_persistent_id,
        "registration_policy": "new_persistent_ids_only_service_side",
    }


def foundationpose_initial_health_ready(
    health: dict[str, Any],
    object_ids: list[str],
    *,
    minimum_states: int,
    consecutive_tracking_states: int,
) -> tuple[bool, dict[str, dict[str, Any]]]:
    """Require a sustained current track, not one transient map state."""

    registered = {
        str(value)
        for value in health.get("bootstrap_registered_object_ids") or []
    }
    counts = health.get("map_state_estimates_by_object") or {}
    latest = health.get("latest_tracking_state_by_object") or {}
    consecutive = health.get("consecutive_tracking_states_by_object") or {}
    per_object = {
        object_id: {
            "registered": object_id in registered,
            "map_state_count": int(counts.get(object_id) or 0),
            "latest_tracking_state": str(latest.get(object_id) or ""),
            "consecutive_tracking_states": int(consecutive.get(object_id) or 0),
        }
        for object_id in object_ids
    }
    ready = all(
        item["registered"]
        and item["map_state_count"] >= minimum_states
        and item["latest_tracking_state"] == "TRACKING"
        and item["consecutive_tracking_states"] >= consecutive_tracking_states
        for item in per_object.values()
    )
    return ready, per_object


def wait_foundationpose_initial_state(
    args: argparse.Namespace,
    *,
    update: dict[str, Any] | None,
    output_dir: Path,
    nav_goal: dict[str, Any],
    capture_dir: Path,
) -> dict[str, Any]:
    """Hold the viewpoint until every newly found can has a map-frame state."""

    if not isinstance(update, dict):
        return {"required": False, "reason": "no_new_coke_can_target"}
    mapping = update.get("detector_to_foundationpose_object_id") or {}
    object_ids = sorted({str(value) for value in mapping.values() if str(value)})
    if not object_ids:
        return {"required": False, "reason": "no_new_coke_can_target"}
    endpoint = str(getattr(args, "foundationpose_health_endpoint", "") or "").strip()
    required = bool(getattr(args, "require_foundationpose_initial_state", False))
    if not endpoint:
        if required:
            raise RuntimeError(
                "FoundationPose initial-state handshake is required but no health endpoint was configured"
            )
        return {
            "required": False,
            "reason": "health_endpoint_not_configured",
            "object_ids": object_ids,
        }
    write_inspection_hold(
        output_dir,
        required=True,
        phase="foundationpose_registration_and_first_map_state",
        nav_goal=nav_goal,
        capture_dir=capture_dir,
    )
    write_pipeline_status(
        output_dir,
        "waiting_for_foundationpose_initial_state",
        target_object=nav_goal.get("target_object"),
        foundationpose_object_ids=object_ids,
        foundationpose_health_endpoint=endpoint,
    )
    import zmq

    context = zmq.Context.instance()
    timeout = max(
        1.0, float(getattr(args, "foundationpose_initial_state_timeout_sec", 45.0))
    )
    deadline = time.monotonic() + timeout
    minimum_states = max(
        2, int(getattr(args, "foundationpose_initial_minimum_states", 10))
    )
    consecutive_tracking_states = max(
        2,
        int(
            getattr(
                args,
                "foundationpose_initial_consecutive_tracking_states",
                5,
            )
        ),
    )
    last_health: dict[str, Any] = {}
    while time.monotonic() < deadline:
        socket_ = context.socket(zmq.REQ)
        socket_.setsockopt(zmq.LINGER, 0)
        socket_.setsockopt(zmq.RCVTIMEO, 1000)
        socket_.setsockopt(zmq.SNDTIMEO, 1000)
        socket_.connect(endpoint)
        try:
            socket_.send(b"health")
            value = socket_.recv_json()
            if isinstance(value, dict):
                last_health = value
        except zmq.ZMQError:
            pass
        finally:
            socket_.close(linger=0)
        initialized, per_object = foundationpose_initial_health_ready(
            last_health,
            object_ids,
            minimum_states=minimum_states,
            consecutive_tracking_states=consecutive_tracking_states,
        )
        if initialized:
            return {
                "required": required,
                "ok": True,
                "object_ids": object_ids,
                "registered_object_ids": object_ids,
                "tracking_readiness_by_object": per_object,
                "minimum_map_states": minimum_states,
                "minimum_consecutive_tracking_states": (
                    consecutive_tracking_states
                ),
                "mesh_asset": str(args.foundationpose_asset_id),
                "synchronization": (
                    "sustained_current_tracking_published_before_viewpoint_release"
                ),
            }
        time.sleep(0.25)
    raise RuntimeError(
        "FoundationPose did not establish sustained current TRACKING for "
        + ",".join(object_ids)
        + "; last health="
        + json.dumps(last_health, ensure_ascii=False)[-2000:]
    )


def merge_total_graph(
    args: argparse.Namespace,
    output_dir: Path,
    graph_dir: Path,
    local_dir: Path,
    capture_dir: Path,
    nav_goal: dict[str, Any],
) -> Path:
    global_graph = load_json(graph_dir / "scene_graph.json")
    parent_id = resolve_parent_id(global_graph, graph_dir, nav_goal)
    nodes = copy.deepcopy(global_graph.get("nodes", {}))
    edges = copy.deepcopy(global_graph.get("edges", []))
    previous_path = output_dir / "total_scene_graph_latest.json"
    previous = load_json(previous_path, {})
    previous_nodes = previous.get("nodes", {}) if isinstance(previous.get("nodes"), dict) else {}
    previous_edges = previous.get("edges", []) if isinstance(previous.get("edges"), list) else []

    # The sensor-only global graph is rebuilt for every inspection. Preserve
    # prior independent full-image parent corrections across those rebuilds.
    for node_id, previous_node in previous_nodes.items():
        if node_id not in nodes or not isinstance(previous_node, dict):
            continue
        reconciliation = previous_node.get("semantic_reconciliation")
        if not isinstance(reconciliation, dict):
            continue
        if (
            reconciliation.get("status")
            == "verified_authoritative_reclassification"
            and reconciliation.get("ground_truth_used") is False
            and reconciliation.get("evidence_source")
            == "independent_target_support_crop_and_full_image_mllm"
        ):
            nodes[node_id]["class_name"] = previous_node.get(
                "class_name", nodes[node_id].get("class_name")
            )
            nodes[node_id]["semantic_reconciliation"] = copy.deepcopy(
                reconciliation
            )

    carried_local_ids: set[str] = set()
    for node_id, node in previous_nodes.items():
        if not is_local_fine_node(str(node_id), node):
            continue
        evidence = node.get("evidence", {}) if isinstance(node, dict) else {}
        previous_capture_dir = str(evidence.get("capture_dir") or "") if isinstance(evidence, dict) else ""
        if previous_capture_dir == str(capture_dir):
            continue
        parent = str(node.get("parent_id") or "") if isinstance(node, dict) else ""
        if parent and parent not in nodes and isinstance(previous_nodes.get(parent), dict):
            nodes[parent] = copy.deepcopy(previous_nodes[parent])
            for old_edge in previous_edges:
                if str(old_edge.get("child_id") or old_edge.get("target") or "") == parent:
                    edges.append(copy.deepcopy(old_edge))
        nodes[str(node_id)] = copy.deepcopy(node)
        carried_local_ids.add(str(node_id))
    for old_edge in previous_edges:
        child = str(old_edge.get("child_id") or old_edge.get("target") or "")
        if child in carried_local_ids:
            edges.append(copy.deepcopy(old_edge))

    deduplicated_edges: list[dict[str, Any]] = []
    seen_edges: set[tuple[str, str, str]] = set()
    for edge in edges:
        identity = edge_identity(edge)
        if identity in seen_edges:
            continue
        seen_edges.add(identity)
        deduplicated_edges.append(edge)
    edges = deduplicated_edges
    for node in nodes.values():
        if isinstance(node, dict):
            node["children"] = []
    for edge in edges:
        child_id = edge.get("child_id") or edge.get("target")
        parent_edge_id = edge.get("parent_id") or edge.get("source")
        if child_id and parent_edge_id:
            add_child(nodes, str(parent_edge_id), str(child_id))
    geometry_refresh_graph, geometry_refresh_audit = sanitize_fine_scene_graph(
        {
            "nodes": nodes,
            "edges": edges,
            "pending_fine_objects": copy.deepcopy(
                previous.get("pending_fine_objects")
                if isinstance(previous.get("pending_fine_objects"), list)
                else []
            ),
        }
    )
    nodes = geometry_refresh_graph["nodes"]
    edges = geometry_refresh_graph["edges"]
    pending_fine_objects = geometry_refresh_graph["pending_fine_objects"]
    local_graph = load_json(local_dir / "local_scene_graph.json")
    parent_node = nodes[parent_id]
    parent_verification = (
        local_graph.get("target_support_verification")
        if isinstance(local_graph.get("target_support_verification"), dict)
        else {}
    )
    if (
        parent_verification.get("passed") is True
        and parent_verification.get("status")
        == "verified_authoritative_reclassification"
        and parent_verification.get("authoritative_reclassification") is True
        and parent_verification.get("alternate_fixture_evidence_eligible") is True
    ):
        resolved_parent_class = canonical_class_name(
            parent_verification.get("resolved_label")
            or parent_verification.get("identified_label")
            or ""
        )
        allowed_parent_classes = set(split_names(args.allowed_parent_classes))
        if resolved_parent_class and (
            not allowed_parent_classes
            or resolved_parent_class in allowed_parent_classes
        ):
            previous_parent_class = canonical_class_name(
                parent_node.get("class_name") or ""
            )
            parent_node["class_name"] = resolved_parent_class
            parent_node["semantic_reconciliation"] = {
                "status": "verified_authoritative_reclassification",
                "previous_class_name": previous_parent_class,
                "resolved_class_name": resolved_parent_class,
                "confidence": parent_verification.get("confidence"),
                "evidence_source": parent_verification.get("evidence_source"),
                "report_path": parent_verification.get("report_path"),
                "ground_truth_used": False,
            }
    image_size = image_size_for_graph(local_graph)
    parent_class = canonical_class_name(parent_node.get("class_name", ""))
    parent_relation = "inside" if parent_class in CONTAINER_PARENTS else "on"
    if parent_relation == "on":
        backfill_parent_support_surface(parent_node, graph_dir, parent_id)
    candidate_local_objects: list[dict[str, Any]] = []
    dropped_local_objects: list[dict[str, Any]] = []
    class_min_confidence_overrides = load_local_min_confidence_overrides(
        getattr(args, "local_taxonomy", "")
    )
    for item in local_graph.get("objects", []):
        if not isinstance(item, dict):
            continue
        allowed, reason = local_object_allowed(
            item,
            args,
            image_size,
            parent_class=parent_class,
            class_min_confidence_overrides=class_min_confidence_overrides,
        )
        if allowed:
            candidate_local_objects.append(item)
        else:
            dropped_local_objects.append(
                {
                    "object_id": item.get("object_id"),
                    "class_name": item.get("class_name"),
                    "confidence": item.get("confidence"),
                    "reason": reason,
                }
            )
    # Geometry runs before the count prior.  Otherwise a high-confidence box
    # on a neighboring fixture could reserve the VLM-reported count, suppress
    # the real lower-confidence candidate, and then itself fail geometry.
    projected_candidates: list[dict[str, Any]] = []
    pending_node_ids = {
        str(item.get("node_id") or "")
        for item in pending_fine_objects
        if isinstance(item, dict)
    }
    for obj in candidate_local_objects:
        center, projection = estimate_center_3d(obj, capture_dir, parent_node, image_size)
        compatible, support_check = center_matches_parent_support(
            center,
            projection,
            parent_node,
            parent_relation,
            global_nodes=nodes,
            parent_id=parent_id,
            object_class=str(obj.get("class_name") or ""),
        )
        if not compatible:
            corroborated, corroboration = corroborate_with_online_capture_geometry(
                output_dir=output_dir,
                capture_dir=capture_dir,
                parent_id=parent_id,
                local_object_id=str(obj.get("object_id") or ""),
                object_class=str(obj.get("class_name") or ""),
                center=center,
                finalized_support_check=support_check,
            )
            support_check["online_capture_geometry_corroboration"] = corroboration
            if corroborated:
                compatible = True
                support_check["compatible"] = True
                support_check["vertical_ok"] = True
                support_check["reason"] = (
                    "capture_time_depth_geometry_corroboration"
                )
        projection["parent_support_check"] = support_check
        if not compatible:
            drop = {
                "object_id": obj.get("object_id"),
                "class_name": obj.get("class_name"),
                "confidence": obj.get("confidence"),
                "reason": str(
                    support_check.get("reason")
                    or "outside_global_parent_support_volume"
                ),
                "support_check": support_check,
            }
            if (
                support_check.get("reason") == "outside_parent_support_volume"
                and algorithm_verified_for_geometry_retry(obj)
            ):
                local_id = str(obj.get("object_id"))
                node_id = f"{parent_id}::local::{capture_dir.name}::{local_id}"
                pending_node = build_local_fine_node(
                    node_id=node_id,
                    local_id=local_id,
                    obj=obj,
                    parent_id=parent_id,
                    parent_relation=parent_relation,
                    center=center,
                    projection=projection,
                    capture_dir=capture_dir,
                )
                pending_edge = build_local_fine_edge(
                    node_id=node_id,
                    local_id=local_id,
                    parent_id=parent_id,
                    parent_relation=parent_relation,
                    confidence=float(obj.get("confidence", 0.0)),
                    capture_dir=capture_dir,
                )
                if node_id not in pending_node_ids:
                    pending_fine_objects.append(
                        {
                            "schema_version": "dream/pending_fine_geometry/v1",
                            "node_id": node_id,
                            "parent_id": parent_id,
                            "state": "awaiting_parent_geometry_update",
                            "reason": "parent_geometry_may_be_immature",
                            "first_deferred_capture": str(capture_dir),
                            "reevaluation_count": 0,
                            "latest_support_check": support_check,
                            "node": pending_node,
                            "edge": pending_edge,
                        }
                    )
                    pending_node_ids.add(node_id)
                drop["deferred_for_geometry_reevaluation"] = True
                drop["pending_node_id"] = node_id
            else:
                drop["deferred_for_geometry_reevaluation"] = False
            dropped_local_objects.append(drop)
            continue
        projected_candidates.append(
            {"object": obj, "center": center, "projection": projection}
        )

    compatible_objects = [item["object"] for item in projected_candidates]
    selected_objects, inventory_overflow_dropped = filter_weak_inventory_overflow(
        compatible_objects,
        minimum_relative_confidence=float(args.mllm_ambiguity_competitor_ratio),
    )
    dropped_local_objects.extend(inventory_overflow_dropped)
    selected_object_ids = {id(item) for item in selected_objects}
    local_objects: list[dict[str, Any]] = []
    current_capture_node_ids: list[str] = []
    detector_to_incoming_node_id: dict[str, str] = {}
    for projected in projected_candidates:
        obj = projected["object"]
        if id(obj) not in selected_object_ids:
            continue
        center = projected["center"]
        projection = projected["projection"]
        local_id = str(obj.get("object_id"))
        node_id = f"{parent_id}::local::{capture_dir.name}::{local_id}"
        local_objects.append(obj)
        current_capture_node_ids.append(node_id)
        detector_to_incoming_node_id[local_id] = node_id
        nodes[node_id] = build_local_fine_node(
            node_id=node_id,
            local_id=local_id,
            obj=obj,
            parent_id=parent_id,
            parent_relation=parent_relation,
            center=center,
            projection=projection,
            capture_dir=capture_dir,
        )
        add_child(nodes, parent_id, node_id)
        new_edge = build_local_fine_edge(
            node_id=node_id,
            local_id=local_id,
            parent_id=parent_id,
            parent_relation=parent_relation,
            confidence=float(obj.get("confidence", 0.0)),
            capture_dir=capture_dir,
        )
        if edge_identity(new_edge) not in {edge_identity(edge) for edge in edges}:
            edges.append(new_edge)
    nodes, edges, multiview_fusion_audit = fuse_current_capture_nodes(
        nodes,
        edges,
        current_node_ids=current_capture_node_ids,
        maximum_center_distance_m=float(
            getattr(args, "multiview_instance_merge_distance_m", 0.07)
        ),
    )
    incoming_to_persistent = {
        str(item.get("incoming_node_id")): str(item.get("persistent_node_id"))
        for item in multiview_fusion_audit.get("matches") or []
        if isinstance(item, dict)
    }
    detector_to_foundationpose_id: dict[str, str] = {}
    for detector_id, incoming_node_id in detector_to_incoming_node_id.items():
        persistent_node_id = incoming_to_persistent.get(
            incoming_node_id, incoming_node_id
        )
        foundationpose_id = "coke_can_" + hashlib.sha256(
            persistent_node_id.encode("utf-8")
        ).hexdigest()[:16]
        detector_to_foundationpose_id[detector_id] = foundationpose_id
        persistent_node = nodes.get(persistent_node_id)
        if isinstance(persistent_node, dict):
            persistent_node["foundationpose_object_id"] = foundationpose_id
    foundationpose_update = materialize_foundationpose_update_bundle(
        args,
        capture_dir=capture_dir,
        local_dir=local_dir,
        parent_id=parent_id,
        detector_to_persistent_id=detector_to_foundationpose_id,
    )
    for node in nodes.values():
        if isinstance(node, dict):
            node["children"] = []
    for edge in edges:
        child_id = edge.get("child_id") or edge.get("target")
        parent_edge_id = edge.get("parent_id") or edge.get("source")
        if child_id and parent_edge_id:
            add_child(nodes, str(parent_edge_id), str(child_id))
    previous_history = previous.get("inspection_history", []) if isinstance(previous.get("inspection_history"), list) else []
    inspection_history = list(previous_history)
    history_entry = {
        "capture_dir": str(capture_dir),
        "parent_id": parent_id,
        "local_scene_graph_path": str(local_dir / "local_scene_graph.json"),
        "local_objects_attached": len(local_objects),
        "parent_fixture_verification": local_graph.get(
            "target_support_verification", {}
        ),
        "created_at": datetime.now().isoformat(timespec="seconds"),
    }
    if not any(str(item.get("capture_dir")) == str(capture_dir) for item in inspection_history if isinstance(item, dict)):
        inspection_history.append(history_entry)
    prior_geometry_audit = (
        previous.get("fine_geometry_audit_history")
        if isinstance(previous.get("fine_geometry_audit_history"), list)
        else []
    )
    fine_geometry_audit_history = list(prior_geometry_audit)
    fine_geometry_audit_history.append(
        {
            "capture_dir": str(capture_dir),
            "parent_id": parent_id,
            "pre_merge_geometry_refresh": geometry_refresh_audit,
            "current_capture_drops": copy.deepcopy(dropped_local_objects),
            "pending_after_merge": len(pending_fine_objects),
            "created_at": datetime.now().isoformat(timespec="seconds"),
        }
    )
    cumulative_local_nodes = sum(1 for node_id, node in nodes.items() if is_local_fine_node(node_id, node))
    total = {
        "graph_id": f"g1_total_scene_graph::{output_dir.name}",
        "root_id": global_graph.get("root_id", "floor_0"),
        "created_at": datetime.now().isoformat(timespec="seconds"),
        "global_scene_graph_path": str(graph_dir / "scene_graph.json"),
        "local_scene_graph_path": str(local_dir / "local_scene_graph.json"),
        "capture_dir": str(capture_dir),
        "inspected_global_parent_id": parent_id,
        "parent_fixture_verification": local_graph.get(
            "target_support_verification", {}
        ),
        "navigation_goal": nav_goal,
        "inspection_history": inspection_history,
        "fine_geometry_audit_history": fine_geometry_audit_history,
        "multiview_fusion": multiview_fusion_audit,
        "foundationpose_dynamic_update": foundationpose_update,
        "pending_fine_objects": pending_fine_objects,
        "nodes": dict(sorted(nodes.items())),
        "edges": edges,
        "summary": {
            "global_nodes": len(global_graph.get("nodes", {})),
            "local_objects_attached": len(local_objects),
            "previous_local_objects_carried": len(carried_local_ids),
            "cumulative_local_objects": cumulative_local_nodes,
            "inspection_count": len(inspection_history),
            "local_objects_dropped_at_merge": len(dropped_local_objects),
            "pending_fine_geometry_objects": len(pending_fine_objects),
            "recovered_after_parent_geometry_update": int(
                (
                    geometry_refresh_audit.get("pending_geometry")
                    if isinstance(
                        geometry_refresh_audit.get("pending_geometry"), dict
                    )
                    else {}
                ).get("recovered_count", 0)
            ),
            "total_nodes": len(nodes),
            "total_edges": len(edges),
            "local_parent_policy": "inspected_parent_scoped_with_competing_global_support_rejection",
            "multiview_objects_matched": int(
                multiview_fusion_audit.get("matched_count", 0)
            ),
        },
        "local_merge_filter": {
            "dropped": dropped_local_objects,
            "drop_classes": sorted(split_names(args.local_drop_classes)),
            "keep_classes": sorted(split_names(args.local_keep_classes)),
            "focus_roi": args.focus_roi,
            "inventory_overflow_policy": {
                "expected_count_source": "whole_image_vlm_inventory_prior",
                "ranking_source": "local_detector_confidence",
                "minimum_relative_confidence": float(
                    args.mllm_ambiguity_competitor_ratio
                ),
                "geometry_checked_before_count_prior": True,
                "hard_count_cap": False,
            },
        },
    }
    total_dir = capture_dir / "total_scene_graph"
    write_json(total_dir / "total_scene_graph.json", total)
    write_total_html(total, total_dir / "total_scene_graph.html")
    write_total_3d_html(total, total_dir / "total_scene_graph_3d.html")
    write_json(previous_path, total)
    run_total_dir = output_dir / "total_scene_graph"
    write_json(run_total_dir / "total_scene_graph.json", total)
    write_total_html(total, run_total_dir / "total_scene_graph.html")
    write_total_3d_html(total, run_total_dir / "total_scene_graph_3d.html")
    return total_dir


def write_total_html(graph: dict[str, Any], path: Path) -> None:
    rows = []
    nodes = graph.get("nodes", {})
    for edge in graph.get("edges", []):
        child = edge.get("child_id") or edge.get("target")
        parent = edge.get("parent_id") or edge.get("source")
        rows.append(
            f"<tr><td>{child}</td><td>{nodes.get(child, {}).get('class_name', '')}</td>"
            f"<td>{edge.get('relation')}</td><td>{parent}</td><td>{nodes.get(parent, {}).get('class_name', '')}</td>"
            f"<td>{float(edge.get('confidence', 0.0)):.3f}</td></tr>"
        )
    html = f"""<!doctype html>
<html><head><meta charset="utf-8"><title>G1 Total Scene Graph</title>
<style>body{{font-family:Arial,sans-serif;margin:24px;background:#f7f8fa;color:#17212b}}table{{border-collapse:collapse;width:100%;background:white}}td,th{{border:1px solid #d9dee5;padding:7px 9px;text-align:left}}th{{background:#eef2f6}}.pill{{display:inline-block;background:#17212b;color:white;border-radius:999px;padding:4px 9px;margin-right:8px}}</style>
</head><body>
<h1>G1 Total Scene Graph</h1>
<p><span class="pill">nodes {len(nodes)}</span><span class="pill">edges {len(graph.get('edges', []))}</span><span class="pill">parent {graph.get('inspected_global_parent_id')}</span></p>
<p><a href="total_scene_graph_3d.html">Open 3D visualization</a></p>
<table><thead><tr><th>child</th><th>child class</th><th>relation</th><th>parent</th><th>parent class</th><th>confidence</th></tr></thead><tbody>{''.join(rows)}</tbody></table>
</body></html>"""
    path.write_text(html, encoding="utf-8")


def write_total_3d_html(graph: dict[str, Any], path: Path) -> None:
    try:
        import plotly.graph_objects as go
    except Exception:
        return
    nodes = graph.get("nodes", {})
    fig = go.Figure()
    global_x: list[float] = []
    global_y: list[float] = []
    global_z: list[float] = []
    global_text: list[str] = []
    local_x: list[float] = []
    local_y: list[float] = []
    local_z: list[float] = []
    local_text: list[str] = []
    for node_id, node in nodes.items():
        center = node.get("center")
        if not (isinstance(center, list) and len(center) >= 3):
            continue
        text = f"{node_id}<br>{node.get('class_name', '')}<br>conf={float(node.get('confidence', 0.0)):.3f}"
        target_lists = (local_x, local_y, local_z, local_text) if "::local::" in node_id else (global_x, global_y, global_z, global_text)
        target_lists[0].append(float(center[0]))
        target_lists[1].append(float(center[1]))
        target_lists[2].append(float(center[2]))
        target_lists[3].append(text)
    fig.add_trace(go.Scatter3d(x=global_x, y=global_y, z=global_z, mode="markers+text", text=[t.split("<br>")[0] for t in global_text], hovertext=global_text, hoverinfo="text", marker=dict(size=7, color="#2563eb"), name="global objects"))
    fig.add_trace(go.Scatter3d(x=local_x, y=local_y, z=local_z, mode="markers+text", text=[t.split("<br>")[0].split("::")[-1] for t in local_text], hovertext=local_text, hoverinfo="text", marker=dict(size=5, color="#dc2626", symbol="diamond"), name="local fine objects"))
    for edge in graph.get("edges", []):
        child = edge.get("child_id") or edge.get("target")
        parent = edge.get("parent_id") or edge.get("source")
        child_center = nodes.get(child, {}).get("center")
        parent_center = nodes.get(parent, {}).get("center")
        if not (isinstance(child_center, list) and isinstance(parent_center, list) and len(child_center) >= 3 and len(parent_center) >= 3):
            continue
        color = "#dc2626" if "::local::" in str(child) else "#64748b"
        fig.add_trace(go.Scatter3d(x=[parent_center[0], child_center[0]], y=[parent_center[1], child_center[1]], z=[parent_center[2], child_center[2]], mode="lines", line=dict(color=color, width=5), hovertext=f"{child} --{edge.get('relation')}--> {parent}", hoverinfo="text", showlegend=False))
    fig.update_layout(
        title="G1 Total Scene Graph 3D",
        scene=dict(xaxis_title="x", yaxis_title="y", zaxis_title="z", aspectmode="data"),
        margin=dict(l=0, r=0, b=0, t=42),
        legend=dict(itemsizing="constant"),
    )
    fig.write_html(path, include_plotlyjs=True, full_html=True, config={"scrollZoom": True, "displaylogo": False})


def mark_visited(output_dir: Path, nav_goal: dict[str, Any], capture_dir: Path) -> dict[str, Any]:
    object_id = inspection_target_id(nav_goal)
    if not object_id:
        return {"complete": False, "reason": "inspection_target_id_missing"}
    contract = nav_goal.get("multiview_inspection")
    if isinstance(contract, dict):
        progress_path = output_dir / "inspection_multiview_progress.json"
        progress, fixture_progress = register_inspection_view(
            load_inspection_progress(progress_path),
            fixture_id=object_id,
            multiview_contract=contract,
            capture_dir=str(capture_dir),
        )
        atomic_write_inspection_progress(progress_path, progress)
        complete = bool(fixture_progress.get("complete"))
    else:
        fixture_progress = {
            "complete": True,
            "completed_viewpoint_ids": ["single_view"],
            "combined_surface_coverage": 1.0,
            "required_combined_coverage": 1.0,
        }
        complete = True
    if complete:
        visited = load_visited_ids(output_dir)
        if object_id.lower() not in visited:
            with (output_dir / "inspection_visited_ids.txt").open("a", encoding="utf-8") as handle:
                handle.write(object_id + "\n")
    return fixture_progress


def write_pipeline_status(output_dir: Path, state: str, **details: Any) -> None:
    payload = {
        "state": state,
        "updated_at": datetime.now().isoformat(timespec="seconds"),
        **details,
    }
    write_json(output_dir / "fine_grained_inspection_status.json", payload)


def write_pipeline_completion(
    output_dir: Path,
    state: str,
    result: dict[str, Any],
) -> None:
    """Write a terminal inspection status without passing ``state`` twice.

    Completion results are also returned to callers and therefore retain a
    top-level ``state`` field.  ``write_pipeline_status`` already accepts the
    state as its second positional argument, so forwarding the result mapping
    unchanged would raise ``TypeError: multiple values for argument 'state'``
    after the expensive VLM and graph-merge work had succeeded.
    """

    details = dict(result)
    details.pop("state", None)
    write_pipeline_status(output_dir, state, **details)


def write_inspection_hold(
    output_dir: Path,
    *,
    required: bool,
    phase: str,
    nav_goal: dict[str, Any],
    capture_dir: Path | None = None,
) -> None:
    """Publish the manual-motion contract while fine mapping is in flight."""

    write_json(
        output_dir / "inspection_hold_latest.json",
        {
            "schema_version": "dream/g1_inspection_hold/v1",
            "updated_at": datetime.now().isoformat(timespec="seconds"),
            "hold_position_required": bool(required),
            "phase": phase,
            "target_object": nav_goal.get("target_object"),
            "capture_dir": str(capture_dir) if capture_dir is not None else "",
            "operator_instruction": (
                "Keep G1 stationary until this state becomes released."
                if required
                else "Fine graph is materialized; manual motion may resume."
            ),
        },
    )


def append_pipeline_history(output_dir: Path, payload: dict[str, Any]) -> None:
    record = {
        "recorded_at": datetime.now().isoformat(timespec="seconds"),
        **payload,
    }
    with (output_dir / "fine_grained_inspection_history.jsonl").open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(record, ensure_ascii=False) + "\n")


def make_capture_dir(output_dir: Path, nav_goal: dict[str, Any]) -> Path:
    target_id = inspection_target_id(nav_goal)
    safe_target = "".join(char if char.isalnum() or char in "-_" else "_" for char in target_id)
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    suffix = f"_{safe_target}" if safe_target else ""
    return output_dir / "local_captures" / f"{timestamp}{suffix}"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output-dir", required=True, help="Live G1 mapping OUT directory.")
    parser.add_argument(
        "--navigation-goal-file",
        default="navigation_goal_latest.json",
        help="Goal file relative to --output-dir; session navigation uses a reviewed-frame adapter file.",
    )
    parser.add_argument(
        "--operator-decision-file",
        default="",
        help=(
            "Optional JSONL operator decisions; matching continue events stop "
            "this worker from retrying a target without claiming completion."
        ),
    )
    parser.add_argument("--scene-graph-dir", required=True, help="REL directory or a specific auto scene graph directory.")
    parser.add_argument(
        "--relay-frame-dir",
        default="",
        help=(
            "Directory written by g1_rgbd_compressed_receiver.py; defaults to "
            "--output-dir for legacy launches."
        ),
    )
    parser.add_argument("--capture-dir", default="", help="Optional capture output directory.")
    parser.add_argument("--manual-image", default="", help="Use a manually captured RGB image and skip arrival/camera capture.")
    parser.add_argument("--manual-parent-id", default="", help="Global scene-graph node that supports/contains objects in --manual-image.")
    parser.add_argument("--local-scene-graph-json", default="", help="Reuse an existing local_scene_graph.json and skip detector execution.")
    parser.add_argument(
        "--allow-processed-target",
        action="store_true",
        help=(
            "Allow an already visited target only while deterministically replaying "
            "an immutable --local-scene-graph-json (used by zero-API reconciliation)."
        ),
    )
    parser.add_argument(
        "--retry-processed-target-once",
        default="",
        help=(
            "Explicit live retry target ID. It bypasses the visited marker for "
            "this process only and is cleared after one successful inspection."
        ),
    )
    parser.add_argument("--wait-until-arrived", action="store_true")
    parser.add_argument(
        "--startup-immediate",
        action="store_true",
        help=(
            "For a stationary session-local test, capture as soon as the live "
            "support target and synchronized RGB-D/pose are available. This "
            "bypasses navigation distance/yaw arrival, but not capture quality, "
            "depth, camera-pose, support-parent, VLM, or FoundationPose gates."
        ),
    )
    parser.add_argument("--wait-timeout-sec", type=float, default=600.0)
    parser.add_argument("--wait-poll-sec", type=float, default=2.0)
    parser.add_argument("--require-arrived", action="store_true")
    parser.add_argument("--arrival-distance-m", type=float, default=0.35)
    parser.add_argument("--arrival-yaw-deg", type=float, default=15.0)
    parser.add_argument(
        "--arrival-confirm-samples",
        type=int,
        default=3,
        help="Require this many distinct navigation-map samples inside the arrival gate.",
    )
    parser.add_argument(
        "--arrival-min-stable-sec",
        type=float,
        default=1.0,
        help="Minimum continuous low-motion dwell inside the arrival gate before capture.",
    )
    parser.add_argument(
        "--arrival-max-translation-speed-mps",
        type=float,
        default=0.08,
        help="Reject an otherwise in-tolerance arrival sample while the base is translating faster.",
    )
    parser.add_argument(
        "--arrival-max-yaw-speed-degps",
        type=float,
        default=8.0,
        help="Reject an otherwise in-tolerance arrival sample while the base is rotating faster.",
    )
    parser.add_argument("--mark-visited", action="store_true")
    parser.add_argument(
        "--continuous",
        action="store_true",
        help="Keep waiting for and processing new inspection targets after each successful merge.",
    )
    parser.add_argument(
        "--max-inspections",
        type=int,
        default=0,
        help="Stop continuous mode after this many successful inspections. 0 means unlimited.",
    )
    parser.add_argument(
        "--continuous-error-retry-sec",
        type=float,
        default=10.0,
        help="Delay before retrying a target after capture, recognition, or merge failure.",
    )
    parser.add_argument(
        "--allowed-parent-classes",
        default="table,fridge",
        help="Only inspect and attach local objects to these global parent classes.",
    )
    parser.add_argument("--disable-forced-capture", action="store_true", help="Use the latest mapping keyframe instead of requesting a fresh G1 burst.")
    parser.add_argument("--require-forced-capture", action="store_true", help="Fail instead of falling back when G1 capture control is unavailable.")
    parser.add_argument("--capture-control-host", default="10.11.32.162")
    parser.add_argument("--capture-control-port", type=int, default=56021)
    parser.add_argument("--capture-control-timeout-sec", type=float, default=3.0)
    parser.add_argument("--capture-settle-sec", type=float, default=0.8)
    parser.add_argument(
        "--post-inspection-hold-sec",
        type=float,
        default=0.0,
        help=(
            "Keep the arrived viewpoint locked for this many seconds after "
            "fine-graph materialization and the first FoundationPose map state."
        ),
    )
    parser.add_argument("--capture-burst-count", type=int, default=5)
    parser.add_argument("--capture-burst-interval-sec", type=float, default=0.20)
    parser.add_argument("--capture-burst-jpeg-quality", type=int, default=95)
    parser.add_argument("--capture-width", type=int, default=1920)
    parser.add_argument("--capture-height", type=int, default=1080)
    parser.add_argument(
        "--capture-min-width",
        type=int,
        default=640,
        help=(
            "Minimum accepted burst width. Capture width 0 requests native "
            "source resolution without disabling this quality gate."
        ),
    )
    parser.add_argument(
        "--capture-min-height",
        type=int,
        default=360,
        help=(
            "Minimum accepted burst height. Capture height 0 requests native "
            "source resolution without disabling this quality gate."
        ),
    )
    parser.add_argument("--capture-wait-timeout-sec", type=float, default=8.0)
    parser.add_argument("--capture-pose-wait-sec", type=float, default=5.0)
    parser.add_argument("--capture-pose-max-delta-sec", type=float, default=0.75)
    parser.add_argument("--capture-max-odom-delta-sec", type=float, default=0.30)
    parser.add_argument("--robot-config", default=str(ROOT / "configs/robots/g1_d435i.yaml"))
    parser.add_argument(
        "--require-capture-pose",
        action="store_true",
        help="Fail and retry instead of merging fine objects with an untrusted map-frame pose.",
    )
    parser.add_argument("--capture-min-valid-depth-ratio", type=float, default=0.05)
    parser.add_argument(
        "--evidence-recent-process-frames",
        type=int,
        default=12,
        help="Maximum nearby relay process frames considered beside the arrival burst.",
    )
    parser.add_argument(
        "--evidence-semantic-source-frames",
        type=int,
        default=12,
        help="Maximum coarse-fixture source observations considered beside the burst.",
    )
    parser.add_argument(
        "--evidence-vlm-context-frames",
        type=int,
        default=2,
        help="Maximum pose-diverse auxiliary RGBs used for VLM semantic cross-check only.",
    )
    parser.add_argument(
        "--evidence-min-target-area-ratio",
        type=float,
        default=0.004,
        help="Minimum projected fixture area for a historical/process frame to become the 3D primary.",
    )
    parser.add_argument(
        "--backend",
        default="ram_grounded_sam2",
        choices=["grounded_sam2", "ram_grounded_sam2", "qwen_grounded_sam2"],
    )
    parser.add_argument("--dovsg-root", default="/opt/dream-workspace/dovsg/DovSG")
    parser.add_argument("--ram-checkpoint", default="/opt/dream-workspace/dovsg/DovSG/checkpoints/recognize_anything/ram_swin_large_14m.pth")
    parser.add_argument("--ram-bert", default="bert-base-uncased")
    parser.add_argument("--siglip-version", default="base", choices=["base", "so400m"])
    parser.add_argument("--max-ram-classes", type=int, default=80)
    parser.add_argument("--grounding-max-classes-per-pass", type=int, default=0)
    parser.add_argument(
        "--local-classes",
        default="",
        help="Optional seed-class text file forwarded to the local detector.",
    )
    parser.add_argument("--local-taxonomy", default="", help="Optional YAML taxonomy forwarded to local class normalization.")
    parser.add_argument("--target-support-class", default="", help="Override the target support class inferred from the inspection goal.")
    parser.add_argument(
        "--target-support-bbox-xyxy",
        default="",
        help="Optional projected target support bbox for selecting one support anchor.",
    )
    parser.add_argument(
        "--target-support-center-uv",
        default="",
        help="Optional projected target center (u,v) used to disambiguate same-class anchors.",
    )
    parser.add_argument("--target-support-horizontal-margin-ratio", type=float, default=0.01)
    parser.add_argument("--require-target-support-anchor", action="store_true")
    parser.add_argument(
        "--allow-sensor-projected-support-vlm-fallback",
        action="store_true",
        help=(
            "When the localizer misses the parent, let an independent VLM "
            "verify the online sensor-projected footprint before inventory."
        ),
    )
    parser.add_argument("--target-support-min-projected-iou", type=float, default=0.10)
    parser.add_argument("--target-support-top-margin-ratio", type=float, default=0.10)
    parser.add_argument("--target-support-min-horizontal-containment", type=float, default=0.65)
    parser.add_argument("--inventory-support-upward-ratio", type=float, default=0.35)
    parser.add_argument("--inventory-support-horizontal-margin-ratio", type=float, default=0.02)
    parser.add_argument("--cross-class-nms-iou", type=float, default=0.85)
    parser.add_argument("--box-threshold", type=float, default=0.30)
    parser.add_argument("--text-threshold", type=float, default=0.30)
    parser.add_argument("--nms-iou", type=float, default=0.50)
    parser.add_argument("--local-min-confidence", type=float, default=0.18)
    parser.add_argument("--local-min-box-area-ratio", type=float, default=0.00015)
    parser.add_argument("--local-max-box-area-ratio", type=float, default=0.40)
    parser.add_argument("--local-drop-classes", default=DEFAULT_LOCAL_DROP_CLASSES)
    parser.add_argument("--local-keep-classes", default=DEFAULT_LOCAL_KEEP_CLASSES)
    parser.add_argument(
        "--multiview-instance-merge-distance-m",
        type=float,
        default=0.07,
        help=(
            "One-to-one map-frame center gate used only across different "
            "inspection captures; detections within one image are never merged."
        ),
    )
    parser.add_argument(
        "--foundationpose-update-dir",
        default="",
        help="Write exact-frame dynamic target bundles here after every successful view.",
    )
    parser.add_argument(
        "--foundationpose-asset-registry",
        default=str(ROOT / "configs/twin/assets.coke_can_demo.json"),
    )
    parser.add_argument("--foundationpose-asset-id", default="coke_can_v1")
    parser.add_argument(
        "--foundationpose-health-endpoint",
        default="",
        help="FoundationPose REP health endpoint used for the first map_T_object handshake.",
    )
    parser.add_argument(
        "--foundationpose-initial-state-timeout-sec", type=float, default=45.0
    )
    parser.add_argument(
        "--foundationpose-initial-minimum-states", type=int, default=10
    )
    parser.add_argument(
        "--foundationpose-initial-consecutive-tracking-states",
        type=int,
        default=5,
    )
    parser.add_argument(
        "--require-foundationpose-initial-state",
        action="store_true",
        help="Do not release the inspection viewpoint until every new can publishes map_T_object.",
    )
    parser.add_argument("--focus-roi", default="0.04,0.12,0.96,0.98")
    parser.add_argument("--require-center-in-focus-roi", action="store_true")
    parser.add_argument("--focus-min-overlap-ratio", type=float, default=0.15)
    parser.add_argument("--use-mllm-verify", action="store_true")
    parser.add_argument("--use-mllm-inventory", action="store_true")
    parser.add_argument("--mllm-inventory-model", default="")
    parser.add_argument("--mllm-inventory-max-extra-classes", type=int, default=12)
    parser.add_argument("--mllm-inventory-review-passes", type=int, default=0)
    parser.add_argument("--mllm-provider", default="deepseek")
    parser.add_argument("--mllm-model", default="deepseek-v4-pro")
    parser.add_argument("--mllm-api-key", default="")
    parser.add_argument("--mllm-base-url", default="")
    parser.add_argument("--mllm-confidence-threshold", type=float, default=0.55)
    parser.add_argument("--mllm-timeout-sec", type=int, default=90)
    parser.add_argument("--mllm-crop-padding", type=int, default=32)
    parser.add_argument("--mllm-max-objects", type=int, default=0)
    parser.add_argument("--mllm-drop-rejected", action="store_true")
    parser.add_argument("--mllm-drop-unverified", action="store_true")
    parser.add_argument("--mllm-accept-corrections", action="store_true")
    parser.add_argument("--mllm-correction-confidence-threshold", type=float, default=0.60)
    parser.add_argument("--mllm-verify-ambiguous-only", action="store_true")
    parser.add_argument("--mllm-ambiguity-detector-confidence", type=float, default=0.20)
    parser.add_argument("--mllm-ambiguity-competitor-ratio", type=float, default=0.80)
    parser.add_argument("--require-mllm-confirmed-for-merge", action="store_true")
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()
    if not math.isfinite(args.multiview_instance_merge_distance_m) or args.multiview_instance_merge_distance_m <= 0.0:
        parser.error("--multiview-instance-merge-distance-m must be positive and finite")
    return args


def run_single_inspection(
    args: argparse.Namespace,
    *,
    excluded_target_ids: set[str] | None = None,
) -> dict[str, Any]:
    output_dir = Path(args.output_dir).expanduser().resolve()
    scene_graph_root = Path(args.scene_graph_dir).expanduser().resolve()
    if args.manual_image:
        graph_dir = scene_graph_root if (scene_graph_root / "scene_graph.json").exists() else find_latest_scene_graph_dir(scene_graph_root)
        capture_dir = Path(args.capture_dir).expanduser().resolve() if args.capture_dir else output_dir / "local_captures" / datetime.now().strftime("%Y%m%d_%H%M%S_%f_manual")
        nav_goal, capture_info = prepare_manual_image_capture(args, capture_dir, graph_dir)
    else:
        write_pipeline_status(output_dir, "waiting_for_inspection_target")
        nav_goal = wait_for_inspection_goal(args, excluded_target_ids=excluded_target_ids)
        graph_dir = scene_graph_root if (scene_graph_root / "scene_graph.json").exists() else find_latest_scene_graph_dir(scene_graph_root)
        capture_dir = Path(args.capture_dir).expanduser().resolve() if args.capture_dir else make_capture_dir(output_dir, nav_goal)
        write_inspection_hold(
            output_dir,
            required=True,
            phase="arrival_stable_capture_pending",
            nav_goal=nav_goal,
            capture_dir=capture_dir,
        )
        write_pipeline_status(
            output_dir,
            "capturing",
            target_object=nav_goal.get("target_object"),
            capture_dir=str(capture_dir),
            scene_graph_dir=str(graph_dir),
        )
        capture_info = capture_best_arrival_frame(args, output_dir, capture_dir, nav_goal, graph_dir)
    if not args.manual_image:
        write_inspection_hold(
            output_dir,
            required=True,
            phase="recognition_and_graph_materialization",
            nav_goal=nav_goal,
            capture_dir=capture_dir,
        )
    write_pipeline_status(
        output_dir,
        "recognizing",
        target_object=nav_goal.get("target_object"),
        capture_dir=str(capture_dir),
        capture_source=capture_info.get("capture_source"),
    )
    if args.local_scene_graph_json:
        source_local_json = Path(args.local_scene_graph_json).expanduser().resolve()
        local_dir = capture_dir / "local_relation_reused"
        local_dir.mkdir(parents=True, exist_ok=True)
        shutil.copy2(source_local_json, local_dir / "local_scene_graph.json")
        for name in ("local_scene_graph_overlay.png", "local_scene_graph.html", "local_object_filter_report.json"):
            source = source_local_json.parent / name
            if source.exists():
                shutil.copy2(source, local_dir / name)
    else:
        local_dir = run_local_relation(args, capture_info, capture_dir)
    local_graph = load_json(local_dir / "local_scene_graph.json")
    parent_fixture_verification = validate_target_support_parent_verification(
        args,
        local_graph,
        {**capture_info, "navigation_goal": nav_goal},
    )
    write_pipeline_status(
        output_dir,
        "merging_total_graph",
        target_object=nav_goal.get("target_object"),
        capture_dir=str(capture_dir),
        local_scene_graph=str(local_dir / "local_scene_graph.json"),
        parent_fixture_verification=parent_fixture_verification,
    )
    total_dir = merge_total_graph(args, output_dir, graph_dir, local_dir, capture_dir, nav_goal)
    total_graph = load_json(total_dir / "total_scene_graph.json")
    total_summary = (
        total_graph.get("summary")
        if isinstance(total_graph.get("summary"), dict)
        else {}
    )
    local_objects_attached = int(total_summary.get("local_objects_attached") or 0)
    pending_fine_geometry_objects = int(
        total_summary.get("pending_fine_geometry_objects") or 0
    )
    cumulative_local_objects = int(total_summary.get("cumulative_local_objects") or 0)
    foundationpose_initialization = wait_foundationpose_initial_state(
        args,
        update=(
            total_graph.get("foundationpose_dynamic_update")
            if isinstance(total_graph, dict)
            else None
        ),
        output_dir=output_dir,
        nav_goal=nav_goal,
        capture_dir=capture_dir,
    )
    post_sync_hold_sec = max(0.0, float(args.post_inspection_hold_sec))
    post_sync_hold_started = time.monotonic()
    if not args.manual_image and post_sync_hold_sec > 0.0:
        write_inspection_hold(
            output_dir,
            required=True,
            phase="post_foundationpose_sync_dwell",
            nav_goal=nav_goal,
            capture_dir=capture_dir,
        )
        write_pipeline_status(
            output_dir,
            "post_foundationpose_sync_dwell",
            target_object=nav_goal.get("target_object"),
            capture_dir=str(capture_dir),
            requested_hold_sec=post_sync_hold_sec,
            foundationpose_initialization=foundationpose_initialization,
        )
        time.sleep(post_sync_hold_sec)
    post_sync_hold_actual_sec = max(
        0.0, time.monotonic() - post_sync_hold_started
    )
    # Advance the navigation queue only after the requested dwell.  The live
    # official-API bridge watches this progress file to select its next goal;
    # marking it before sleep allowed the second goal to be published while
    # FoundationPose/OmniGibson was still meant to hold the first viewpoint.
    inspection_progress = {"complete": False, "reason": "mark_visited_disabled"}
    if args.mark_visited:
        inspection_progress = mark_visited(output_dir, nav_goal, capture_dir)
    result = {
        "target_object_id": inspection_target_id(nav_goal),
        "target_object": nav_goal.get("target_object"),
        "capture_dir": str(capture_dir),
        "capture_quality_report": str(capture_dir / "capture_quality_report.json"),
        "local_scene_graph": str(local_dir / "local_scene_graph.json"),
        "local_html": str(local_dir / "local_scene_graph.html"),
        "total_scene_graph": str(total_dir / "total_scene_graph.json"),
        "total_html": str(total_dir / "total_scene_graph.html"),
        "total_3d_html": str(total_dir / "total_scene_graph_3d.html"),
        "cumulative_total_scene_graph": str(output_dir / "total_scene_graph_latest.json"),
        "cumulative_total_html": str(output_dir / "total_scene_graph" / "total_scene_graph.html"),
        "cumulative_total_3d_html": str(output_dir / "total_scene_graph" / "total_scene_graph_3d.html"),
        "parent_fixture_verification": parent_fixture_verification,
        "local_objects_attached": local_objects_attached,
        "pending_fine_geometry_objects": pending_fine_geometry_objects,
        "cumulative_local_objects": cumulative_local_objects,
        "foundationpose_initialization": foundationpose_initialization,
        "post_foundationpose_sync_hold": {
            "requested_sec": post_sync_hold_sec,
            "actual_sec": post_sync_hold_actual_sec,
            "completed": post_sync_hold_actual_sec + 1.0e-3 >= post_sync_hold_sec,
        },
        "inspection_progress": inspection_progress,
        "inspection_parent_complete": bool(inspection_progress.get("complete")),
    }
    if not args.manual_image:
        write_inspection_hold(
            output_dir,
            required=False,
            phase="released",
            nav_goal=nav_goal,
            capture_dir=capture_dir,
        )
    completion_state = (
        "inspection_completed"
        if local_objects_attached > 0
        else "inspection_completed_no_fine_objects"
    )
    result["state"] = completion_state
    write_pipeline_completion(output_dir, completion_state, result)
    append_pipeline_history(output_dir, {"event": completion_state, **result})
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return result


def main() -> None:
    args = parse_args()
    output_dir = Path(args.output_dir).expanduser().resolve()
    if args.allow_processed_target and not args.local_scene_graph_json:
        raise SystemExit(
            "--allow-processed-target requires --local-scene-graph-json so live VLM "
            "inspection cannot be repeated accidentally"
        )
    if args.continuous and (args.manual_image or args.local_scene_graph_json or args.capture_dir):
        raise SystemExit(
            "--continuous cannot be combined with --manual-image, --local-scene-graph-json, or a fixed --capture-dir"
        )
    if not args.continuous:
        run_single_inspection(args)
        return

    # Normal inspection is navigation-arrival triggered. A session-local
    # startup inspection has no meaningful global destination: its coordinate
    # frame is created by this FAST-LIO boot and the operator deliberately
    # starts with the camera already facing the support object. In that mode
    # keep the worker alive after the first target, but do not manufacture a
    # distance/yaw goal or compare against a startup pose that can move while
    # FAST-LIO settles.
    args.wait_until_arrived = True
    args.require_arrived = not bool(args.startup_immediate)
    args.mark_visited = True
    completed_ids: set[str] = set()
    completed_count = 0
    print("[local-inspect] continuous fine-grained inspection pipeline started", flush=True)
    while True:
        try:
            result = run_single_inspection(args, excluded_target_ids=completed_ids)
        except KeyboardInterrupt:
            write_inspection_hold(
                output_dir,
                required=False,
                phase="stopped",
                nav_goal={},
                capture_dir=None,
            )
            write_pipeline_status(
                output_dir,
                "stopped",
                completed_inspections=completed_count,
                reason="keyboard_interrupt",
            )
            print("[local-inspect] continuous pipeline stopped", flush=True)
            return
        except Exception as exc:
            error_payload = {
                "completed_inspections": completed_count,
                "error": repr(exc),
            }
            write_pipeline_status(
                output_dir,
                "error_retrying",
                **error_payload,
            )
            append_pipeline_history(output_dir, {"event": "inspection_error", **error_payload})
            current_goal = load_json(
                output_dir / str(args.navigation_goal_file), {}
            )
            write_inspection_hold(
                output_dir,
                required=False,
                phase="inspection_failed_released",
                nav_goal=current_goal,
                capture_dir=None,
            )
            print(f"[local-inspect] inspection failed; target remains pending: {exc!r}", file=sys.stderr, flush=True)
            time.sleep(max(0.2, float(args.continuous_error_retry_sec)))
            continue

        target_id = str(result.get("target_object_id") or "").strip()
        if (
            target_id
            and target_id.lower()
            == str(args.retry_processed_target_once or "").strip().lower()
        ):
            args.retry_processed_target_once = ""
        if target_id and bool(result.get("inspection_parent_complete")):
            completed_ids.add(target_id.lower())
        completed_count += 1
        if int(args.max_inspections) > 0 and completed_count >= int(args.max_inspections):
            write_inspection_hold(
                output_dir,
                required=False,
                phase="stopped",
                nav_goal={},
                capture_dir=None,
            )
            write_pipeline_status(
                output_dir,
                "stopped",
                completed_inspections=completed_count,
                reason="max_inspections_reached",
                last_result=result,
            )
            return


if __name__ == "__main__":
    main()
