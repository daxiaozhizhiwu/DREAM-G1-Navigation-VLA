#!/usr/bin/env python3
"""Tk operator console for supervised G1Pilot + SONIC navigation."""

from __future__ import annotations

import argparse
import json
import math
import os
import threading
import time
import tkinter as tk
from collections import deque
from dataclasses import dataclass, field
from pathlib import Path as FsPath
from tkinter import filedialog, messagebox, ttk

import numpy as np
import rclpy
from geometry_msgs.msg import PoseStamped, Twist
from nav_msgs.msg import OccupancyGrid, Odometry, Path
from rclpy.node import Node
from rclpy.qos import DurabilityPolicy, QoSProfile
from rclpy.executors import ExternalShutdownException
from sensor_msgs.msg import LaserScan
from std_msgs.msg import Bool, Float32, String

from .navigation.frame_utils import yaw_from_quaternion
from .navigation.editable_map import (
    EditableOccupancyMap,
    align_saved_map,
    apply_undo,
    editable_map_identity,
    load_editable_map,
    paint_occupancy,
    save_editable_map,
)


def occupied_world_points(
    data,
    *,
    width: int,
    height: int,
    resolution: float,
    origin_x: float,
    origin_y: float,
    origin_yaw: float = 0.0,
    occupied_threshold: int = 50,
    maximum_points: int = 6000,
) -> list[tuple[float, float]]:
    """Convert occupied grid cells to bounded world-frame display points."""
    width, height = int(width), int(height)
    resolution = float(resolution)
    if width <= 0 or height <= 0 or resolution <= 0.0:
        return []
    if len(data) != width * height:
        raise ValueError("occupancy grid dimensions do not match data length")
    if maximum_points <= 0:
        raise ValueError("maximum_points must be positive")
    occupied = [
        index
        for index, value in enumerate(data)
        if int(value) >= int(occupied_threshold)
    ]
    stride = max(1, int(math.ceil(len(occupied) / maximum_points)))
    cosine, sine = math.cos(origin_yaw), math.sin(origin_yaw)
    points = []
    for index in occupied[::stride]:
        local_x = (index % width + 0.5) * resolution
        local_y = (index // width + 0.5) * resolution
        points.append((
            origin_x + cosine * local_x - sine * local_y,
            origin_y + sine * local_x + cosine * local_y,
        ))
    return points


def occupancy_world_bounds(
    *,
    width: int,
    height: int,
    resolution: float,
    origin_x: float,
    origin_y: float,
    origin_yaw: float = 0.0,
) -> tuple[float, float, float, float]:
    """Return the axis-aligned world bounds of an occupancy grid."""
    cosine, sine = math.cos(origin_yaw), math.sin(origin_yaw)
    corners = []
    for local_x, local_y in (
        (0.0, 0.0),
        (width * resolution, 0.0),
        (0.0, height * resolution),
        (width * resolution, height * resolution),
    ):
        corners.append((
            origin_x + cosine * local_x - sine * local_y,
            origin_y + sine * local_x + cosine * local_y,
        ))
    xs, ys = zip(*corners)
    return min(xs), min(ys), max(xs), max(ys)


def world_to_canvas(
    projection: tuple[float, float, float, float, float],
    world_x: float,
    world_y: float,
) -> tuple[float, float]:
    """Project an absolute map coordinate into canvas pixels."""
    cx, cy, scale, width, height = projection
    if scale <= 0.0:
        raise ValueError("projection scale must be positive")
    return (
        width / 2.0 + (float(world_x) - cx) * scale,
        height / 2.0 - (float(world_y) - cy) * scale,
    )


def canvas_to_world(
    projection: tuple[float, float, float, float, float],
    canvas_x: float,
    canvas_y: float,
) -> tuple[float, float]:
    """Convert canvas pixels back to an absolute map coordinate."""
    cx, cy, scale, width, height = projection
    if scale <= 0.0:
        raise ValueError("projection scale must be positive")
    return (
        cx + (float(canvas_x) - width / 2.0) / scale,
        cy - (float(canvas_y) - height / 2.0) / scale,
    )


def zoom_projection_at_pointer(
    projection: tuple[float, float, float, float, float],
    *,
    pointer_x: float,
    pointer_y: float,
    factor: float,
) -> tuple[float, float, float]:
    """Zoom a canvas projection while keeping the pointed world cell fixed."""
    cx, cy, scale, width, height = projection
    if scale <= 0.0 or factor <= 0.0:
        raise ValueError("scale and zoom factor must be positive")
    world_x, world_y = canvas_to_world(
        projection, pointer_x, pointer_y)
    new_scale = scale * factor
    new_cx = world_x - (float(pointer_x) - width / 2.0) / new_scale
    new_cy = world_y + (float(pointer_y) - height / 2.0) / new_scale
    return new_cx, new_cy, new_scale


@dataclass
class ConsoleState:
    odom: tuple[float, float, float] | None = None
    odom_time: float | None = None
    cmd: tuple[float, float, float] = (0.0, 0.0, 0.0)
    cmd_time: float | None = None
    path: list[tuple[float, float]] = field(default_factory=list)
    path_time: float | None = None
    map_size: tuple[int, int, float] | None = None
    map_bounds: tuple[float, float, float, float] | None = None
    obstacle_points: list[tuple[float, float]] = field(default_factory=list)
    map_time: float | None = None
    map_mode: str = "live"
    scan_min: float | None = None
    scan_time: float | None = None
    localization_confidence: float | None = None
    localization_confidence_time: float | None = None
    localization_delay_ms: float | None = None
    goal_reached: bool = False
    navigation_state: str = "WAITING"
    localization_mode: str = "live_mapping"
    localization_valid: bool = False
    localization_navigation_ready: bool = False
    localization_reason: str = "标准导航模式"
    localization_map_id: str = ""
    localization_status_time: float | None = None
    trail: deque = field(default_factory=lambda: deque(maxlen=1000))


class OperatorNode(Node):
    """ROS-facing half of the console; GUI access is lock protected."""

    def __init__(
        self,
        profile: str,
        raw_map_topic: str | None = None,
        active_map_topic: str = "/g1pilot/navigation_map",
        goal_topic: str = "/g1pilot/goal",
        extended_localization: bool = False,
        localization_confidence_topic: str = "/localization_3d_confidence",
    ):
        super().__init__("g1pilot_operator_console")
        self.profile = profile
        self.extended_localization = bool(extended_localization)
        self.sim_ready_path = FsPath(
            f"/tmp/sonic_scene0033_nav_ready_{os.getuid()}")
        self.state = ConsoleState()
        self.lock = threading.Lock()
        self.estop = True
        self.armed = False
        self.events: deque[str] = deque(maxlen=200)
        self.raw_map_topic = raw_map_topic or (
            "/map" if profile == "sim" else "/g1_lidar_slam/map_nav"
        )
        self.active_map_topic = str(active_map_topic)
        self._raw_map: EditableOccupancyMap | None = None
        self._active_map: EditableOccupancyMap | None = None
        self._map_mode = "live"
        self._localization_mode = "live_mapping"
        self._localization_map_id = ""
        self._session_pose: tuple[float, float, float] | None = None
        self._last_extended_map_publish_time = 0.0
        self._undo_stack: deque[list[tuple[int, int, int]]] = deque(maxlen=100)
        self._edit_stroke: dict[int, tuple[int, int, int]] | None = None

        self.goal_pub = self.create_publisher(
            PoseStamped, str(goal_topic), 10)
        self.enable_pub = self.create_publisher(
            Bool, "/g1pilot/auto_enable", 10)
        self.estop_pub = self.create_publisher(
            Bool, "/g1pilot/emergency_stop", 10)
        self.cancel_pub = self.create_publisher(
            Bool, "/g1pilot/cancel", 10)

        self.create_subscription(
            Bool,
            "/g1pilot/emergency_stop_request",
            self._on_emergency_stop_request,
            10,
        )

        self.create_subscription(
            Odometry, "/lidar_odometry/pose_fixed", self._on_odom, 10)
        if self.extended_localization:
            self.create_subscription(
                Odometry,
                "/g1pilot/local/pose_fixed",
                self._on_session_odom,
                10,
            )
        self.create_subscription(
            Twist, "/g1pilot/cmd_vel", self._on_cmd, 10)
        self.create_subscription(Path, "/g1pilot/path", self._on_path, 10)
        map_qos = QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL)
        self.map_pub = self.create_publisher(
            OccupancyGrid, self.active_map_topic, map_qos)
        self.create_subscription(
            OccupancyGrid, self.raw_map_topic, self._on_map, map_qos)
        self.create_subscription(
            LaserScan, "/scan", self._on_scan, 10)
        self.create_subscription(
            Bool, "/g1pilot/goal_reached", self._on_goal_reached, 10)
        self.create_subscription(
            String, "/g1pilot/navigation_state",
            self._on_navigation_state, 10)
        self.create_subscription(
            Float32, str(localization_confidence_topic),
            self._on_localization_confidence, 10)
        self.create_subscription(
            Float32, "/localization_3d_delay_ms",
            self._on_localization_delay, 10)

        self.localization_mode_pub = None
        self.localization_map_id_pub = None
        if self.extended_localization:
            self.localization_mode_pub = self.create_publisher(
                String, "/g1pilot/map_localization_mode", map_qos)
            self.localization_map_id_pub = self.create_publisher(
                String, "/g1pilot/operator_map_id", map_qos)
            self.create_subscription(
                String,
                "/g1pilot/map_localization_status",
                self._on_map_localization_status,
                map_qos,
            )

        self.create_timer(0.10, self._heartbeat)
        self._event(
            f"{profile.upper()} 控制台启动；急停已锁定，运动未解锁；"
            f"地图 {self.raw_map_topic} -> {self.active_map_topic}。")
        if self.extended_localization:
            self._event(
                "同一上位机三模式已启用：实时建图、基准点对齐、"
                "固定地图自动重定位。")

    def _event(self, text: str) -> None:
        stamp = time.strftime("%H:%M:%S")
        with self.lock:
            self.events.append(f"[{stamp}] {text}")

    def _on_odom(self, msg: Odometry) -> None:
        p = msg.pose.pose.position
        q = msg.pose.pose.orientation
        pose = (
            float(p.x),
            float(p.y),
            yaw_from_quaternion(q.x, q.y, q.z, q.w),
        )
        now = time.monotonic()
        with self.lock:
            self.state.odom = pose
            self.state.odom_time = now
            if not self.state.trail or math.hypot(
                pose[0] - self.state.trail[-1][0],
                pose[1] - self.state.trail[-1][1],
            ) >= 0.01:
                self.state.trail.append(pose[:2])

    def _on_session_odom(self, msg: Odometry) -> None:
        q = msg.pose.pose.orientation
        with self.lock:
            self._session_pose = (
                float(msg.pose.pose.position.x),
                float(msg.pose.pose.position.y),
                yaw_from_quaternion(q.x, q.y, q.z, q.w),
            )

    def _on_cmd(self, msg: Twist) -> None:
        with self.lock:
            self.state.cmd = (
                float(msg.linear.x),
                float(msg.linear.y),
                float(msg.angular.z),
            )
            self.state.cmd_time = time.monotonic()

    def _on_path(self, msg: Path) -> None:
        with self.lock:
            self.state.path = [
                (float(p.pose.position.x), float(p.pose.position.y))
                for p in msg.poses
            ]
            self.state.path_time = time.monotonic()

    def _on_map(self, msg: OccupancyGrid) -> None:
        origin = msg.info.origin
        orientation = origin.orientation
        origin_yaw = yaw_from_quaternion(
            orientation.x,
            orientation.y,
            orientation.z,
            orientation.w,
        )
        incoming = EditableOccupancyMap(
            width=msg.info.width,
            height=msg.info.height,
            resolution=msg.info.resolution,
            origin_x=origin.position.x,
            origin_y=origin.position.y,
            origin_yaw=origin_yaw,
            data=np.asarray(msg.data, dtype=np.int16),
            frame_id=msg.header.frame_id or "map",
        )
        with self.lock:
            self._raw_map = incoming
            if self._map_mode != "live":
                return
            self._active_map = incoming.clone()
            self._update_map_state_locked()
        self._publish_active_map()

    def _update_map_state_locked(self) -> None:
        editable = self._active_map
        if editable is None:
            return
        self.state.map_size = (
            editable.width, editable.height, editable.resolution)
        self.state.map_time = time.monotonic()
        self.state.map_mode = self._map_mode
        self.state.map_bounds = occupancy_world_bounds(
            width=editable.width,
            height=editable.height,
            resolution=editable.resolution,
            origin_x=editable.origin_x,
            origin_y=editable.origin_y,
            origin_yaw=editable.origin_yaw,
        )
        self.state.obstacle_points = occupied_world_points(
            editable.data,
            width=editable.width,
            height=editable.height,
            resolution=editable.resolution,
            origin_x=editable.origin_x,
            origin_y=editable.origin_y,
            origin_yaw=editable.origin_yaw,
        )

    def _publish_active_map(self) -> None:
        with self.lock:
            if self._active_map is None:
                return
            editable = self._active_map.clone()
        message = OccupancyGrid()
        message.header.stamp = self.get_clock().now().to_msg()
        message.header.frame_id = editable.frame_id
        message.info.map_load_time = message.header.stamp
        message.info.resolution = editable.resolution
        message.info.width = editable.width
        message.info.height = editable.height
        message.info.origin.position.x = editable.origin_x
        message.info.origin.position.y = editable.origin_y
        message.info.origin.orientation.z = math.sin(editable.origin_yaw / 2.0)
        message.info.origin.orientation.w = math.cos(editable.origin_yaw / 2.0)
        message.data = editable.data.tolist()
        self.map_pub.publish(message)
        self._last_extended_map_publish_time = time.monotonic()

    def freeze_current_map(self) -> tuple[bool, str]:
        self.assert_estop("冻结地图编辑；急停已锁定。")
        with self.lock:
            if (
                self.extended_localization
                and self._localization_mode == "fixed_relocalization"
            ):
                return False, "固定地图已是静态副本，可直接编辑；无需冻结实时地图"
            if self._raw_map is None:
                return False, "尚未收到实时地图"
            self._active_map = self._raw_map.clone()
            if self.state.odom is not None:
                self._active_map.anchor_pose = tuple(self.state.odom)
            self._map_mode = "frozen"
            self._undo_stack.clear()
            self._update_map_state_locked()
        self._publish_active_map()
        self._event("已冻结当前地图；实时 SLAM 更新不再覆盖编辑副本。")
        return True, "当前地图已冻结，可开始编辑"

    def resume_live_map(self) -> tuple[bool, str]:
        self.assert_estop("切回实时地图；急停已锁定。")
        with self.lock:
            if self._raw_map is None:
                return False, "尚未收到实时地图"
            self._active_map = self._raw_map.clone()
            self._map_mode = "live"
            self._undo_stack.clear()
            self._update_map_state_locked()
            self._localization_mode = "live_mapping"
            self._localization_map_id = ""
        self._publish_localization_selection()
        self._publish_active_map()
        self._event("已切回实时地图，未保存的编辑副本已放弃。")
        return True, "已恢复实时地图"

    def set_alignment_anchor(self) -> tuple[bool, str]:
        self.assert_estop("设置地图对齐基准；急停已锁定。")
        with self.lock:
            if self._active_map is None or self._map_mode == "live":
                return False, "请先冻结当前地图"
            if self.state.odom is None:
                return False, "里程计尚未就绪"
            self._active_map.anchor_pose = tuple(self.state.odom)
            anchor = self._active_map.anchor_pose
        self._event(
            f"已记录对齐基准 X={anchor[0]:.3f}, Y={anchor[1]:.3f}, "
            f"Yaw={math.degrees(anchor[2]):.1f}°。")
        return True, "对齐基准已记录"

    def begin_map_stroke(self) -> tuple[bool, str]:
        with self.lock:
            if self._active_map is None or self._map_mode == "live":
                return False, "请先冻结当前地图"
            self._edit_stroke = {}
        return True, "READY"

    def paint_map(self, world_x, world_y, radius_m, occupied) -> None:
        with self.lock:
            if self._active_map is None or self._edit_stroke is None:
                return
            changes = paint_occupancy(
                self._active_map,
                world_x,
                world_y,
                radius_m,
                100 if occupied else 0,
            )
            for change in changes:
                self._edit_stroke.setdefault(change[0], change)

    def end_map_stroke(self) -> tuple[bool, str]:
        with self.lock:
            if self._edit_stroke is None:
                return False, "当前没有编辑操作"
            changes = list(self._edit_stroke.values())
            self._edit_stroke = None
            if not changes:
                return True, "画笔未修改任何地图格"
            self._undo_stack.append(changes)
            self._map_mode = "edited"
            if self._localization_mode == "fixed_relocalization":
                self._localization_map_id = editable_map_identity(
                    self._active_map, "edited-fixed")
            self._update_map_state_locked()
        self._publish_localization_selection()
        self._publish_active_map()
        self._event(f"地图画笔修改 {len(changes)} 格。")
        return True, f"已修改 {len(changes)} 格"

    def undo_map_edit(self) -> tuple[bool, str]:
        with self.lock:
            if self._active_map is None or not self._undo_stack:
                return False, "没有可撤销的地图修改"
            changes = self._undo_stack.pop()
            apply_undo(self._active_map, changes)
            if self._localization_mode == "fixed_relocalization":
                self._localization_map_id = editable_map_identity(
                    self._active_map, "edited-fixed")
            self._update_map_state_locked()
        self._publish_localization_selection()
        self._publish_active_map()
        self._event(f"已撤销 {len(changes)} 格地图修改。")
        return True, f"已撤销 {len(changes)} 格"

    def save_active_map(self, yaml_path) -> tuple[bool, str]:
        with self.lock:
            if self._active_map is None or self._map_mode == "live":
                return False, "请先冻结并检查地图"
            editable = self._active_map.clone()
        try:
            saved = save_editable_map(editable, yaml_path)
        except (OSError, ValueError, KeyError) as error:
            return False, str(error)
        self._event(f"已保存清理地图：{saved[0]}。")
        return True, f"已保存 {saved[0]}"

    def load_and_align_map(self, yaml_path) -> tuple[bool, str]:
        self.assert_estop("导入旧地图并对齐；急停已锁定。")
        with self.lock:
            current_pose = (
                self._session_pose
                if self.extended_localization
                else self.state.odom)
        if current_pose is None:
            return False, "里程计尚未就绪，无法对齐"
        try:
            loaded = load_editable_map(yaml_path)
            aligned = align_saved_map(loaded, current_pose)
        except (OSError, ValueError, KeyError, TypeError) as error:
            return False, str(error)
        aligned.frame_id = "map"
        with self.lock:
            self._active_map = aligned
            self._map_mode = "aligned"
            self._undo_stack.clear()
            self._update_map_state_locked()
            self._localization_mode = "anchor_alignment"
            self._localization_map_id = ""
        self._publish_localization_selection()
        self._publish_active_map()
        self._event(
            f"已导入并对齐地图 {yaml_path}；"
            f"当前机器人 X={current_pose[0]:.3f}, Y={current_pose[1]:.3f}, "
            f"Yaw={math.degrees(current_pose[2]):.1f}°。")
        return True, "地图已导入并对齐；解锁前请在 RViz 复核轮廓"

    def load_fixed_map(self, yaml_path) -> tuple[bool, str]:
        """Load a map without moving it; global localization moves the robot."""

        if not self.extended_localization:
            return False, "当前启动方式未启用固定地图自动重定位"
        self.assert_estop("导入固定地图；急停已锁定。")
        try:
            loaded = load_editable_map(yaml_path)
        except (OSError, ValueError, KeyError, TypeError) as error:
            return False, str(error)
        loaded.frame_id = "map"
        map_id = editable_map_identity(loaded, FsPath(yaml_path).stem)
        with self.lock:
            self._active_map = loaded
            self._map_mode = "fixed_relocalization"
            self._undo_stack.clear()
            self._localization_mode = "fixed_relocalization"
            self._localization_map_id = map_id
            self._update_map_state_locked()
        # The router transaction is mode -> map_id -> unchanged fixed map.
        self._publish_localization_selection()
        self._publish_active_map()
        self._event(
            f"已原坐标导入固定地图 {yaml_path}，map_id={map_id}；"
            "地图未移动，等待 RGB-D/LiDAR 全局重定位。")
        return True, "固定地图已导入且未移动；等待全局定位有效后再解锁"

    def _on_scan(self, msg: LaserScan) -> None:
        valid = [
            float(value) for value in msg.ranges
            if math.isfinite(value) and msg.range_min <= value <= msg.range_max
        ]
        with self.lock:
            self.state.scan_min = min(valid) if valid else None
            self.state.scan_time = time.monotonic()

    def _on_goal_reached(self, msg: Bool) -> None:
        with self.lock:
            self.state.goal_reached = bool(msg.data)
        if msg.data:
            self._event("目标已稳定到达；保持运动解锁，可继续发送下一目标。")

    def _on_navigation_state(self, msg: String) -> None:
        with self.lock:
            self.state.navigation_state = str(msg.data) or "UNKNOWN"

    def _on_localization_confidence(self, msg: Float32) -> None:
        with self.lock:
            self.state.localization_confidence = float(msg.data)
            self.state.localization_confidence_time = time.monotonic()

    def _on_localization_delay(self, msg: Float32) -> None:
        with self.lock:
            self.state.localization_delay_ms = float(msg.data)

    def _on_map_localization_status(self, msg: String) -> None:
        try:
            status = json.loads(msg.data)
        except (TypeError, ValueError, json.JSONDecodeError):
            self._event("地图定位状态不是有效 JSON，已忽略。")
            return
        with self.lock:
            self.state.localization_mode = str(
                status.get("mode") or self._localization_mode)
            self.state.localization_valid = bool(
                status.get("localization_valid", False))
            self.state.localization_navigation_ready = bool(
                status.get("ready", False))
            self.state.localization_reason = str(
                status.get("reason") or "等待地图定位状态")
            self.state.localization_map_id = str(
                status.get("map_id") or "")
            self.state.localization_status_time = time.monotonic()

    def _publish_localization_selection(self) -> None:
        if not self.extended_localization:
            return
        if self.localization_mode_pub is not None:
            self.localization_mode_pub.publish(
                String(data=self._localization_mode))
        if self._localization_map_id and self.localization_map_id_pub is not None:
            self.localization_map_id_pub.publish(
                String(data=self._localization_map_id))

    def _heartbeat(self) -> None:
        if not rclpy.ok():
            return
        self.enable_pub.publish(Bool(data=bool(self.armed and not self.estop)))
        self.estop_pub.publish(Bool(data=bool(self.estop)))
        self._publish_localization_selection()
        if (
            self.extended_localization
            and time.monotonic() - self._last_extended_map_publish_time >= 1.0
        ):
            # Mode, ID and map are separate transient-local topics. Repeating
            # only the selected map at low rate closes cross-topic startup
            # ordering races without returning to raw high-bandwidth clouds.
            self._publish_active_map()

    def _on_emergency_stop_request(self, msg: Bool) -> None:
        if msg.data:
            self.assert_estop("收到外部急停请求；急停已锁存。")

    def telemetry_ready(self) -> tuple[bool, str]:
        if self.profile == "sim" and not self.sim_ready_path.is_file():
            return False, "MuJoCo 控制链尚未完成握手"
        now = time.monotonic()
        with self.lock:
            odom_age = (
                math.inf if self.state.odom_time is None
                else now - self.state.odom_time
            )
            have_map = self.state.map_time is not None
            confidence = self.state.localization_confidence
            confidence_age = (
                math.inf
                if self.state.localization_confidence_time is None
                else now - self.state.localization_confidence_time
            )
            localization_valid = self.state.localization_valid
            localization_reason = self.state.localization_reason
            localization_status_age = (
                math.inf
                if self.state.localization_status_time is None
                else now - self.state.localization_status_time
            )
        if odom_age > 0.50:
            return False, "里程计缺失或超过 0.50 秒"
        if not have_map:
            return False, "地图尚未收到"
        if self.extended_localization:
            if localization_status_age > 0.50:
                return False, "地图/定位模式路由状态缺失或超过 0.50 秒"
            if not localization_valid:
                return False, localization_reason
        if self.profile == "fastlio":
            if confidence_age > 1.25:
                return False, "全局定位置信度缺失或超过 1.25 秒"
            if confidence is None or not math.isfinite(confidence):
                return False, "全局定位置信度无效"
            if confidence < 0.70:
                return False, f"全局定位置信度 {confidence:.3f} 低于 0.70"
        return True, "READY"

    def release_estop(self) -> tuple[bool, str]:
        ready, reason = self.telemetry_ready()
        if not ready:
            return False, reason
        self.armed = False
        self.estop = False
        self._heartbeat()
        self._event("急停已解除；仍处于未解锁状态。")
        return True, "急停已解除"

    def arm(self) -> tuple[bool, str]:
        ready, reason = self.telemetry_ready()
        if not ready:
            return False, reason
        if self.estop:
            return False, "请先解除急停"
        self.armed = True
        self._heartbeat()
        self._event("运动已解锁，操作员心跳开始。")
        return True, "运动已解锁"

    def assert_estop(self, reason: str = "操作员按下急停") -> None:
        self.armed = False
        self.estop = True
        self._heartbeat()
        self._event(reason)

    def cancel(self) -> None:
        self.cancel_pub.publish(Bool(data=True))
        self.assert_estop("目标已取消并锁定急停。")
        with self.lock:
            self.state.path = []

    def send_goal(
        self, x: float, y: float, yaw_deg: float, align_yaw: bool = True
    ) -> tuple[bool, str]:
        if self.estop or not self.armed:
            return False, "发送目标前必须解除急停并解锁运动"
        ready, reason = self.telemetry_ready()
        if not ready:
            self.assert_estop(f"遥测失效：{reason}；自动急停。")
            return False, reason
        if self.extended_localization:
            with self.lock:
                navigation_ready = self.state.localization_navigation_ready
                navigation_reason = self.state.localization_reason
            if not navigation_ready:
                return False, (
                    f"地图定位已有效，但导航门尚未接收解锁心跳："
                    f"{navigation_reason}；请稍候后重新发送目标")
        yaw = math.radians(float(yaw_deg))
        msg = PoseStamped()
        msg.header.stamp = self.get_clock().now().to_msg()
        msg.header.frame_id = "map"
        msg.pose.position.x = float(x)
        msg.pose.position.y = float(y)
        if align_yaw:
            msg.pose.orientation.z = math.sin(yaw / 2.0)
            msg.pose.orientation.w = math.cos(yaw / 2.0)
        else:
            msg.pose.orientation.x = 0.0
            msg.pose.orientation.y = 0.0
            msg.pose.orientation.z = 0.0
            msg.pose.orientation.w = 0.0
        self.goal_pub.publish(msg)
        with self.lock:
            self.state.goal_reached = False
        self._event(
            self._goal_event_text(x, y, yaw_deg, align_yaw))
        return True, "目标已发送"

    def _goal_event_text(
        self, x: float, y: float, yaw_deg: float, align_yaw: bool = True
    ) -> str:
        with self.lock:
            odom = self.state.odom
        distance_text = ""
        if odom is not None:
            distance = math.hypot(float(x) - odom[0], float(y) - odom[1])
            distance_text = f"，当前直线距离={distance:.3f} m"
        yaw_text = (
            f"yaw={yaw_deg:.1f}°"
            if align_yaw else "仅到达位置（不做最终 Yaw 调整）"
        )
        return (
            f"已发送 map 绝对目标：x={x:.3f}, y={y:.3f}, "
            f"{yaw_text}{distance_text}。"
        )

    def snapshot(self) -> tuple[ConsoleState, bool, bool, list[str]]:
        with self.lock:
            state = ConsoleState(
                odom=self.state.odom,
                odom_time=self.state.odom_time,
                cmd=self.state.cmd,
                cmd_time=self.state.cmd_time,
                path=list(self.state.path),
                path_time=self.state.path_time,
                map_size=self.state.map_size,
                map_bounds=self.state.map_bounds,
                obstacle_points=list(self.state.obstacle_points),
                map_time=self.state.map_time,
                map_mode=self.state.map_mode,
                scan_min=self.state.scan_min,
                scan_time=self.state.scan_time,
                localization_confidence=self.state.localization_confidence,
                localization_confidence_time=(
                    self.state.localization_confidence_time),
                localization_delay_ms=self.state.localization_delay_ms,
                goal_reached=self.state.goal_reached,
                navigation_state=self.state.navigation_state,
                localization_mode=self.state.localization_mode,
                localization_valid=self.state.localization_valid,
                localization_navigation_ready=(
                    self.state.localization_navigation_ready),
                localization_reason=self.state.localization_reason,
                localization_map_id=self.state.localization_map_id,
                localization_status_time=(
                    self.state.localization_status_time),
                trail=deque(self.state.trail, maxlen=1000),
            )
            events = list(self.events)
        return state, self.estop, self.armed, events


class OperatorConsole:
    BG = "#111827"
    PANEL = "#1f2937"
    TEXT = "#e5e7eb"
    MUTED = "#9ca3af"
    GREEN = "#22c55e"
    AMBER = "#f59e0b"
    RED = "#ef4444"
    BLUE = "#38bdf8"

    def __init__(self, node: OperatorNode):
        self.node = node
        self.root = tk.Tk()
        # Normalize oversized desktop DPI scaling. The console must remain
        # usable on the robot workstation's shorter displays.
        self.root.tk.call("tk", "scaling", 1.0)
        self.root.title("G1Pilot · SONIC 调试上位机")
        self.root.geometry("1180x760")
        self.root.minsize(900, 620)
        self.root.configure(bg=self.BG)
        self.root.protocol("WM_DELETE_WINDOW", self.close)
        self.last_event_count = 0
        self.canvas_projection = None
        self.canvas_zoom = 1.0
        self.canvas_center = None
        self.selected_goal = None
        self.map_stroke_active = False
        self.edit_enabled_var = tk.BooleanVar(value=False)
        self.brush_mode_var = tk.StringVar(value="擦除误障碍")
        self.brush_radius_var = tk.StringVar(value="0.15")
        self.absolute_pose_var = tk.StringVar(
            value="MAP 绝对坐标  X=--  Y=--  Yaw=--")
        self.localization_mode_var = tk.StringVar(
            value="地图定位模式：实时建图 / 当前会话里程计")
        self.localization_detail_var = tk.StringVar(
            value="定位路由：等待数据")
        self.status_vars = {
            key: tk.StringVar(value="--")
            for key in (
                "safety", "odom", "cmd", "map", "localization", "scan", "path")
        }
        self._configure_style()
        self._build()
        self.root.after(100, self.refresh)

    def _configure_style(self) -> None:
        style = ttk.Style()
        style.theme_use("clam")
        style.configure(".", background=self.BG, foreground=self.TEXT)
        style.configure(
            "Panel.TFrame", background=self.PANEL, relief="flat")
        style.configure(
            "TLabel", background=self.PANEL, foreground=self.TEXT,
            font=("Noto Sans CJK SC", 9))
        style.configure(
            "Title.TLabel", font=("Noto Sans CJK SC", 14, "bold"))
        style.configure(
            "Card.TLabel", font=("DejaVu Sans Mono", 9, "bold"))
        style.configure("TButton", padding=5, font=("Noto Sans CJK SC", 9))
        style.configure("Danger.TButton", background=self.RED, foreground="white")
        style.map("Danger.TButton", background=[("active", "#dc2626")])
        style.configure("Arm.TButton", background=self.GREEN, foreground="#052e16")
        style.map("Arm.TButton", background=[("active", "#16a34a")])
        style.configure("TEntry", fieldbackground="#0f172a", foreground=self.TEXT)

    def _build(self) -> None:
        header = ttk.Frame(self.root, style="Panel.TFrame", padding=10)
        header.pack(fill="x", padx=8, pady=(8, 4))
        ttk.Label(
            header, text="G1Pilot · SONIC 调试上位机",
            style="Title.TLabel").pack(side="left")
        ttk.Label(
            header,
            text=f"配置：{self.node.profile.upper()}  |  "
                 "连续目标无需重复解锁",
            foreground=self.MUTED).pack(side="right")
        ttk.Label(
            self.root,
            textvariable=self.absolute_pose_var,
            style="Card.TLabel",
            foreground=self.BLUE,
            anchor="center",
        ).pack(fill="x", padx=8, pady=(0, 3))

        cards = ttk.Frame(self.root, style="Panel.TFrame", padding=5)
        cards.pack(fill="x", padx=8, pady=3)
        for key, title in (
            ("safety", "安全状态"),
            ("odom", "里程计"),
            ("cmd", "速度命令"),
            ("map", "地图"),
            ("localization", "全局定位"),
            ("scan", "最近障碍"),
            ("path", "路径"),
        ):
            card = ttk.Frame(cards, style="Panel.TFrame", padding=4)
            card.pack(side="left", fill="x", expand=True)
            ttk.Label(card, text=title, foreground=self.MUTED).pack(anchor="w")
            ttk.Label(
                card, textvariable=self.status_vars[key],
                style="Card.TLabel").pack(anchor="w")

        body = ttk.Frame(self.root, style="Panel.TFrame")
        body.pack(fill="both", expand=True, padx=8, pady=3)
        left = ttk.Frame(body, style="Panel.TFrame", padding=8)
        left.pack(side="left", fill="both", expand=True)
        right_host = ttk.Frame(body, style="Panel.TFrame", width=340)
        right_host.pack(side="right", fill="y")
        right_host.pack_propagate(False)
        self.right_canvas = tk.Canvas(
            right_host,
            bg=self.PANEL,
            highlightthickness=0,
            width=320,
        )
        right_scrollbar = ttk.Scrollbar(
            right_host, orient="vertical", command=self.right_canvas.yview)
        self.right_canvas.configure(yscrollcommand=right_scrollbar.set)
        right_scrollbar.pack(side="right", fill="y")
        self.right_canvas.pack(side="left", fill="both", expand=True)
        right = ttk.Frame(self.right_canvas, style="Panel.TFrame", padding=8)
        self.right_window = self.right_canvas.create_window(
            (0, 0), window=right, anchor="nw")
        right.bind("<Configure>", self._configure_right_scroll)
        self.right_canvas.bind("<Configure>", self._resize_right_scroll)
        right.bind("<Enter>", self._enable_right_mousewheel)
        right.bind("<Leave>", self._disable_right_mousewheel)

        map_header = ttk.Frame(left, style="Panel.TFrame")
        map_header.pack(fill="x")
        ttk.Label(
            map_header, text="轨迹与规划路径", foreground=self.MUTED
        ).pack(side="left")
        ttk.Label(
            map_header, text="滚轮缩放（以鼠标位置为中心）",
            foreground=self.MUTED,
        ).pack(side="left", padx=(14, 0))
        ttk.Button(
            map_header, text="重置视图", command=self._reset_canvas_view
        ).pack(side="right")
        self.canvas = tk.Canvas(
            left, bg="#0b1220", highlightthickness=0, height=480)
        self.canvas.pack(fill="both", expand=True, pady=(8, 0))
        self.canvas.bind("<ButtonPress-1>", self._canvas_press)
        self.canvas.bind("<B1-Motion>", self._canvas_drag)
        self.canvas.bind("<ButtonRelease-1>", self._canvas_release)
        self.canvas.bind("<MouseWheel>", self._zoom_canvas)
        self.canvas.bind("<Button-4>", self._zoom_canvas)
        self.canvas.bind("<Button-5>", self._zoom_canvas)

        ttk.Label(right, text="目标点（map 绝对坐标，非相对位移）",
                  style="Card.TLabel").pack(anchor="w")
        goal = ttk.Frame(right, style="Panel.TFrame")
        goal.pack(fill="x", pady=10)
        self.goal_vars = {}
        for row, (key, label, default) in enumerate((
            ("x", "X / m", "0.0"),
            ("y", "Y / m", "0.0"),
            ("yaw", "Yaw / °", "0.0"),
        )):
            ttk.Label(goal, text=label).grid(
                row=row, column=0, sticky="w", padx=(0, 8), pady=4)
            var = tk.StringVar(value=default)
            self.goal_vars[key] = var
            ttk.Entry(goal, textvariable=var, width=16).grid(
                row=row, column=1, sticky="ew", pady=4)
        goal.columnconfigure(1, weight=1)

        self.align_yaw_var = tk.BooleanVar(value=False)
        ttk.Checkbutton(
            goal,
            text="到达后对齐 Yaw（默认关闭）",
            variable=self.align_yaw_var,
        ).grid(row=3, column=0, columnspan=2, sticky="w", pady=(7, 2))

        ttk.Button(
            right, text="发送绝对坐标目标", command=self.send_goal).pack(fill="x")
        ttk.Label(
            right,
            text=(
                "可在左侧障碍地图单击选择 X/Y。默认到位即完成；"
                "只有勾选后才使用 Yaw 做末端朝向调整。"
            ),
            foreground=self.MUTED,
            wraplength=300,
        ).pack(anchor="w", pady=(5, 0))
        ttk.Button(
            right, text="取消目标并停车", command=self.cancel).pack(
                fill="x", pady=(5, 8))

        # Keep the two normal release controls above map editing so they are
        # visible immediately even before the operator uses the scrollbar.
        ttk.Separator(right).pack(fill="x", pady=4)
        ttk.Label(
            right, text="安全控制", style="Card.TLabel").pack(
                anchor="w", pady=(4, 3))
        ttk.Button(
            right, text="1. 解除急停", command=self.release_estop).pack(
                fill="x", pady=2)
        ttk.Button(
            right, text="2. 解锁运动", command=self.arm,
            style="Arm.TButton").pack(fill="x", pady=2)
        ttk.Button(
            right, text="急  停", command=self.estop,
            style="Danger.TButton").pack(fill="x", ipady=5, pady=(6, 8))
        ttk.Label(
            right,
            text="解锁需要里程计 ≤ 0.50 s 且地图已收到。",
            foreground=self.MUTED, wraplength=290).pack(anchor="w")

        ttk.Separator(right).pack(fill="x", pady=4)
        ttk.Label(
            right, text="二维地图编辑与持久化",
            style="Card.TLabel").pack(anchor="w", pady=(6, 4))
        ttk.Label(
            right,
            textvariable=self.localization_mode_var,
            foreground=self.BLUE,
            wraplength=330,
        ).pack(anchor="w", pady=(0, 2))
        ttk.Label(
            right,
            textvariable=self.localization_detail_var,
            foreground=self.MUTED,
            wraplength=330,
        ).pack(anchor="w", pady=(0, 5))
        ttk.Checkbutton(
            right,
            text="启用画笔（启用后左键不再选目标）",
            variable=self.edit_enabled_var,
        ).pack(anchor="w", pady=2)
        brush = ttk.Frame(right, style="Panel.TFrame")
        brush.pack(fill="x", pady=3)
        ttk.Combobox(
            brush,
            textvariable=self.brush_mode_var,
            values=("擦除误障碍", "恢复障碍"),
            state="readonly",
            width=12,
        ).pack(side="left", fill="x", expand=True)
        ttk.Label(brush, text="半径/m").pack(side="left", padx=(8, 3))
        ttk.Entry(
            brush, textvariable=self.brush_radius_var, width=6).pack(side="left")
        map_buttons = ttk.Frame(right, style="Panel.TFrame")
        map_buttons.pack(fill="x", pady=3)
        for row, (text, command) in enumerate((
            ("冻结当前地图", self.freeze_map),
            ("记录对齐基准", self.set_map_anchor),
            ("撤销上一笔", self.undo_map),
            ("保存清理地图", self.save_map),
            ("旧图·基准点对齐", self.load_aligned_map),
            ("实时建图/恢复实时", self.resume_live_map),
        )):
            ttk.Button(map_buttons, text=text, command=command).grid(
                row=row // 2, column=row % 2, sticky="ew", padx=2, pady=2)
        map_buttons.columnconfigure(0, weight=1)
        map_buttons.columnconfigure(1, weight=1)
        if self.node.extended_localization:
            ttk.Button(
                right,
                text="固定地图·RGB-D/LiDAR 自动重定位",
                command=self.load_fixed_map,
            ).pack(fill="x", pady=(3, 3))
        ttk.Label(
            right,
            text="擦除只会把已占用格改为自由格，不会把未知区涂成可通行。"
                 "基准对齐要求机器人回到保存位置；固定地图模式绝不移动地图，"
                 "必须等待重定位有效。",
            foreground=self.MUTED,
            wraplength=330,
        ).pack(anchor="w", pady=(3, 8))

        log_panel = ttk.Frame(self.root, style="Panel.TFrame", padding=6)
        log_panel.pack(fill="x", padx=8, pady=(3, 8))
        ttk.Label(log_panel, text="事件记录", foreground=self.MUTED).pack(
            anchor="w")
        self.log = tk.Text(
            log_panel, height=4, bg="#0b1220", fg=self.TEXT,
            insertbackground=self.TEXT, relief="flat",
            font=("Noto Sans Mono CJK SC", 9), state="disabled")
        self.log.pack(fill="x", pady=(6, 0))

    def _configure_right_scroll(self, _event=None) -> None:
        self.right_canvas.configure(scrollregion=self.right_canvas.bbox("all"))

    def _resize_right_scroll(self, event) -> None:
        self.right_canvas.itemconfigure(self.right_window, width=event.width)

    def _scroll_right(self, event) -> None:
        if getattr(event, "num", None) == 4:
            steps = -1
        elif getattr(event, "num", None) == 5:
            steps = 1
        else:
            delta = int(getattr(event, "delta", 0))
            steps = -int(delta / 120) if delta else 0
        if steps:
            self.right_canvas.yview_scroll(steps, "units")

    def _enable_right_mousewheel(self, _event=None) -> None:
        self.root.bind_all("<MouseWheel>", self._scroll_right)
        self.root.bind_all("<Button-4>", self._scroll_right)
        self.root.bind_all("<Button-5>", self._scroll_right)

    def _disable_right_mousewheel(self, _event=None) -> None:
        self.root.unbind_all("<MouseWheel>")
        self.root.unbind_all("<Button-4>")
        self.root.unbind_all("<Button-5>")

    def _reset_canvas_view(self) -> None:
        self.canvas_zoom = 1.0
        self.canvas_center = None

    def _zoom_canvas(self, event) -> str:
        if self.canvas_projection is None:
            return "break"
        if getattr(event, "num", None) == 4:
            direction = 1
        elif getattr(event, "num", None) == 5:
            direction = -1
        else:
            delta = int(getattr(event, "delta", 0))
            direction = 1 if delta > 0 else -1 if delta < 0 else 0
        if direction == 0:
            return "break"
        old_zoom = self.canvas_zoom
        new_zoom = min(20.0, max(0.5, old_zoom * (1.20 ** direction)))
        if math.isclose(new_zoom, old_zoom):
            return "break"
        factor = new_zoom / old_zoom
        cx, cy, _new_scale = zoom_projection_at_pointer(
            self.canvas_projection,
            pointer_x=event.x,
            pointer_y=event.y,
            factor=factor,
        )
        self.canvas_zoom = new_zoom
        self.canvas_center = (cx, cy)
        return "break"

    @staticmethod
    def _age(timestamp: float | None) -> float:
        return math.inf if timestamp is None else time.monotonic() - timestamp

    def refresh(self) -> None:
        if not rclpy.ok():
            self.root.destroy()
            return
        state, estop, armed, events = self.node.snapshot()
        ready, ready_reason = self.node.telemetry_ready()
        if estop:
            safety = "急停锁定"
        elif armed:
            safety = "已解锁"
        else:
            safety = "待解锁"
        self.status_vars["safety"].set(safety)
        if state.odom is None:
            self.status_vars["odom"].set("无数据")
            self.absolute_pose_var.set(
                "MAP 绝对坐标  X=--  Y=--  Yaw=--")
        else:
            x, y, yaw = state.odom
            self.status_vars["odom"].set(
                f"X={x:+.3f}  Y={y:+.3f}  {math.degrees(yaw):+.1f}° "
                f"({self._age(state.odom_time):.2f}s)")
            self.absolute_pose_var.set(
                f"MAP 绝对坐标  X={x:+.3f} m   Y={y:+.3f} m   "
                f"Yaw={math.degrees(yaw):+.1f}°")
        self.status_vars["cmd"].set(
            f"{state.cmd[0]:+.2f} m/s  {state.cmd[2]:+.2f} rad/s")
        self.status_vars["map"].set(
            "无数据" if state.map_size is None
            else f"{state.map_size[0]}×{state.map_size[1]} "
                 f"@{state.map_size[2]:.2f}m {state.map_mode}")
        mode_labels = {
            "live_mapping": "实时建图 / 当前会话里程计",
            "anchor_alignment": "旧地图 / 人工基准点对齐",
            "fixed_relocalization": "固定地图 / RGB-D+LiDAR 自动重定位",
        }
        mode_label = mode_labels.get(
            state.localization_mode, state.localization_mode)
        self.localization_mode_var.set(f"地图定位模式：{mode_label}")
        if self.node.extended_localization:
            validity = "定位有效" if state.localization_valid else "定位无效"
            readiness = (
                "可接收目标"
                if state.localization_navigation_ready
                else "禁止目标")
            map_id = (
                f"  ID={state.localization_map_id}"
                if state.localization_map_id else "")
            self.localization_detail_var.set(
                f"{validity} · {readiness} · {state.localization_reason}"
                f"{map_id}")
        else:
            self.localization_detail_var.set("标准导航模式（原功能不变）")
        if state.localization_confidence is None:
            localization = "无数据"
        else:
            delay = (
                "--" if state.localization_delay_ms is None
                else f"{state.localization_delay_ms:.0f}ms")
            localization = (
                f"{state.localization_confidence:.3f}  {delay} "
                f"({self._age(state.localization_confidence_time):.2f}s)")
        self.status_vars["localization"].set(localization)
        self.status_vars["scan"].set(
            "无数据" if state.scan_min is None
            else f"{state.scan_min:.2f} m")
        path_summary = "已到达" if state.goal_reached else f"{len(state.path)} 点"
        self.status_vars["path"].set(
            f"{path_summary}  {state.navigation_state}")

        self._draw(state)
        if len(events) != self.last_event_count:
            self.log.configure(state="normal")
            self.log.delete("1.0", "end")
            self.log.insert("end", "\n".join(events[-40:]))
            self.log.see("end")
            self.log.configure(state="disabled")
            self.last_event_count = len(events)
        if not ready and armed:
            self.node.assert_estop(f"遥测失效：{ready_reason}；自动急停。")
        self.root.after(100, self.refresh)

    def _draw(self, state: ConsoleState) -> None:
        c = self.canvas
        c.delete("all")
        width = max(c.winfo_width(), 100)
        height = max(c.winfo_height(), 100)
        points = list(state.trail) + list(state.path)
        if state.map_bounds is not None:
            min_x, min_y, max_x, max_y = state.map_bounds
            points.extend(((min_x, min_y), (max_x, max_y)))
        if state.odom:
            points.append(state.odom[:2])
        if not points:
            self.canvas_projection = None
            c.create_text(
                width / 2, height / 2, text="等待里程计与路径",
                fill=self.MUTED)
            return
        xs, ys = zip(*points)
        auto_cx = (min(xs) + max(xs)) / 2.0
        auto_cy = (min(ys) + max(ys)) / 2.0
        span = max(max(xs) - min(xs), max(ys) - min(ys), 1.0) * 1.35
        scale = min(width, height) / span * self.canvas_zoom
        if self.canvas_center is None:
            cx, cy = auto_cx, auto_cy
        else:
            cx, cy = self.canvas_center

        self.canvas_projection = (cx, cy, scale, width, height)

        def xy(point):
            return world_to_canvas(
                self.canvas_projection, point[0], point[1])

        view_width = width / scale
        view_height = height / scale
        min_view_x, max_view_x = cx - view_width / 2, cx + view_width / 2
        min_view_y, max_view_y = cy - view_height / 2, cy + view_height / 2
        step = max(0.25, 50.0 / max(scale, 1.0))
        gx = math.floor(min_view_x / step) * step
        while gx <= max_view_x:
            px, _ = xy((gx, cy))
            c.create_line(px, 0, px, height, fill="#172033")
            gx += step
        gy = math.floor(min_view_y / step) * step
        while gy <= max_view_y:
            _, py = xy((cx, gy))
            c.create_line(0, py, width, py, fill="#172033")
            gy += step
        if min_view_x <= 0.0 <= max_view_x:
            axis_x, _ = xy((0.0, cy))
            c.create_line(axis_x, 0, axis_x, height, fill="#ef4444", width=2)
            c.create_text(
                axis_x + 5, 18, anchor="nw", text="Y / map",
                fill="#ef4444")
        if min_view_y <= 0.0 <= max_view_y:
            _, axis_y = xy((cx, 0.0))
            c.create_line(0, axis_y, width, axis_y, fill="#22c55e", width=2)
            c.create_text(
                width - 8, axis_y - 5, anchor="se", text="X / map",
                fill="#22c55e")
        obstacle_radius = max(1.0, min(3.0, 0.45 * scale * (
            state.map_size[2] if state.map_size else 0.05)))
        for obstacle in state.obstacle_points:
            px, py = xy(obstacle)
            if -3 <= px <= width + 3 and -3 <= py <= height + 3:
                c.create_rectangle(
                    px - obstacle_radius,
                    py - obstacle_radius,
                    px + obstacle_radius,
                    py + obstacle_radius,
                    fill="#ef4444",
                    outline="",
                )
        trail = [coord for point in state.trail for coord in xy(point)]
        if len(trail) >= 4:
            c.create_line(*trail, fill=self.BLUE, width=2)
        path = [coord for point in state.path for coord in xy(point)]
        if len(path) >= 4:
            c.create_line(*path, fill=self.AMBER, width=3, dash=(7, 4))
        if state.path:
            px, py = xy(state.path[-1])
            c.create_oval(
                px - 6, py - 6, px + 6, py + 6,
                fill=self.GREEN, outline="")
        if self.selected_goal is not None:
            px, py = xy(self.selected_goal)
            c.create_line(
                px - 8, py, px + 8, py, fill=self.BLUE, width=2)
            c.create_line(
                px, py - 8, px, py + 8, fill=self.BLUE, width=2)
        if state.odom:
            px, py = xy(state.odom[:2])
            yaw = state.odom[2]
            length = 18
            c.create_oval(
                px - 6, py - 6, px + 6, py + 6,
                fill=self.BLUE, outline="white")
            c.create_line(
                px, py, px + length * math.cos(yaw),
                py - length * math.sin(yaw),
                fill="white", width=3, arrow="last")
        c.create_text(
            10, 10, anchor="nw",
            text=(
                f"中心 ({cx:.2f}, {cy:.2f})  "
                f"可视范围 {max(view_width, view_height):.2f} m  "
                f"缩放 {self.canvas_zoom:.2f}×"
            ),
            fill=self.MUTED)

    def _canvas_to_world(self, event):
        if self.canvas_projection is None:
            return None
        try:
            return canvas_to_world(
                self.canvas_projection, event.x, event.y)
        except ValueError:
            return None

    def _select_goal_from_canvas(self, event) -> None:
        point = self._canvas_to_world(event)
        if point is None:
            return
        x, y = point
        self.goal_vars["x"].set(f"{x:.3f}")
        self.goal_vars["y"].set(f"{y:.3f}")
        self.selected_goal = (x, y)

    def _brush_radius(self):
        radius = float(self.brush_radius_var.get())
        if not math.isfinite(radius) or not 0.03 <= radius <= 1.0:
            raise ValueError
        return radius

    def _canvas_press(self, event) -> None:
        if not self.edit_enabled_var.get():
            self._select_goal_from_canvas(event)
            return
        try:
            self._brush_radius()
        except ValueError:
            messagebox.showwarning(
                "画笔半径无效",
                "画笔半径必须在 0.03–1.00 m 之间。",
                parent=self.root,
            )
            return
        ok, text = self.node.begin_map_stroke()
        if not ok:
            self._show_result(ok, text)
            return
        self.map_stroke_active = True
        self._paint_canvas_event(event)

    def _canvas_drag(self, event) -> None:
        if self.map_stroke_active:
            self._paint_canvas_event(event)

    def _paint_canvas_event(self, event) -> None:
        point = self._canvas_to_world(event)
        if point is None:
            return
        self.node.paint_map(
            point[0],
            point[1],
            self._brush_radius(),
            self.brush_mode_var.get() == "恢复障碍",
        )

    def _canvas_release(self, _event) -> None:
        if not self.map_stroke_active:
            return
        self.map_stroke_active = False
        self._show_result(*self.node.end_map_stroke())

    def freeze_map(self) -> None:
        self._show_result(*self.node.freeze_current_map())

    def resume_live_map(self) -> None:
        if not messagebox.askyesno(
            "恢复实时地图",
            "未保存的地图修改将被放弃，确定继续吗？",
            parent=self.root,
        ):
            return
        self.edit_enabled_var.set(False)
        self._show_result(*self.node.resume_live_map())

    def set_map_anchor(self) -> None:
        if not messagebox.askyesno(
            "记录对齐基准",
            "请确认机器人已静止，且当前位置与朝向可在下次启动时精确复现。\n\n"
            "是否将当前绝对位姿记为对齐基准？",
            parent=self.root,
        ):
            return
        self._show_result(*self.node.set_alignment_anchor())

    def undo_map(self) -> None:
        self._show_result(*self.node.undo_map_edit())

    @staticmethod
    def _saved_map_directory() -> FsPath:
        configured = os.environ.get("G1PILOT_SAVED_MAP_DIR", "").strip()
        if configured:
            return FsPath(configured).expanduser().resolve()
        return (FsPath.home() / "g1pilot_saved_maps").resolve()

    def save_map(self) -> None:
        default_directory = self._saved_map_directory()
        default_directory.mkdir(parents=True, exist_ok=True)
        path = filedialog.asksaveasfilename(
            parent=self.root,
            title="保存清理后的导航地图",
            initialdir=str(default_directory),
            initialfile=time.strftime("g1_clean_map_%Y%m%d_%H%M%S.yaml"),
            defaultextension=".yaml",
            filetypes=(("Nav2 map", "*.yaml"),),
        )
        if not path:
            return
        ok, text = self.node.save_active_map(path)
        self._show_result(ok, text)
        if ok:
            messagebox.showinfo("地图已保存", text, parent=self.root)

    def load_aligned_map(self) -> None:
        default_directory = self._saved_map_directory()
        path = filedialog.askopenfilename(
            parent=self.root,
            title="选择要导入的清理地图",
            initialdir=str(default_directory),
            filetypes=(("Nav2 map", "*.yaml"),),
        )
        if not path:
            return
        if not messagebox.askyesno(
            "确认物理对齐",
            "导入会立即锁定急停。\n\n"
            "必须先将机器人放在保存地图时记录的同一物理基准点，"
            "并保持相同朝向。如果位置或朝向不一致，整张地图都会错位。\n\n"
            "已确认实体对齐，继续导入吗？",
            parent=self.root,
        ):
            return
        self.edit_enabled_var.set(False)
        ok, text = self.node.load_and_align_map(path)
        self._show_result(ok, text)
        if ok:
            messagebox.showinfo(
                "地图已对齐",
                text + "\n\n请确认墙体轮廓与实时激光点完全重合，否则不得解锁。",
                parent=self.root,
            )

    def load_fixed_map(self) -> None:
        default_directory = self._saved_map_directory()
        path = filedialog.askopenfilename(
            parent=self.root,
            title="选择保持绝对坐标不变的固定地图",
            initialdir=str(default_directory),
            filetypes=(("Nav2 map", "*.yaml"),),
        )
        if not path:
            return
        if not messagebox.askyesno(
            "固定地图自动重定位",
            "导入会立即锁定急停并取消当前目标。\n\n"
            "该模式不会移动地图，也不要求机器人回到保存基准点。"
            "RGB-D/LiDAR 重定位模块必须在这张地图的 map 坐标中持续发布"
            "位姿、协方差和置信度。\n\n"
            "定位状态显示“有效”之前不得解除急停，是否继续？",
            parent=self.root,
        ):
            return
        self.edit_enabled_var.set(False)
        ok, text = self.node.load_fixed_map(path)
        self._show_result(ok, text)
        if ok:
            self._reset_canvas_view()
            messagebox.showinfo(
                "固定地图已导入",
                text + "\n\n请检查地图ID、定位置信度和机器人坐标，"
                "确认正确后再解除急停。",
                parent=self.root,
            )

    def _show_result(self, ok: bool, text: str) -> None:
        if not ok:
            messagebox.showwarning("操作被拒绝", text, parent=self.root)

    def release_estop(self) -> None:
        self._show_result(*self.node.release_estop())

    def arm(self) -> None:
        self._show_result(*self.node.arm())

    def estop(self) -> None:
        self.node.assert_estop()

    def cancel(self) -> None:
        self.node.cancel()

    def send_goal(self) -> None:
        try:
            values = [
                float(self.goal_vars[key].get())
                for key in ("x", "y", "yaw")
            ]
            if not all(math.isfinite(value) for value in values):
                raise ValueError
        except ValueError:
            messagebox.showwarning(
                "目标无效", "X、Y、Yaw 必须是有限数值。", parent=self.root)
            return
        self._show_result(*self.node.send_goal(
            *values, align_yaw=bool(self.align_yaw_var.get())
        ))

    def close(self) -> None:
        self.node.assert_estop("上位机关闭；急停锁定。")
        self.root.after(150, self.root.destroy)

    def run(self) -> None:
        self.root.mainloop()


def parse_args(args=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--profile", choices=("sim", "real", "fastlio"), default="sim",
        help="UI label only; ROS network isolation is configured by launcher.")
    parser.add_argument(
        "--raw-map-topic", default=None,
        help="Live SLAM map used before the operator freezes or imports a map.")
    parser.add_argument(
        "--active-map-topic", default="/g1pilot/navigation_map",
        help="Operator-approved map published for RViz and global planning.")
    parser.add_argument(
        "--goal-topic", default="/g1pilot/goal",
        help="Goal topic; extended mode routes this through its safety gate.")
    parser.add_argument(
        "--extended-localization", action="store_true",
        help=(
            "Enable live/anchor/fixed-map modes in this same operator console."
        ),
    )
    parser.add_argument(
        "--localization-confidence-topic",
        default="/localization_3d_confidence",
        help="Confidence displayed by the operator console.",
    )
    return parser.parse_known_args(args)


def main(args=None):
    parsed, ros_args = parse_args(args)
    rclpy.init(args=ros_args)
    node = OperatorNode(
        parsed.profile,
        raw_map_topic=parsed.raw_map_topic,
        active_map_topic=parsed.active_map_topic,
        goal_topic=parsed.goal_topic,
        extended_localization=parsed.extended_localization,
        localization_confidence_topic=(
            parsed.localization_confidence_topic),
    )
    def spin_node():
        try:
            rclpy.spin(node)
        except ExternalShutdownException:
            pass

    executor_thread = threading.Thread(target=spin_node, daemon=True)
    executor_thread.start()
    try:
        OperatorConsole(node).run()
    finally:
        node.assert_estop("上位机进程退出；急停锁定。")
        time.sleep(0.15)
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()
        executor_thread.join(timeout=1.0)


if __name__ == "__main__":
    main()
