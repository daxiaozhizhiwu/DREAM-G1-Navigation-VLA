#!/usr/bin/env python3
"""Short-range, fail-closed G1 point-selection console.

The console consumes the current FAST-LIO map and a live ``map_T_base``
Odometry stream on the perception host.  It publishes only the navigation
team's documented high-level ``/perception_navigation/*`` API.  It never
publishes Twist, Token, SONIC, or Unitree commands.

A target needs two deliberate operator actions: click to preview a route, then
confirm that the physical corridor is clear.  Unknown cells are obstacles and
both the selected point and the complete route must remain in inflated known
free space.  The default first-test range is 0.5--1.0 metre.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import signal
import threading
import time
import uuid
import webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

import cv2
import numpy as np

from dream.navigation.session_branch import SessionGrid, _dijkstra_path


LIVE_ACK = "SHORT_RANGE_PHYSICAL_ESTOP_READY"
ISOLATED_ACK = "ISOLATED_NO_G1_NO_NAV2POINT"
EXECUTE_ACK = "PHYSICAL_PATH_CLEAR_AND_ESTOP_READY"
FORBIDDEN_TOPICS = {
    "/cmd_vel",
    "/g1pilot/cmd_vel",
    "/g1pilot/goal",
    "/g1pilot/cancel",
    "/g1pilot/auto_enable",
    "/g1pilot/emergency_stop",
}


HTML = r"""<!doctype html>
<html lang="zh-CN"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>DREAM G1 短距离选点导航</title>
<style>
*{box-sizing:border-box} :root{color-scheme:dark;font-family:Inter,"Noto Sans SC",system-ui,sans-serif}
body{margin:0;background:#101416;color:#eef2f3} main{height:100vh;display:grid;grid-template-columns:360px 1fr}
aside{padding:18px;background:#171c1f;border-right:1px solid #31383c;overflow:auto} h1{font-size:19px;margin:0 0 5px}
.sub{font-size:12px;color:#9ba7ad;line-height:1.5;margin-bottom:14px}.card{border-top:1px solid #31383c;padding:13px 0}
.label{font-size:11px;color:#929fa5;text-transform:uppercase;margin-bottom:5px}.value{font:600 13px ui-monospace,monospace;line-height:1.55;word-break:break-word}
.pill{display:inline-block;padding:3px 8px;border-radius:10px;background:#5c2828;color:#ffc9c5;font-size:12px}.pill.ok{background:#174e37;color:#a7ebca}
.pill.warn{background:#5c461b;color:#ffe1a0}.hint{font-size:12px;color:#aab4b9;line-height:1.55;margin-top:6px}
button{width:100%;padding:11px;border:0;border-radius:5px;font-weight:700;margin-top:9px;cursor:pointer}
#execute{background:#d4493e;color:white} #cancel{background:#394247;color:#f2f5f6} button:disabled{opacity:.35;cursor:not-allowed}
.check{display:flex;gap:9px;font-size:12px;line-height:1.45;margin-top:10px;color:#d5dbde}.check input{margin-top:3px}
#error{color:#ffaaa4;font-size:12px;margin-top:9px;white-space:pre-wrap}.map-shell{min-width:0;min-height:0;display:grid;place-items:center;background:#090c0d;position:relative;padding:16px}
#map{max-width:100%;max-height:100%;image-rendering:pixelated;cursor:crosshair;border:1px solid #344047;background:#222}
.legend{position:absolute;right:24px;bottom:24px;background:#111a;border:1px solid #384247;padding:8px 10px;border-radius:4px;font-size:11px}
.legend b{display:inline-block;width:10px;height:10px;border-radius:50%;margin:0 4px 0 10px}.robot{background:#00d8ff}.goal{background:#ff5147}.path{background:#31ef7c}
@media(max-width:850px){main{grid-template-columns:1fr;grid-template-rows:auto 65vh;height:auto;min-height:100vh}aside{border-right:0;border-bottom:1px solid #31383c}}
</style></head><body><main><aside>
<h1>DREAM G1 短距离选点导航</h1><div class="sub">动态 FAST-LIO 地图 · 未知区禁止 · 首测 0.5–1.0 m<br>保持软件急停锁定时选点；预览会锁定一次执行快照，随后再解锁和二次确认。</div>
<div class="card"><div class="label">数据门禁</div><div id="health" class="pill">等待</div><div id="healthDetail" class="hint">--</div></div>
<div class="card"><div class="label">导航主机门禁</div><div id="gateway" class="pill">急停/未解锁</div><div id="gatewayDetail" class="hint">--</div></div>
<div class="card"><div class="label">机器人 map x / y / yaw</div><div id="robot" class="value">--</div></div>
<div class="card"><div class="label">目标与安全路径</div><div id="goal" class="value">请在白色已知自由区点击</div><div id="route" class="hint">--</div>
<label class="check"><input id="physical" type="checkbox"><span>我已现场确认机器人到目标之间没有玻璃、桌腿、人员、电缆或地图未表达的障碍，并且实体急停可立即触达。</span></label>
<button id="execute" disabled>确认并执行该目标</button><button id="cancel">立即取消导航目标</button><div id="error"></div></div>
<div class="card"><div class="label">执行状态</div><div id="run" class="value">未下发</div><div id="status" class="hint">--</div></div>
</aside><section class="map-shell"><canvas id="map"></canvas><div class="legend"><b class="robot"></b>机器人 <b class="goal"></b>目标 <b class="path"></b>安全路径</div></section>
</main><script>
const canvas=document.getElementById('map'),ctx=canvas.getContext('2d');let state=null,img=new Image(),preview=null,lastRev='';
const $=id=>document.getElementById(id),fmt=n=>Number.isFinite(Number(n))?Number(n).toFixed(2):'--';
function pose(p){return Array.isArray(p)?`${fmt(p[0])} / ${fmt(p[1])} / ${fmt(Number(p[2])*180/Math.PI)}°`:'--'}
function pill(id,ok,text,warn=false){const e=$(id);e.className='pill '+(ok?'ok':warn?'warn':'');e.textContent=text}
function draw(){if(!img.complete||!img.naturalWidth)return;canvas.width=img.naturalWidth;canvas.height=img.naturalHeight;ctx.drawImage(img,0,0);if(!state)return;
 const dot=(rc,color,r)=>{if(!Array.isArray(rc))return;ctx.beginPath();ctx.arc(rc[1],rc[0],r,0,Math.PI*2);ctx.fillStyle=color;ctx.fill();ctx.lineWidth=1.5;ctx.strokeStyle='#071013';ctx.stroke()};
 if(preview?.path_rc){ctx.beginPath();preview.path_rc.forEach((p,i)=>i?ctx.lineTo(p[1],p[0]):ctx.moveTo(p[1],p[0]));ctx.lineWidth=3;ctx.strokeStyle='#31ef7c';ctx.stroke()}
 dot(state.robot_rc,'#00d8ff',5);dot(preview?.goal_rc,'#ff5147',5);
 if(Array.isArray(state.robot_rc)&&state.robot_xyt){let a=state.robot_xyt[2];ctx.beginPath();ctx.moveTo(state.robot_rc[1],state.robot_rc[0]);ctx.lineTo(state.robot_rc[1]+12*Math.cos(a),state.robot_rc[0]-12*Math.sin(a));ctx.strokeStyle='#00d8ff';ctx.lineWidth=2;ctx.stroke()}}
function refreshUi(){if(!state)return;pill('health',state.data_healthy,'数据健康',state.data_degraded);$('healthDetail').textContent=state.data_detail||'--';
 const gr=state.gateway_ready_stable;pill('gateway',gr,gr?'已解锁且连续就绪':'急停锁定或尚未解锁',state.gateway_ready&&!gr);$('gatewayDetail').textContent=`ready=${state.gateway_ready} · goal订阅=${state.goal_subscriptions} · ${state.gateway_status||'等待状态'}`;
 $('robot').textContent=pose(state.robot_xyt);$('run').textContent=state.goal_reached?'已到达':state.goal_active?'目标已下发/执行中':'未下发';$('status').textContent=state.runtime_status||'--';
 if(preview){$('goal').textContent=pose(preview.goal_xyt);$('route').textContent=`直线 ${fmt(preview.distance_m)} m · 路径 ${fmt(preview.path_length_m)} m · ${preview.path_cell_count} 点 · ${state.snapshot_gateway_accepted?'快照已接收':'等待导航端接收快照'}`;}
 const can=!!preview&&state.data_healthy&&state.snapshot_gateway_accepted&&state.gateway_ready_stable&&state.goal_subscriptions>0&&!state.goal_active&&$('physical').checked;$('execute').disabled=!can;draw()}
async function poll(){try{let r=await fetch('/api/state',{cache:'no-store'});state=await r.json();if(state.map_revision&&state.map_revision!==lastRev){lastRev=state.map_revision;img.src='/api/map.png?r='+encodeURIComponent(lastRev)}refreshUi()}catch(e){$('error').textContent=String(e)}}
img.onload=draw;canvas.onclick=async e=>{if(!state?.data_healthy)return;$('error').textContent='';const rect=canvas.getBoundingClientRect();const col=Math.floor((e.clientX-rect.left)*canvas.width/rect.width),row=Math.floor((e.clientY-rect.top)*canvas.height/rect.height);
 try{let r=await fetch('/api/preview',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({row,col})});let x=await r.json();if(!r.ok)throw Error(x.error||'目标不安全');preview=x;$('physical').checked=false;refreshUi()}catch(e){preview=null;$('goal').textContent='目标被拒绝';$('route').textContent='--';$('error').textContent=String(e);refreshUi()}};
$('physical').onchange=refreshUi;$('execute').onclick=async()=>{if(!preview)return;try{let r=await fetch('/api/execute',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({preview_id:preview.preview_id,acknowledgement:'PHYSICAL_PATH_CLEAR_AND_ESTOP_READY'})});let x=await r.json();if(!r.ok)throw Error(x.error||'下发失败');$('error').textContent='目标已进入正式导航接口，请保持观察并随时准备急停。';await poll()}catch(e){$('error').textContent=String(e)}};
$('cancel').onclick=async()=>{try{await fetch('/api/cancel',{method:'POST'});preview=null;$('physical').checked=false;$('goal').textContent='已请求取消；可重新选点';$('route').textContent='--';await poll()}catch(e){$('error').textContent=String(e)}};
setInterval(poll,400);poll();
</script></body></html>"""


def atomic_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    temporary.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n")
    os.replace(temporary, path)


def yaw_from_quaternion(q: Any) -> float:
    return math.atan2(
        2.0 * (float(q.w) * float(q.z) + float(q.x) * float(q.y)),
        1.0 - 2.0 * (float(q.y) ** 2 + float(q.z) ** 2),
    )


class ManualNavigationConsole:
    def __init__(self, args: argparse.Namespace) -> None:
        import rclpy
        from geometry_msgs.msg import PoseStamped, PoseWithCovarianceStamped, Twist
        from nav_msgs.msg import OccupancyGrid, Odometry, Path as RosPath
        from rclpy.node import Node
        from rclpy.qos import DurabilityPolicy, QoSProfile, ReliabilityPolicy
        from std_msgs.msg import Bool, Float32, String

        self.args = args
        self.source_dir = Path(args.source_dir).expanduser().resolve()
        self.output_dir = Path(args.output_dir).expanduser().resolve()
        self.output_dir.mkdir(parents=True, exist_ok=False)
        self.report_path = self.output_dir / "manual_navigation_console.json"
        self.events_path = self.output_dir / "events.jsonl"
        self.events = self.events_path.open("a", encoding="utf-8", buffering=1)
        self.lock = threading.RLock()
        self.stop = False
        self.grid: SessionGrid | None = None
        self.latest_grid: SessionGrid | None = None
        self.metadata: dict[str, Any] = {}
        self.map_signature: tuple[Any, ...] | None = None
        self.map_revision = ""
        self.latest_map_revision = ""
        self.map_message: Any | None = None
        self.navigation_map_frozen = False
        self.map_publish_pending = False
        self.map_last_publish = 0.0
        self.contract_last_publish = 0.0
        self.pose_xyt: list[float] | None = None
        self.pose_message_source: Any | None = None
        self.pose_received_mono: float | None = None
        self.pose_source_stamp: float | None = None
        self.preview: dict[str, Any] | None = None
        self.goal_pending = False
        self.goal_active = False
        self.goal_published_count = 0
        self.goal_reached = False
        self.cancel_cycles = 0
        self.gateway_ready: bool | None = None
        self.gateway_ready_since: float | None = None
        self.gateway_status = ""
        self.gateway_payload: dict[str, Any] = {}
        self.path_world: list[list[float]] = []
        self.cmd_vel_samples = 0
        self.nonzero_cmd_vel_samples = 0
        self.last_health_ok = False
        self.runtime_status = "startup_locked_no_goal"
        stamp = time.strftime("%Y%m%d_%H%M%S")
        self.map_id = f"dream-manual-fastlio-{stamp}"
        self.localization_session_id = f"manual-{stamp}-{uuid.uuid4().hex[:8]}"

        self.node = Node("dream_g1_manual_navigation_console", enable_rosout=False,
                         start_parameter_services=False)
        transient = QoSProfile(depth=1)
        transient.reliability = ReliabilityPolicy.RELIABLE
        transient.durability = DurabilityPolicy.TRANSIENT_LOCAL
        reliable = QoSProfile(depth=20)
        reliable.reliability = ReliabilityPolicy.RELIABLE
        self.types = {"Bool": Bool, "Float32": Float32, "String": String,
                      "PoseStamped": PoseStamped,
                      "PoseWithCovarianceStamped": PoseWithCovarianceStamped,
                      "OccupancyGrid": OccupancyGrid, "Odometry": Odometry}
        self.publishers = {
            "map_id": self.node.create_publisher(String, "/perception_navigation/map_id", transient),
            "map": self.node.create_publisher(OccupancyGrid, "/perception_navigation/map", transient),
            "session": self.node.create_publisher(String, "/perception_navigation/localization_session_id", transient),
            "pose": self.node.create_publisher(PoseWithCovarianceStamped, "/perception_navigation/pose", reliable),
            "confidence": self.node.create_publisher(Float32, "/perception_navigation/confidence", reliable),
            "heartbeat": self.node.create_publisher(Bool, "/perception_navigation/heartbeat", reliable),
            "goal": self.node.create_publisher(PoseStamped, "/perception_navigation/goal", reliable),
            "cancel": self.node.create_publisher(Bool, "/perception_navigation/cancel", reliable),
        }
        self.fixture_publishers: dict[str, Any] = {}
        if args.transport_mode == "isolated-dds-test":
            self.fixture_publishers = {
                "auto": self.node.create_publisher(Bool, "/g1pilot/auto_enable", reliable),
                "estop": self.node.create_publisher(Bool, "/g1pilot/emergency_stop", reliable),
            }
            if args.isolated_pose_from_metadata:
                self.fixture_publishers["source_pose"] = self.node.create_publisher(
                    Odometry, args.source_pose_topic, reliable
                )
        self.node.create_subscription(Odometry, args.source_pose_topic, self._pose, reliable)
        self.node.create_subscription(Bool, "/perception_navigation/ready", self._ready, reliable)
        self.node.create_subscription(String, "/perception_navigation/status", self._status, reliable)
        self.node.create_subscription(Bool, "/perception_navigation/goal_reached", self._reached, reliable)
        self.node.create_subscription(RosPath, "/g1pilot/path", self._path, reliable)
        self.node.create_subscription(Twist, "/g1pilot/cmd_vel", self._cmd, reliable)
        self.node.create_subscription(Twist, "/cmd_vel", self._cmd, reliable)

    def event(self, name: str, **fields: Any) -> None:
        self.events.write(json.dumps({"event": name, "wall_time": time.time(), **fields}, ensure_ascii=False) + "\n")

    def _pose(self, message: Any) -> None:
        with self.lock:
            self.pose_message_source = message
            self.pose_received_mono = time.monotonic()
            self.pose_source_stamp = float(message.header.stamp.sec) + float(message.header.stamp.nanosec) * 1e-9
            p, q = message.pose.pose.position, message.pose.pose.orientation
            # NX FAST-LIO estimates the ``dummy`` body pose whose +X axis is
            # opposite physical G1 forward.  The navigation team's audited
            # g1_sensor_bridge applies this same pi offset to odometry and the
            # local scan.  Apply it here to the perception-host global pose;
            # merely changing the Web arrow would leave control unsafe.
            source_yaw = yaw_from_quaternion(q)
            corrected_yaw = math.atan2(
                math.sin(source_yaw + self.args.body_yaw_offset_rad),
                math.cos(source_yaw + self.args.body_yaw_offset_rad),
            )
            self.pose_xyt = [float(p.x), float(p.y), corrected_yaw]

    def _ready(self, message: Any) -> None:
        with self.lock:
            self._set_gateway_ready(bool(message.data))

    def _set_gateway_ready(self, value: bool) -> None:
        if value and self.gateway_ready is not True:
            self.gateway_ready_since = time.monotonic()
        elif not value:
            self.gateway_ready_since = None
            if self.goal_active:
                self.goal_active = False
                self.runtime_status = "gateway_readiness_lost_goal_cancelled_by_gateway"
        self.gateway_ready = value

    def _status(self, message: Any) -> None:
        with self.lock:
            self.gateway_status = str(message.data)
            # The documented status JSON contains the same authoritative
            # ``ready`` state as /perception_navigation/ready.  Consume it as
            # a redundant feedback path so a missed transient DDS sample can
            # never leave the Web console showing an indeterminate state.
            try:
                payload = json.loads(self.gateway_status)
            except (TypeError, ValueError, json.JSONDecodeError):
                payload = None
            if isinstance(payload, dict) and isinstance(payload.get("ready"), bool):
                self.gateway_payload = payload
                self._set_gateway_ready(bool(payload["ready"]))

    def _reached(self, message: Any) -> None:
        with self.lock:
            self.goal_reached = bool(message.data)
            if self.goal_reached:
                self.goal_active = False
                self.release_snapshot("goal_reached")
                self.runtime_status = "goal_reached"
                self.event("goal_reached")

    def _path(self, message: Any) -> None:
        with self.lock:
            self.path_world = [[float(p.pose.position.x), float(p.pose.position.y)] for p in message.poses]
            if self.goal_active and len(message.poses) > 1:
                self.runtime_status = f"goal_acknowledged_path_points={len(message.poses)}"

    def _cmd(self, message: Any) -> None:
        with self.lock:
            self.cmd_vel_samples += 1
            values = [message.linear.x, message.linear.y, message.linear.z,
                      message.angular.x, message.angular.y, message.angular.z]
            if max(abs(float(v)) for v in values) > 1.0e-6:
                self.nonzero_cmd_vel_samples += 1

    def load_map(self) -> None:
        yaml_path = self.source_dir / "lidar_nav_map_latest.yaml"
        pgm_path = self.source_dir / "lidar_nav_map_latest.pgm"
        json_path = self.source_dir / "lidar_nav_map_latest.json"
        signature = tuple((p.stat().st_mtime_ns, p.stat().st_size) for p in (yaml_path, pgm_path, json_path))
        if signature == self.map_signature:
            return
        metadata = json.loads(json_path.read_text(encoding="utf-8"))
        grid = SessionGrid.load(yaml_path, pgm_path)
        fixture_ok = bool(
            self.args.transport_mode == "isolated-dds-test"
            and metadata.get("synthetic") is True
        )
        if (metadata.get("ok") is not True and not fixture_ok) or str(metadata.get("frame_id")) != "map":
            raise RuntimeError("LiDAR metadata is not a valid map-frame snapshot")
        if int(metadata.get("width") or 0) != grid.shape[1] or int(metadata.get("height") or 0) != grid.shape[0]:
            raise RuntimeError("LiDAR PGM/metadata dimensions are not coherent yet")
        if abs(float(metadata.get("resolution_m") or 0.0) - grid.resolution) > 1.0e-5:
            raise RuntimeError("LiDAR PGM/YAML resolution mismatch")
        digest = hashlib.sha256(pgm_path.read_bytes() + yaml_path.read_bytes()).hexdigest()[:16]
        with self.lock:
            if (
                self.preview is not None
                and not self.goal_active
                and not self.goal_pending
                and time.time() - float(self.preview["created_wall_time"]) > self.args.preview_timeout_sec
            ):
                self.release_snapshot("preview_expired")
            self.metadata = metadata
            self.map_signature = signature
            self.latest_grid = grid
            self.latest_map_revision = digest
            # In supervised snapshot mode the browser follows the latest
            # coherent FAST-LIO grid while locked.  Once an operator previews
            # a route, retain exactly that grid until execute/cancel/expiry.
            # The large reliable OccupancyGrid is therefore never streamed
            # into the navigation gateway while it is controlling motion.
            if not self.navigation_map_frozen:
                first_grid = self.grid is None
                self.grid = grid
                self.map_revision = digest
                self.map_message = self.make_map_message(grid)
                if first_grid:
                    self.map_publish_pending = True

    def make_map_message(self, grid: SessionGrid) -> Any:
        message = self.types["OccupancyGrid"]()
        message.header.frame_id = "map"
        message.info.resolution = float(grid.resolution)
        message.info.width = int(grid.shape[1])
        message.info.height = int(grid.shape[0])
        message.info.origin.position.x = float(grid.origin_x)
        message.info.origin.position.y = float(grid.origin_y)
        message.info.origin.orientation.z = math.sin(grid.origin_yaw * 0.5)
        message.info.origin.orientation.w = math.cos(grid.origin_yaw * 0.5)
        message.data = [int(v) for v in grid.ros_values()]
        return message

    def health(self) -> tuple[bool, str]:
        with self.lock:
            now_mono, now_wall = time.monotonic(), time.time()
            if self.grid is None:
                return False, "地图尚未同步"
            try:
                metadata_age = now_wall - (self.source_dir / "lidar_nav_map_latest.json").stat().st_mtime
            except OSError:
                return False, "地图元数据丢失"
            pose_arrival_age = None if self.pose_received_mono is None else now_mono - self.pose_received_mono
            pose_stamp_age = None if self.pose_source_stamp is None else now_wall - self.pose_source_stamp
            source_pose_age = self.metadata.get("pose_age_sec")
            synthetic_fixture = bool(
                self.args.transport_mode == "isolated-dds-test"
                and self.metadata.get("synthetic") is True
            )
            checks = {
                "map_age": synthetic_fixture or 0.0 <= metadata_age <= self.args.maximum_map_age_sec,
                "metadata_pose": synthetic_fixture or (self.metadata.get("pose_valid") is True and source_pose_age is not None and 0.0 <= float(source_pose_age) <= self.args.maximum_source_pose_age_sec),
                "pose_arrival": synthetic_fixture or (pose_arrival_age is not None and pose_arrival_age <= self.args.maximum_pose_arrival_age_sec),
                "pose_stamp": synthetic_fixture or (pose_stamp_age is not None and -0.10 <= pose_stamp_age <= self.args.maximum_pose_source_age_sec),
                "pose_frame": self.pose_message_source is not None and self.pose_message_source.header.frame_id == "map",
            }
            detail = (f"map_age={metadata_age:.2f}s · pose_arrival="
                      f"{pose_arrival_age if pose_arrival_age is not None else float('nan'):.2f}s · "
                      f"pose_stamp={pose_stamp_age if pose_stamp_age is not None else float('nan'):.2f}s")
            failed = [name for name, ok in checks.items() if not ok]
            return not failed, detail if not failed else detail + " · BLOCK=" + ",".join(failed)

    def safe_mask(self, grid: SessionGrid) -> np.ndarray:
        known_free = grid.image >= 250
        radius_cells = max(1, int(math.ceil(self.args.inflation_radius_m / grid.resolution)))
        clearance = cv2.distanceTransform(known_free.astype(np.uint8), cv2.DIST_L2, 5)
        return known_free & (clearance >= float(radius_cells))

    def operator_locked(self) -> bool:
        payload = self.gateway_payload
        return bool(
            payload.get("emergency_stopped") is True
            and payload.get("operator_enabled") is False
            and payload.get("goal_active") is not True
            and payload.get("goal_pending") is not True
        )

    def snapshot_gateway_accepted(self) -> bool:
        payload = self.gateway_payload
        return bool(
            self.navigation_map_frozen
            and payload.get("map_received") is True
            and payload.get("localization_valid") is True
            and payload.get("map_id") == self.map_id
            and payload.get("localization_session_id") == self.localization_session_id
        )

    def release_snapshot(self, reason: str) -> None:
        self.preview = None
        self.navigation_map_frozen = False
        if self.latest_grid is not None:
            self.grid = self.latest_grid
            self.map_revision = self.latest_map_revision
            self.map_message = self.make_map_message(self.latest_grid)
        self.event("navigation_snapshot_released", reason=reason)

    def route_on_grid(self, grid: SessionGrid, pose: list[float], row: int, col: int) -> dict[str, Any]:
        if not (0 <= row < grid.shape[0] and 0 <= col < grid.shape[1]):
            raise ValueError("目标不在地图内")
        start = grid.world_to_rc(pose[:2])
        if start is None:
            raise ValueError("机器人当前位姿不在地图内")
        safe = self.safe_mask(grid)
        if not safe[start]:
            raise ValueError("机器人当前位置不满足膨胀自由区门禁")
        if not safe[row, col]:
            raise ValueError("只能选择远离障碍/未知区的白色安全区域")
        target_xy = grid.rc_to_world((row, col))
        distance = math.hypot(target_xy[0] - pose[0], target_xy[1] - pose[1])
        if distance < self.args.minimum_goal_distance_m or distance > self.args.maximum_goal_distance_m:
            raise ValueError(f"首测目标距离必须为 {self.args.minimum_goal_distance_m:.2f}–{self.args.maximum_goal_distance_m:.2f} m，当前 {distance:.2f} m")
        result = _dijkstra_path(safe, start, (row, col))
        if result is None:
            raise ValueError("膨胀已知自由区内没有连续路径")
        path, length_cells = result
        path_length = float(length_cells * grid.resolution)
        if path_length > self.args.maximum_path_length_m:
            raise ValueError(f"安全路径 {path_length:.2f} m 超过首测上限 {self.args.maximum_path_length_m:.2f} m")
        return {
            "goal_xyt": [float(target_xy[0]), float(target_xy[1]), float(pose[2])],
            "robot_xyt_at_preview": list(pose),
            "distance_m": float(distance),
            "path_length_m": path_length,
            "path_cell_count": len(path),
            "path_rc": [[int(r), int(c)] for r, c in path[:: max(1, len(path) // 180)]],
        }

    def plan_preview(self, row: int, col: int) -> dict[str, Any]:
        with self.lock:
            healthy, detail = self.health()
            if not healthy or self.grid is None or self.pose_xyt is None:
                raise ValueError("数据门禁未通过：" + detail)
            if not self.operator_locked():
                raise ValueError("请先在导航控制台锁定软件急停并关闭运动使能，再选点生成执行快照")
            grid, pose = self.grid, list(self.pose_xyt)
            route = self.route_on_grid(grid, pose, row, col)
            contract_nonce = uuid.uuid4().hex[:8]
            self.map_id = f"dream-manual-fastlio-{self.map_revision}-{contract_nonce}"
            self.localization_session_id = f"manual-{self.map_revision}-{contract_nonce}"
            self.map_message = self.make_map_message(grid)
            self.map_publish_pending = True
            self.contract_last_publish = 0.0
            self.navigation_map_frozen = True
            self._set_gateway_ready(False)
            preview = {
                "preview_id": uuid.uuid4().hex,
                "created_wall_time": time.time(),
                "goal_rc": [int(row), int(col)],
                **route,
                "map_revision": self.map_revision,
                "map_id": self.map_id,
                "localization_session_id": self.localization_session_id,
                "known_free_route_verified": True,
                "unknown_cells_allowed": False,
            }
            self.preview = preview
            self.runtime_status = "route_preview_snapshot_waiting_gateway_acceptance"
            self.event("route_preview", goal_xyt=preview["goal_xyt"], path_length_m=route["path_length_m"], map_id=self.map_id)
            return dict(preview)

    def execute(self, preview_id: str, acknowledgement: str) -> dict[str, Any]:
        with self.lock:
            healthy, detail = self.health()
            if acknowledgement != EXECUTE_ACK:
                raise ValueError("现场物理路径确认未完成")
            if not healthy:
                raise ValueError("数据门禁未通过：" + detail)
            if self.preview is None or self.preview.get("preview_id") != preview_id:
                raise ValueError("路径预览已失效，请重新点击目标")
            if time.time() - float(self.preview["created_wall_time"]) > self.args.preview_timeout_sec:
                self.release_snapshot("preview_expired_before_execute")
                raise ValueError("路径预览超过有效期，请重新点击目标")
            if not self.snapshot_gateway_accepted():
                raise ValueError("导航主机尚未接收当前执行快照，请保持急停锁定并稍候")
            if not self.gateway_ready_stable():
                raise ValueError("导航主机仍处于急停/未解锁或尚未连续就绪")
            if self.publishers["goal"].get_subscription_count() < 1:
                raise ValueError("导航主机目标订阅尚未建立")
            if self.goal_active or self.goal_pending:
                raise ValueError("已有目标处于执行或等待状态")
            # Re-check the latest pose against the exact preview/execution
            # snapshot. Never silently switch the goal to a newer source map.
            row, col = self.preview["goal_rc"]
            if self.grid is None or self.pose_xyt is None:
                raise ValueError("执行快照或机器人位姿已丢失")
            fresh = self.route_on_grid(self.grid, list(self.pose_xyt), int(row), int(col))
            self.preview.update(fresh)
            self.goal_pending = True
            self.goal_reached = False
            self.runtime_status = "goal_armed_waiting_publish_cycle"
            self.event("goal_explicitly_armed", goal_xyt=fresh["goal_xyt"])
            return {"ok": True, "state": self.runtime_status, "goal_xyt": fresh["goal_xyt"]}

    def request_cancel(self) -> dict[str, Any]:
        with self.lock:
            self.cancel_cycles = max(self.cancel_cycles, 3)
            self.goal_pending = False
            self.goal_active = False
            self.release_snapshot("operator_cancel")
            self.runtime_status = "operator_cancel_requested"
            self.event("operator_cancel_requested")
            return {"ok": True, "state": self.runtime_status}

    def gateway_ready_stable(self) -> bool:
        return bool(self.gateway_ready is True and self.gateway_ready_since is not None
                    and time.monotonic() - self.gateway_ready_since >= self.args.gateway_ready_stable_sec)

    def stamp(self, message: Any) -> None:
        message.header.stamp = self.node.get_clock().now().to_msg()

    def pose_message(self) -> Any:
        message = self.types["PoseWithCovarianceStamped"]()
        self.stamp(message)
        message.header.frame_id = "map"
        x, y, yaw = self.pose_xyt
        message.pose.pose.position.x = float(x)
        message.pose.pose.position.y = float(y)
        message.pose.pose.position.z = 0.0
        message.pose.pose.orientation.z = math.sin(float(yaw) * 0.5)
        message.pose.pose.orientation.w = math.cos(float(yaw) * 0.5)
        covariance = [0.0] * 36
        covariance[0] = covariance[7] = 0.01
        covariance[14] = covariance[21] = covariance[28] = 0.01
        covariance[35] = math.radians(5.0) ** 2
        message.pose.covariance = covariance
        return message

    def goal_message(self) -> Any:
        x, y, yaw = self.preview["goal_xyt"]
        message = self.types["PoseStamped"]()
        self.stamp(message)
        message.header.frame_id = "map"
        message.pose.position.x, message.pose.position.y = float(x), float(y)
        message.pose.orientation.z = math.sin(float(yaw) * 0.5)
        message.pose.orientation.w = math.cos(float(yaw) * 0.5)
        return message

    def publish_cycle(self) -> None:
        Bool, Float32, String = self.types["Bool"], self.types["Float32"], self.types["String"]
        with self.lock:
            if "source_pose" in self.fixture_publishers and self.metadata.get("robot_xyt"):
                x, y, yaw = self.metadata["robot_xyt"]
                fixture_pose = self.types["Odometry"]()
                self.stamp(fixture_pose)
                fixture_pose.header.frame_id = "map"
                fixture_pose.child_frame_id = "base_footprint"
                fixture_pose.pose.pose.position.x = float(x)
                fixture_pose.pose.pose.position.y = float(y)
                fixture_pose.pose.pose.orientation.z = math.sin(float(yaw) * 0.5)
                fixture_pose.pose.pose.orientation.w = math.cos(float(yaw) * 0.5)
                self.fixture_publishers["source_pose"].publish(fixture_pose)
            healthy, detail = self.health()
            now = time.monotonic()
            # Repeat the two small session-contract identifiers so a gateway
            # that finishes DDS discovery after the first frozen map cycle
            # cannot remain locked forever.  Keep this independent from the
            # large OccupancyGrid publication below.
            if self.contract_last_publish == 0.0 or now - self.contract_last_publish >= 1.0:
                self.publishers["map_id"].publish(String(data=self.map_id))
                self.publishers["session"].publish(String(data=self.localization_session_id))
                self.contract_last_publish = now
            publish_map = self.map_message is not None and (
                self.map_publish_pending
                or (not self.args.freeze_map_after_first_publish and now - self.map_last_publish >= 1.0)
            )
            if publish_map:
                self.stamp(self.map_message)
                self.publishers["map"].publish(self.map_message)
                self.map_last_publish = now
                self.map_publish_pending = False
            if healthy and self.pose_message_source is not None:
                self.publishers["pose"].publish(self.pose_message())
                self.publishers["confidence"].publish(Float32(data=0.95))
            else:
                self.publishers["confidence"].publish(Float32(data=0.0))
                if self.last_health_ok and (self.goal_active or self.goal_pending):
                    self.cancel_cycles = max(self.cancel_cycles, 3)
                    self.goal_active = self.goal_pending = False
                    self.runtime_status = "source_health_lost_fail_closed_cancel"
                    self.event("source_health_lost", detail=detail)
            self.publishers["heartbeat"].publish(Bool(data=bool(healthy)))
            self.last_health_ok = bool(healthy)
            if self.fixture_publishers:
                self.fixture_publishers["auto"].publish(Bool(data=True))
                self.fixture_publishers["estop"].publish(Bool(data=False))
            if self.cancel_cycles > 0:
                self.publishers["cancel"].publish(Bool(data=True))
                self.cancel_cycles -= 1
            else:
                self.publishers["cancel"].publish(Bool(data=False))
            if self.goal_pending and healthy and self.gateway_ready_stable() and self.publishers["goal"].get_subscription_count() >= 1:
                self.publishers["goal"].publish(self.goal_message())
                self.goal_pending = False
                self.goal_active = True
                self.goal_published_count += 1
                self.runtime_status = "goal_published_once_waiting_navigation_ack"
                self.event("goal_published", goal_xyt=self.preview["goal_xyt"], subscriptions=self.publishers["goal"].get_subscription_count())

    def state(self) -> dict[str, Any]:
        with self.lock:
            healthy, detail = self.health()
            robot_rc = self.grid.world_to_rc(self.pose_xyt[:2]) if self.grid is not None and self.pose_xyt is not None else None
            return {
                "schema_version": "dream/g1-manual-navigation-console-state/v1",
                "data_healthy": healthy,
                "data_degraded": self.grid is not None and not healthy,
                "data_detail": detail,
                "map_revision": self.map_revision,
                "latest_map_revision": self.latest_map_revision,
                "map_shape": list(self.grid.shape) if self.grid is not None else None,
                "robot_xyt": self.pose_xyt,
                "robot_rc": list(robot_rc) if robot_rc is not None else None,
                "gateway_ready": self.gateway_ready,
                "gateway_ready_stable": self.gateway_ready_stable(),
                "gateway_status": self.gateway_status,
                "operator_locked": self.operator_locked(),
                "snapshot_gateway_accepted": self.snapshot_gateway_accepted(),
                "goal_subscriptions": self.publishers["goal"].get_subscription_count(),
                "goal_active": self.goal_active,
                "goal_pending": self.goal_pending,
                "goal_reached": self.goal_reached,
                "goal_published_count": self.goal_published_count,
                "runtime_status": self.runtime_status,
                "preview": self.preview,
                "path_points_from_navigation": len(self.path_world),
                "transport_mode": self.args.transport_mode,
                "body_yaw_offset_rad": self.args.body_yaw_offset_rad,
                "navigation_map_mode": (
                    "preview_snapshot_frozen_live_pose_and_scan"
                    if self.navigation_map_frozen
                    else "dynamic_fastlio_preview_live_pose_and_scan"
                    if self.args.freeze_map_after_first_publish
                    else "live_grid_updates"
                ),
                "navigation_map_frozen": self.navigation_map_frozen,
            }

    def map_png(self) -> bytes:
        with self.lock:
            if self.grid is None:
                raise FileNotFoundError("map unavailable")
            image = self.grid.image.copy()
        ok, encoded = cv2.imencode(".png", image)
        if not ok:
            raise RuntimeError("map PNG encoding failed")
        return encoded.tobytes()

    def audit(self) -> dict[str, Any]:
        own = sorted(p.topic_name for p in [*self.publishers.values(), *self.fixture_publishers.values()])
        forbidden = sorted(set(own).intersection(FORBIDDEN_TOPICS))
        if self.args.transport_mode == "isolated-dds-test":
            forbidden = [x for x in forbidden if x not in {"/g1pilot/auto_enable", "/g1pilot/emergency_stop"}]
        return {
            "own_publisher_topics": own,
            "forbidden_owned_publishers": forbidden,
            "cmd_vel_samples_observed": self.cmd_vel_samples,
            "nonzero_cmd_vel_samples_observed": self.nonzero_cmd_vel_samples,
            "direct_g1_command_client": False,
            "goal_published_count": self.goal_published_count,
        }

    def write_report(self, final: bool = False) -> None:
        state = self.state()
        audit = self.audit()
        atomic_json(self.report_path, {**state, "final": final, "publisher_audit": audit,
                                      "ok": not audit["forbidden_owned_publishers"]})

    def close(self) -> None:
        self.write_report(final=True)
        self.events.close()
        self.node.destroy_node()


def make_handler(console: ManualNavigationConsole) -> type[BaseHTTPRequestHandler]:
    class Handler(BaseHTTPRequestHandler):
        def send_bytes(self, code: int, content_type: str, payload: bytes) -> None:
            self.send_response(code)
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(len(payload)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(payload)

        def send_json(self, code: int, payload: dict[str, Any]) -> None:
            self.send_bytes(code, "application/json; charset=utf-8", json.dumps(payload, ensure_ascii=False).encode())

        def do_GET(self) -> None:  # noqa: N802
            path = urlparse(self.path).path
            try:
                if path == "/":
                    self.send_bytes(200, "text/html; charset=utf-8", HTML.encode())
                elif path == "/api/state":
                    self.send_json(200, console.state())
                elif path == "/api/map.png":
                    self.send_bytes(200, "image/png", console.map_png())
                else:
                    self.send_json(404, {"error": "not found"})
            except Exception as exc:
                self.send_json(503, {"error": str(exc)})

        def do_POST(self) -> None:  # noqa: N802
            path = urlparse(self.path).path
            try:
                length = int(self.headers.get("Content-Length", "0"))
                body = json.loads(self.rfile.read(length).decode() or "{}") if length else {}
                if path == "/api/preview":
                    self.send_json(200, console.plan_preview(int(body["row"]), int(body["col"])))
                elif path == "/api/execute":
                    self.send_json(200, console.execute(str(body.get("preview_id") or ""), str(body.get("acknowledgement") or "")))
                elif path == "/api/cancel":
                    self.send_json(200, console.request_cancel())
                else:
                    self.send_json(404, {"error": "not found"})
            except (KeyError, TypeError, ValueError, RuntimeError) as exc:
                self.send_json(409, {"error": str(exc)})

        def log_message(self, _format: str, *_args: Any) -> None:
            return
    return Handler


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-dir", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--source-pose-topic", default="/localization/odom_nav")
    parser.add_argument(
        "--body-yaw-offset-rad",
        type=float,
        default=math.pi,
        help="FAST-LIO body heading to physical base heading (audited G1 value: pi)",
    )
    parser.add_argument("--bind", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8890)
    parser.add_argument("--duration-sec", type=float, default=1800.0)
    parser.add_argument("--inflation-radius-m", type=float, default=0.50)
    parser.add_argument("--minimum-goal-distance-m", type=float, default=0.50)
    parser.add_argument("--maximum-goal-distance-m", type=float, default=1.00)
    parser.add_argument("--maximum-path-length-m", type=float, default=1.40)
    parser.add_argument("--maximum-map-age-sec", type=float, default=3.0)
    parser.add_argument("--maximum-source-pose-age-sec", type=float, default=0.50)
    parser.add_argument("--maximum-pose-arrival-age-sec", type=float, default=0.30)
    parser.add_argument("--maximum-pose-source-age-sec", type=float, default=0.50)
    parser.add_argument("--gateway-ready-stable-sec", type=float, default=1.0)
    parser.add_argument("--preview-timeout-sec", type=float, default=20.0)
    parser.add_argument("--transport-mode", choices=("live-api", "isolated-dds-test"), default="live-api")
    parser.add_argument("--isolated-pose-from-metadata", action="store_true")
    parser.add_argument("--freeze-map-after-first-publish", action="store_true")
    parser.add_argument("--open-browser", action="store_true")
    args = parser.parse_args()
    domain = int(os.environ.get("ROS_DOMAIN_ID", "0"))
    if args.transport_mode == "live-api":
        if domain != 50:
            parser.error("live-api requires ROS_DOMAIN_ID=50")
        if os.environ.get("G1_MANUAL_NAVIGATION_ACK") != LIVE_ACK:
            parser.error("live-api acknowledgement missing")
    else:
        if not 100 <= domain <= 232:
            parser.error("isolated-dds-test requires ROS_DOMAIN_ID in [100,232]")
        if os.environ.get("DREAM_ISOLATED_DDS_NAVIGATION_ACK") != ISOLATED_ACK:
            parser.error("isolated test acknowledgement missing")
    if args.isolated_pose_from_metadata and args.transport_mode != "isolated-dds-test":
        parser.error("--isolated-pose-from-metadata is fixture-only")
    if not (0.0 < args.minimum_goal_distance_m < args.maximum_goal_distance_m):
        parser.error("invalid goal distance interval")
    if args.maximum_path_length_m < args.maximum_goal_distance_m:
        parser.error("maximum path length must cover maximum goal distance")
    return args


def main() -> int:
    import rclpy
    from rclpy.executors import SingleThreadedExecutor
    args = parse_args()
    rclpy.init(args=None)
    console = ManualNavigationConsole(args)
    # The gateway returns ready/status at 10 Hz while the source pose also
    # arrives at about 10 Hz.  Processing only one callback per 100-ms publish
    # cycle lets callbacks queue indefinitely and makes an actually fresh pose
    # look seconds old.  Keep a dedicated executor spinning continuously;
    # publishing and HTTP handlers remain guarded by ``console.lock``.
    executor = SingleThreadedExecutor()
    executor.add_node(console.node)
    executor_thread = threading.Thread(target=executor.spin, daemon=True)
    executor_thread.start()
    server = ThreadingHTTPServer((args.bind, args.port), make_handler(console))
    server_thread = threading.Thread(target=server.serve_forever, daemon=True)
    server_thread.start()
    interrupted = {"value": False}
    def stop(_signum: int, _frame: Any) -> None:
        interrupted["value"] = True
    signal.signal(signal.SIGINT, stop)
    signal.signal(signal.SIGTERM, stop)
    url = f"http://127.0.0.1:{args.port}/"
    print(f"[manual-navigation] 选点界面：{url}", flush=True)
    print("[manual-navigation] 启动锁定：点击仅预览；现场勾选确认且网关 ready 后才允许单次目标。", flush=True)
    if args.open_browser:
        threading.Timer(1.0, lambda: webbrowser.open(url)).start()
    started, last_report, last_load_error = time.monotonic(), 0.0, ""
    try:
        while time.monotonic() - started < args.duration_sec and not interrupted["value"]:
            cycle = time.monotonic()
            try:
                console.load_map()
                last_load_error = ""
            except Exception as exc:
                error = str(exc)
                if error != last_load_error:
                    console.event("map_refresh_wait", error=error)
                    last_load_error = error
            console.publish_cycle()
            if cycle - last_report >= 0.5:
                console.write_report()
                last_report = cycle
            remaining = 0.1 - (time.monotonic() - cycle)
            if remaining > 0:
                time.sleep(remaining)
        return 0
    finally:
        server.shutdown()
        server.server_close()
        executor.shutdown(timeout_sec=2.0)
        executor_thread.join(timeout=2.0)
        executor.remove_node(console.node)
        console.close()
        if rclpy.ok():
            rclpy.shutdown()
        print(f"[manual-navigation] report: {console.report_path}", flush=True)


if __name__ == "__main__":
    raise SystemExit(main())
