#!/usr/bin/env python3
"""Serve a compact live 2D navigation dashboard for G1 mapping."""

from __future__ import annotations

import argparse
import json
import math
import os
import threading
import time
import webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any
from urllib.parse import urlparse
from urllib.request import urlopen


HTML = r"""<!doctype html>
<html lang="zh-CN">
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width,initial-scale=1">
  <title>G1 Navigation</title>
  <style>
    * { box-sizing: border-box; }
    :root { color-scheme: dark; font-family: Inter, "Noto Sans SC", system-ui, sans-serif; }
    body { margin: 0; background: #111416; color: #e9edef; overflow: hidden; }
    main { height: 100vh; display: grid; grid-template-columns: minmax(260px, 340px) 1fr; }
    aside { border-right: 1px solid #30363a; background: #171b1e; padding: 18px; overflow: auto; }
    h1 { margin: 0 0 4px; font-size: 18px; font-weight: 650; letter-spacing: 0; }
    .stamp { color: #8f9a9f; font-size: 12px; margin-bottom: 20px; }
    .section { border-top: 1px solid #30363a; padding: 15px 0; }
    .label { color: #8f9a9f; font-size: 11px; text-transform: uppercase; margin-bottom: 7px; }
    .value { font: 600 15px ui-monospace, SFMono-Regular, Menlo, monospace; line-height: 1.55; }
    .mode { color: #b7c1c6; font-size: 13px; margin-top: 3px; }
    .arrival { display: flex; align-items: center; gap: 9px; font-size: 15px; font-weight: 650; }
    .dot { width: 10px; height: 10px; border-radius: 50%; background: #e25b52; box-shadow: 0 0 0 4px #e25b5222; }
    .arrived .dot { background: #45bb78; box-shadow: 0 0 0 4px #45bb7822; }
    .metrics { color: #aeb8bd; font-size: 12px; margin-top: 6px; }
    .queue { display: grid; gap: 7px; }
    .queue-item { display: grid; grid-template-columns: 24px 1fr; gap: 8px; padding: 7px 0; border-bottom: 1px solid #272d31; }
    .index { width: 22px; height: 22px; display: grid; place-items: center; border-radius: 50%; background: #d5a642; color: #151515; font-size: 11px; font-weight: 750; }
    .queue-name { font-size: 13px; font-weight: 600; }
    .queue-pos { color: #8f9a9f; font: 11px ui-monospace, SFMono-Regular, Menlo, monospace; margin-top: 2px; }
    .blocked-index { background: #78848a; color: #f5f7f8; }
    .blocked-reason { color: #d89b70; font-size: 11px; margin-top: 2px; }
    .empty { color: #78848a; font-size: 13px; }
    .map-shell { position: relative; min-width: 0; min-height: 0; background: #0c0f10; }
    #map { display: none; }
    #overlay { position: absolute; inset: 0; width: 100%; height: 100%; pointer-events: none; }
    .legend { position: absolute; right: 14px; bottom: 14px; display: flex; gap: 15px; padding: 8px 10px; background: #111416dc; border: 1px solid #30363a; border-radius: 4px; font-size: 11px; color: #b7c1c6; }
    .legend span { display: flex; align-items: center; gap: 6px; }
    .swatch { width: 9px; height: 9px; border-radius: 50%; }
    .robot { background: #22b8cf; } .goal { background: #e25b52; } .queued { background: #d5a642; } .blocked { background: #78848a; }
    #error { position: absolute; left: 16px; bottom: 16px; color: #ffaaa4; background: #381d1d; padding: 8px 10px; display: none; border-radius: 3px; }
    @media (max-width: 760px) {
      body { overflow: auto; }
      main { min-height: 100vh; height: auto; grid-template-columns: 1fr; grid-template-rows: auto 65vh; }
      aside { border-right: 0; border-bottom: 1px solid #30363a; }
    }
  </style>
</head>
<body>
<main>
  <aside>
    <h1>G1 导航状态</h1>
    <div id="stamp" class="stamp">等待数据</div>
    <div class="section">
      <div class="label">自身当前位置 x / y / yaw</div>
      <div id="robotPos" class="value">--</div>
    </div>
    <div class="section">
      <div class="label">当前导航目标 x / y / yaw</div>
      <div id="goalPos" class="value">--</div>
      <div id="goalMode" class="mode">--</div>
    </div>
    <div class="section">
      <div class="label">到达状态</div>
      <div id="arrival" class="arrival"><span class="dot"></span><span>未知</span></div>
      <div id="arrivalMetrics" class="metrics"></div>
    </div>
    <div class="section">
      <div class="label">导航目标点队列</div>
      <div id="queue" class="queue"><div class="empty">暂无目标</div></div>
    </div>
    <div class="section">
      <div class="label">已识别但暂不可达</div>
      <div id="blocked" class="queue"><div class="empty">无</div></div>
    </div>
  </aside>
  <section class="map-shell">
    <img id="map" alt="2D navigation map">
    <canvas id="overlay"></canvas>
    <div class="legend">
      <span><i class="swatch robot"></i>机器人</span>
      <span><i class="swatch goal"></i>当前目标</span>
      <span><i class="swatch queued"></i>队列</span>
      <span><i class="swatch blocked"></i>暂不可达</span>
    </div>
    <div id="error"></div>
  </section>
</main>
<script>
const mapImage = document.getElementById('map');
const canvas = document.getElementById('overlay');
const ctx = canvas.getContext('2d');
let state = null;
const fmt = n => Number.isFinite(Number(n)) ? Number(n).toFixed(2) : '--';
const deg = r => Number.isFinite(Number(r)) ? Number(r) * 180 / Math.PI : NaN;
const poseText = p => Array.isArray(p) ? `${fmt(p[0])} / ${fmt(p[1])} / ${fmt(deg(p[2]))}°` : '--';

function worldToCanvas(x, y) {
  if (!state?.map || !state?.viewport) return null;
  const rect = canvas.getBoundingClientRect();
  const v = state.viewport;
  return [
    (x - v.minX) / (v.maxX - v.minX) * rect.width,
    rect.height - (y - v.minY) / (v.maxY - v.minY) * rect.height,
  ];
}

function computeViewport() {
  const poses = [state?.robot_xyt, state?.goal?.goal_xyt, ...(state?.queue || []).map(q => q.goal_xyt), ...(state?.blocked_objects || []).map(q => q.center_xy)].filter(p => Array.isArray(p));
  if (!poses.length) return {minX: -4, maxX: 4, minY: -4, maxY: 4};
  let minX = Math.min(...poses.map(p => Number(p[0]))), maxX = Math.max(...poses.map(p => Number(p[0])));
  let minY = Math.min(...poses.map(p => Number(p[1]))), maxY = Math.max(...poses.map(p => Number(p[1])));
  const cx = (minX + maxX) / 2, cy = (minY + maxY) / 2;
  let spanX = Math.max(8, maxX - minX + 3.0), spanY = Math.max(8, maxY - minY + 3.0);
  const rect = canvas.getBoundingClientRect();
  const aspect = rect.width / Math.max(1, rect.height);
  if (spanX / spanY < aspect) spanX = spanY * aspect; else spanY = spanX / aspect;
  return {minX: cx - spanX / 2, maxX: cx + spanX / 2, minY: cy - spanY / 2, maxY: cy + spanY / 2};
}

function marker(pose, color, label, radius) {
  if (!Array.isArray(pose)) return;
  const p = worldToCanvas(pose[0], pose[1]);
  if (!p) return;
  ctx.beginPath(); ctx.arc(p[0], p[1], radius, 0, Math.PI * 2);
  ctx.fillStyle = color; ctx.fill(); ctx.lineWidth = 2; ctx.strokeStyle = '#111416'; ctx.stroke();
  if (Number.isFinite(Number(pose[2]))) {
    ctx.beginPath(); ctx.moveTo(p[0], p[1]);
    ctx.lineTo(p[0] + Math.cos(pose[2]) * 22, p[1] - Math.sin(pose[2]) * 22);
    ctx.lineWidth = 3; ctx.strokeStyle = color; ctx.stroke();
  }
  if (label) {
    ctx.font = '600 12px system-ui'; ctx.fillStyle = '#f5f7f8';
    ctx.fillText(label, p[0] + radius + 5, p[1] - radius - 2);
  }
}

function draw() {
  const rect = canvas.getBoundingClientRect();
  const dpr = window.devicePixelRatio || 1;
  canvas.width = Math.round(rect.width * dpr); canvas.height = Math.round(rect.height * dpr);
  ctx.setTransform(dpr, 0, 0, dpr, 0, 0); ctx.fillStyle = '#202223'; ctx.fillRect(0, 0, rect.width, rect.height);
  state.viewport = computeViewport();
  if (mapImage.naturalWidth && state?.map) {
    const v = state.viewport, origin = state.map.origin_xy_m, res = state.map.resolution;
    const sx = (v.minX - origin[0]) / res;
    const sy = mapImage.naturalHeight - (v.maxY - origin[1]) / res;
    const sw = (v.maxX - v.minX) / res;
    const sh = (v.maxY - v.minY) / res;
    ctx.drawImage(mapImage, sx, sy, sw, sh, 0, 0, rect.width, rect.height);
  }
  (state?.queue || []).forEach((item, i) => marker(item.goal_xyt, '#d5a642', String(i + 1), 6));
  (state?.blocked_objects || []).forEach(item => marker(item.center_xy, '#78848a', item.object_id || item.class_name || '暂不可达', 6));
  marker(state?.goal?.goal_xyt, '#e25b52', '目标', 8);
  marker(state?.robot_xyt, '#22b8cf', 'G1', 8);
}

function render(s) {
  state = s;
  document.getElementById('stamp').textContent = `数据 ${s.updated_at} · 帧龄 ${fmt(s.data_age_sec)} s · 地图帧 ${s.obs_id ?? '--'}`;
  document.getElementById('robotPos').textContent = poseText(s.robot_xyt);
  document.getElementById('goalPos').textContent = poseText(s.goal?.goal_xyt);
  document.getElementById('goalMode').textContent = s.goal ? `${s.goal.mode || 'unknown'}${s.goal.target_name ? ' · ' + s.goal.target_name : ''}` : '暂无当前目标';
  const arrival = document.getElementById('arrival');
  const arrived = s.arrival?.known && s.arrival?.arrived;
  arrival.className = 'arrival' + (arrived ? ' arrived' : '');
  arrival.innerHTML = `<span class="dot"></span><span>${s.arrival?.known ? (arrived ? '已到达' : '未到达') : '未知'}</span>`;
  if (s.arrival?.known) {
    const distanceOk = Number(s.arrival.distance_m) <= Number(s.arrival.distance_threshold_m);
    const yawOk = Number(s.arrival.yaw_error_deg) <= Number(s.arrival.yaw_threshold_deg);
    document.getElementById('arrivalMetrics').textContent = `距离 ${fmt(s.arrival.distance_m)} m（${distanceOk ? '通过' : '未通过'}） · 朝向误差 ${fmt(s.arrival.yaw_error_deg)}°（${yawOk ? '通过' : '未通过'}）`;
  } else {
    document.getElementById('arrivalMetrics').textContent = '';
  }
  const queue = document.getElementById('queue');
  queue.innerHTML = s.queue?.length ? s.queue.map((q, i) => `<div class="queue-item"><span class="index">${i + 1}</span><div><div class="queue-name">${q.object_id || q.class_name || '目标'}</div><div class="queue-pos">${poseText(q.goal_xyt)}</div></div></div>`).join('') : '<div class="empty">暂无检查目标</div>';
  const blocked = document.getElementById('blocked');
  blocked.innerHTML = s.blocked_objects?.length ? s.blocked_objects.map(q => `<div class="queue-item"><span class="index blocked-index">!</span><div><div class="queue-name">${q.object_id || q.class_name || '目标'}</div><div class="queue-pos">中心 ${Array.isArray(q.center_xy) ? `${fmt(q.center_xy[0])} / ${fmt(q.center_xy[1])}` : '--'}</div><div class="blocked-reason">等待探索出可达观测位</div></div></div>`).join('') : '<div class="empty">无</div>';
  if (mapImage.dataset.version !== String(s.map?.version)) {
    mapImage.dataset.version = String(s.map?.version);
    mapImage.src = `/map.png?v=${s.map?.version || Date.now()}`;
  } else draw();
}

async function refresh() {
  try {
    const res = await fetch('/api/status', {cache: 'no-store'});
    if (!res.ok) throw new Error(await res.text());
    render(await res.json()); document.getElementById('error').style.display = 'none';
  } catch (e) {
    const box = document.getElementById('error'); box.textContent = e.message; box.style.display = 'block';
  }
}
mapImage.addEventListener('load', draw);
window.addEventListener('resize', draw);
refresh(); setInterval(refresh, 1000);
</script>
</body>
</html>"""


def load_json(path: Path) -> dict[str, Any]:
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
        return payload if isinstance(payload, dict) else {}
    except (OSError, json.JSONDecodeError):
        return {}


def normalize_angle(angle: float) -> float:
    return (angle + math.pi) % (2.0 * math.pi) - math.pi


def robot_pose(nav_map: dict[str, Any], live: dict[str, Any], queue: dict[str, Any]) -> list[float] | None:
    pose = nav_map.get("robot_xyt")
    if isinstance(pose, list) and len(pose) >= 3:
        return [float(pose[0]), float(pose[1]), float(pose[2])]
    frame = live.get("latest_frame") if isinstance(live.get("latest_frame"), dict) else {}
    matrix = frame.get("base_pose")
    if isinstance(matrix, list) and len(matrix) >= 2:
        try:
            return [float(matrix[0][3]), float(matrix[1][3]), math.atan2(float(matrix[1][0]), float(matrix[0][0]))]
        except (IndexError, TypeError, ValueError):
            pass
    pose = queue.get("robot_xyt")
    if isinstance(pose, list) and len(pose) >= 3:
        return [float(pose[0]), float(pose[1]), float(pose[2])]
    return None


def dashboard_state(output_dir: Path, distance_threshold: float, yaw_threshold_deg: float) -> dict[str, Any]:
    nav_map_path = output_dir / "nav_map_latest.json"
    nav_goal_path = output_dir / "navigation_goal_latest.json"
    queue_path = output_dir / "inspection_goal_queue_latest.json"
    live_path = output_dir / "live_status.json"
    nav_map = load_json(nav_map_path)
    nav_goal = load_json(nav_goal_path)
    queue_payload = load_json(queue_path)
    live = load_json(live_path)
    robot = robot_pose(nav_map, live, queue_payload)
    queue = queue_payload.get("queue") if isinstance(queue_payload.get("queue"), list) else []
    queue = [item for item in queue if isinstance(item, dict) and isinstance(item.get("goal_xyt"), list)]
    blocked_objects = queue_payload.get("blocked_objects") if isinstance(queue_payload.get("blocked_objects"), list) else []
    blocked_objects = [
        item for item in blocked_objects
        if isinstance(item, dict) and isinstance(item.get("center_xy"), list)
    ]
    selected = queue_payload.get("selected") if isinstance(queue_payload.get("selected"), dict) else None
    if queue:
        if not isinstance(selected, dict) or not isinstance(selected.get("goal_xyt"), list):
            selected = queue[0]
        effective_goal = {
            "mode": "inspect_support_object",
            "goal_xyt": selected.get("goal_xyt"),
            "target_object": {
                "object_id": selected.get("object_id"),
                "class_name": selected.get("class_name"),
            },
        }
    else:
        effective_goal = nav_goal
        if nav_goal.get("mode") == "frontier_exploration" and isinstance(nav_goal.get("goal_xyt"), list):
            queue = [
                {
                    "object_id": "frontier_exploration",
                    "class_name": "frontier",
                    "goal_xyt": nav_goal.get("goal_xyt"),
                }
            ]
    goal_pose = effective_goal.get("goal_xyt")
    arrival: dict[str, Any] = {"known": False, "arrived": False}
    if robot and isinstance(goal_pose, list) and len(goal_pose) >= 2:
        distance = math.hypot(float(goal_pose[0]) - robot[0], float(goal_pose[1]) - robot[1])
        yaw_error = None
        if len(goal_pose) >= 3:
            yaw_error = abs(math.degrees(normalize_angle(float(goal_pose[2]) - robot[2])))
        arrived = distance <= distance_threshold and (yaw_error is None or yaw_error <= yaw_threshold_deg)
        arrival = {
            "known": True,
            "arrived": arrived,
            "distance_m": distance,
            "yaw_error_deg": yaw_error,
            "distance_threshold_m": distance_threshold,
            "yaw_threshold_deg": yaw_threshold_deg,
        }
    target = effective_goal.get("target_object") if isinstance(effective_goal.get("target_object"), dict) else {}
    map_version = nav_map_path.stat().st_mtime_ns if nav_map_path.exists() else 0
    source_paths = [path for path in (nav_map_path, nav_goal_path, live_path) if path.exists()]
    latest_mtime = max((path.stat().st_mtime for path in source_paths), default=time.time())
    return {
        "updated_at": time.strftime("%H:%M:%S", time.localtime(latest_mtime)),
        "data_age_sec": max(0.0, time.time() - latest_mtime),
        "obs_id": nav_goal.get("obs_id", live.get("processed_keyframes")),
        "robot_xyt": robot,
        "goal": {
            "mode": effective_goal.get("mode"),
            "goal_xyt": goal_pose,
            "target_name": target.get("object_id") or target.get("class_name"),
        } if isinstance(goal_pose, list) else None,
        "arrival": arrival,
        "queue": queue,
        "blocked_objects": blocked_objects,
        "map": {
            "origin_xy_m": nav_map.get("origin_xy_m", [0.0, 0.0]),
            "resolution": nav_map.get("exported_resolution_m_per_pixel", nav_map.get("grid_resolution_m", 0.1)),
            "version": map_version,
        },
    }


def make_handler(output_dir: Path, distance_threshold: float, yaw_threshold_deg: float) -> type[BaseHTTPRequestHandler]:
    class Handler(BaseHTTPRequestHandler):
        def send_bytes(self, body: bytes, content_type: str, status: int = 200) -> None:
            self.send_response(status)
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self) -> None:  # noqa: N802
            path = urlparse(self.path).path
            if path == "/":
                self.send_bytes(HTML.encode("utf-8"), "text/html; charset=utf-8")
                return
            if path == "/api/status":
                body = json.dumps(
                    dashboard_state(output_dir, distance_threshold, yaw_threshold_deg),
                    ensure_ascii=False,
                ).encode("utf-8")
                self.send_bytes(body, "application/json; charset=utf-8")
                return
            if path == "/map.png":
                image_path = output_dir / "nav_map_latest.png"
                if image_path.exists():
                    self.send_bytes(image_path.read_bytes(), "image/png")
                else:
                    self.send_bytes(b"map image not created yet", "text/plain; charset=utf-8", 404)
                return
            self.send_bytes(b"not found", "text/plain; charset=utf-8", 404)

        def log_message(self, fmt: str, *args: Any) -> None:
            if self.path.startswith("/api/status") or self.path.startswith("/map.png"):
                return
            super().log_message(fmt, *args)

    return Handler


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output-dir", default=os.environ.get("OUT", ""))
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument("--arrival-distance-m", type=float, default=1.0)
    parser.add_argument("--arrival-yaw-deg", type=float, default=25.0)
    parser.add_argument("--no-browser", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if not args.output_dir:
        raise SystemExit("Missing --output-dir and OUT is not set. Run: source /tmp/g1_dream_last_run.env")
    output_dir = Path(args.output_dir).expanduser().resolve()
    if not output_dir.exists():
        raise SystemExit(f"Output directory does not exist: {output_dir}")
    browser_host = "127.0.0.1" if args.host in {"0.0.0.0", "::"} else args.host
    url = f"http://{browser_host}:{args.port}/"
    try:
        server = ThreadingHTTPServer(
            (args.host, args.port),
            make_handler(output_dir, float(args.arrival_distance_m), float(args.arrival_yaw_deg)),
        )
    except OSError as exc:
        if exc.errno != 98:
            raise
        try:
            with urlopen(f"{url}api/status", timeout=1.0) as response:
                existing = json.loads(response.read().decode("utf-8"))
            if not isinstance(existing, dict) or "robot_xyt" not in existing:
                raise ValueError("unexpected status response")
        except Exception as probe_error:
            raise SystemExit(
                f"Port {args.port} is occupied by another program. Choose another port, for example --port {args.port + 1}."
            ) from probe_error
        print(f"[g1-nav-dashboard] already running: {url}", flush=True)
        if not args.no_browser:
            webbrowser.open(url)
        return
    print(f"[g1-nav-dashboard] OUT={output_dir}", flush=True)
    print(f"[g1-nav-dashboard] {url}", flush=True)
    if not args.no_browser:
        threading.Timer(0.5, lambda: webbrowser.open(url)).start()
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()


if __name__ == "__main__":
    main()
