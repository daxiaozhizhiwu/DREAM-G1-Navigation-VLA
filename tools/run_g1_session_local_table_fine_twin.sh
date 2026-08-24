#!/usr/bin/env bash
set -Eeuo pipefail

ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

STAMP="$(date +%Y%m%d_%H%M%S)"
OUTPUT_DIR="${OUTPUT_DIR:-$ROOT/debug/g1_session_local_table_fine_twin_$STAMP}"
SEMANTIC_DIR="$OUTPUT_DIR/semantic/$(basename "$OUTPUT_DIR")"
STATIC_GOAL_NAME="session_local_static_table_goal.json"
STATIC_GOAL="$SEMANTIC_DIR/$STATIC_GOAL_NAME"
export OUTPUT_DIR
export G1_TELEOP_POSE_PUBLISH_TOPIC="${G1_TELEOP_POSE_PUBLISH_TOPIC:-/dream/teleop/fast_lio_pose_full}"

COKE_MOTION_PROFILE="${COKE_MOTION_PROFILE:-dynamic}"
case "$COKE_MOTION_PROFILE" in
  dynamic)
    HUMAN_HAND_OBJECT_MOTION="${HUMAN_HAND_OBJECT_MOTION:-1}"
    STATIC_SUPPORTED_OBJECTS="${STATIC_SUPPORTED_OBJECTS:-0}"
    ;;
  static)
    HUMAN_HAND_OBJECT_MOTION="${HUMAN_HAND_OBJECT_MOTION:-0}"
    STATIC_SUPPORTED_OBJECTS="${STATIC_SUPPORTED_OBJECTS:-1}"
    ;;
  *)
    echo "COKE_MOTION_PROFILE must be dynamic or static" >&2
    exit 2
    ;;
esac
if [[ "$HUMAN_HAND_OBJECT_MOTION" == 1 && "$STATIC_SUPPORTED_OBJECTS" == 1 ]]; then
  echo "dynamic hand motion and static support locking are mutually exclusive" >&2
  exit 2
fi
export COKE_MOTION_PROFILE HUMAN_HAND_OBJECT_MOTION STATIC_SUPPORTED_OBJECTS

# Keep local ZMQ servers outside Linux's default ephemeral client-port range
# (32768-60999), where an IDE/browser connection can randomly occupy a port.
export RGBD_RELAY_PORT="${RGBD_RELAY_PORT:-26120}"
export RGBD_CONTROL_PORT="${RGBD_CONTROL_PORT:-26121}"
export RGBD_FANOUT_ENDPOINT="${RGBD_FANOUT_ENDPOINT:-tcp://127.0.0.1:26122}"
export FOUNDATIONPOSE_STATE_ENDPOINT="${FOUNDATIONPOSE_STATE_ENDPOINT:-tcp://127.0.0.1:26123}"
export FOUNDATIONPOSE_DIAGNOSTIC_ENDPOINT="${FOUNDATIONPOSE_DIAGNOSTIC_ENDPOINT:-tcp://127.0.0.1:26124}"
export TRACKED_STATE_ENDPOINT="${TRACKED_STATE_ENDPOINT:-tcp://127.0.0.1:26125}"
export MANIPULATION_BIND_ENDPOINT="${MANIPULATION_BIND_ENDPOINT:-tcp://0.0.0.0:26126}"
export ATTACHMENT_EVENT_ENDPOINT="${ATTACHMENT_EVENT_ENDPOINT:-tcp://0.0.0.0:26127}"
export FOUNDATIONPOSE_HEALTH_ENDPOINT="${FOUNDATIONPOSE_HEALTH_ENDPOINT:-tcp://127.0.0.1:26128}"
export FAULT_BIND_ENDPOINT="${FAULT_BIND_ENDPOINT:-tcp://0.0.0.0:26129}"
export FAULT_OUTPUT_ENDPOINT="${FAULT_OUTPUT_ENDPOINT:-tcp://127.0.0.1:26129}"
export G1_FK_PORT="${G1_FK_PORT:-26031}"
export NVBLOX_MESH_BIND_ENDPOINT="${NVBLOX_MESH_BIND_ENDPOINT:-tcp://0.0.0.0:26050}"
export NVBLOX_MESH_ENDPOINT="${NVBLOX_MESH_ENDPOINT:-tcp://127.0.0.1:26050}"

# A monitor terminal cannot inherit OUTPUT_DIR from the blocking launcher.
# Export only non-secret paths; notably the API key is never written here.
SESSION_ENV="${G1_SESSION_LOCAL_FINE_TWIN_ENV:-/tmp/g1_session_local_fine_twin_last.env}"
SESSION_ENV_TMP="${SESSION_ENV}.$$"
umask 077
{
  printf 'export G1_SESSION_LOCAL_FINE_TWIN_RUN_DIR=%q\n' "$OUTPUT_DIR"
  printf 'export G1_SESSION_LOCAL_FINE_TWIN_SEMANTIC_DIR=%q\n' "$SEMANTIC_DIR"
} > "$SESSION_ENV_TMP"
mv -f -- "$SESSION_ENV_TMP" "$SESSION_ENV"

# This mode deliberately has no transform to the reviewed map.  Clear stale
# shell state so a previous navigation/relocalization run cannot silently load
# reviewed assets or a dispatch gate.
unset G1_FIXED_COARSE_BUNDLE
unset G1_RESUME_MAP
unset G1_RESUME_POSE_MODE
unset G1_RESUME_CURRENT_MAP_XYT
unset G1_SURVEYED_REVIEWED_POSE_ACK
unset G1_RELOCALIZATION_ONLY
unset RELOCALIZATION_PRIOR_FILE
unset DREAM_NAVIGATION_LIVE_API_ACK
unset DISPATCH_ENABLE_FILE
unset MAP_REFERENCE_ALIGNMENT

echo "[session-local-table] 坐标范围：本次 FAST-LIO 会话 map。"
echo "[session-local-table] DREAM 独占全姿态话题：$G1_TELEOP_POSE_PUBLISH_TOPIC"
echo "[session-local-table] 不重定位、不加载旧审核 Mesh、不连接导航主机、不发布运动。"
echo "[session-local-table] 请在启动前让机器人面向小桌，并让小桌与可乐完整进入 RGB-D 视野。"
echo "[session-local-table] 首个有效 RGB-D/位姿及可见小桌父节点就绪后立即进行 VLM 细检；无到达位姿门禁。"
echo "[session-local-table] 可乐位姿模式：$COKE_MOTION_PROFILE（dynamic 为默认，不施加桌面/竖直锁定）。"
if [[ "${G1_REUSE_NAVIGATION_TERMINAL1:-0}" == 1 ]]; then
  echo "[session-local-table] 只读复用现有 /localization/odom_nav 与 /g1_lidar_slam/map_nav；不启停 NX/SONIC。"
fi
echo "[session-local-table] 监控终端先执行：source $SESSION_ENV"

/home/dream/miniforge3/envs/dream/bin/python - "$SEMANTIC_DIR" "$STATIC_GOAL" <<'PY' &
import json
import os
import sys
import time
from pathlib import Path

semantic_dir, destination = map(Path, sys.argv[1:])
last_status = ""

while True:
    try:
        graph_root = semantic_dir / "scene_graph"
        graph_candidates = [
            path
            for pattern in (
                "**/persistent_scene_objects.json",
                "**/scene_objects.json",
            )
            for path in graph_root.glob(pattern)
            if path.is_file()
        ]
        if not graph_candidates:
            raise FileNotFoundError("live_scene_graph_not_ready")
        graph_path = max(
            graph_candidates,
            key=lambda path: path.stat().st_mtime_ns,
        )
        objects_payload = json.loads(graph_path.read_text())
        objects = objects_payload.get("objects") or []
        candidates = []
        for raw_item in objects:
            item = (
                {**raw_item, **raw_item["latest_object"]}
                if isinstance(raw_item, dict)
                and isinstance(raw_item.get("latest_object"), dict)
                else raw_item
            )
            if not isinstance(item, dict):
                continue
            if str(item.get("class_name") or "").strip().lower() != "table":
                continue
            if str(item.get("state") or "active").lower() != "active":
                continue
            center = item.get("center")
            if not (isinstance(center, list) and len(center) >= 3):
                continue
            geometry = item.get("geometry_stats") or {}
            support_z = geometry.get("support_surface_z")
            try:
                support_z = float(support_z)
                center_z = float(center[2])
            except (TypeError, ValueError):
                continue
            # Reject floor/wall fragments that the coarse detector may label
            # as table during its first few frames. The intended small table
            # has a raised horizontal support surface in the session frame.
            if not (0.35 <= support_z <= 1.20 and 0.20 <= center_z <= 1.30):
                continue
            observed = int(item.get("observed_snapshots") or 1)
            confidence = float(item.get("confidence") or 0.0)
            candidates.append((observed, confidence, support_z, item))
        if not candidates:
            message = "等待首批 RGB-D 场景图确认视野中的抬高小桌支撑面"
            if message != last_status:
                print("[session-local-table] " + message, flush=True)
                last_status = message
            time.sleep(0.5)
            continue
        _, _, support_z, table = max(
            candidates,
            key=lambda value: (value[0], value[1]),
        )
        table_id = str(table.get("object_id") or "session_local_table")
        center = table.get("center") or []
        goal = {
            "ok": True,
            "mode": "inspect_support_object",
            "priority": 100,
            "reason": "startup-immediate fine inspection in current FAST-LIO session frame",
            "goal_frame_id": "map",
            "target_object": {
                "object_id": table_id,
                "class_name": "table",
                "state": "active",
                "center_xy": [float(center[0]), float(center[1])],
                "support_surface_z_m": support_z,
            },
            "source": "first_visible_live_raised_table_startup_trigger",
            "source_scene_graph": str(graph_path),
            "trigger_mode": "startup_immediate_no_navigation_arrival",
            "coordinate_scope": "current_fast_lio_session_only",
            "reviewed_map_alignment": False,
            "motion_command_published": False,
        }
        destination.parent.mkdir(parents=True, exist_ok=True)
        temporary = destination.with_suffix(".tmp")
        temporary.write_text(json.dumps(goal, ensure_ascii=False, indent=2) + "\n")
        os.replace(temporary, destination)
        print(
            f"[session-local-table] 已确认可见小桌 {table_id}（支撑面 z={support_z:.3f}m），"
            f"立即触发 VLM：{destination}",
            flush=True,
        )
        # Keep this exact child alive until the parent cleanup trap runs so its
        # PID cannot be recycled during a long twin session.
        while True:
            time.sleep(60.0)
    except (FileNotFoundError, json.JSONDecodeError, TypeError, ValueError):
        time.sleep(0.5)
PY

GOAL_WRITER_PID=$!
cleanup_goal_writer() {
  kill "$GOAL_WRITER_PID" 2>/dev/null || true
  wait "$GOAL_WRITER_PID" 2>/dev/null || true
}
trap cleanup_goal_writer EXIT INT TERM

# The camera deliberately faces the tabletop at startup, so the dominant
# depth plane is the table rather than z=0 floor. This non-formal,
# session-local test uses the loaded D435i extrinsic directly; timestamped
# map_T_base binding, capture-owned map_T_camera, depth and FoundationPose
# gates remain enabled downstream.
DREAM_HOST_IP="${DREAM_HOST_IP:-192.168.0.185}" \
G1_IP="${G1_IP:-192.168.0.240}" \
G1_SSH="${G1_SSH:-g1-dream}" \
ROBOT_CAMERA_CONFIG="${ROBOT_CAMERA_CONFIG:-$ROOT/configs/robots/g1_d435i_remount_20260812_charuco_ground_candidate.yaml}" \
G1_SESSION_LOCAL_FINE_TWIN=1 \
G1_REVIEWED_INCREMENTAL=0 \
G1_REVIEWED_SESSION_NAVIGATION_MODE=off \
ENABLE_REVIEWED_SESSION_NAVIGATION_SHADOW=0 \
G1_REUSE_NAVIGATION_TERMINAL1="${G1_REUSE_NAVIGATION_TERMINAL1:-0}" \
G1_ALLOW_MAPPING_SONIC_CONTROLLER="${G1_ALLOW_MAPPING_SONIC_CONTROLLER:-0}" \
ENABLE_FINE_INSPECTION=1 \
G1_COARSE_REVIEW_ONLY=0 \
G1_NAVIGATION_GOAL_FILE="$STATIC_GOAL_NAME" \
G1_FINE_TRIGGER_MODE=startup_immediate \
AUTO_SCENE_GRAPH_EVERY=4 \
SUPPORT_SURFACE_MODE=vision \
ENABLE_GROUND_CONSISTENCY_GATE=0 \
MAXIMUM_RGB_NAV_POSE_DELTA_MS="${MAXIMUM_RGB_NAV_POSE_DELTA_MS:-150}" \
MAX_POSE_TF_REJECTION_RATIO="${MAX_POSE_TF_REJECTION_RATIO:-0.001}" \
MAX_OBJECT_BRIDGE_P95_MS="${MAX_OBJECT_BRIDGE_P95_MS:-150}" \
MAX_MESH_BRIDGE_P95_MS="${MAX_MESH_BRIDGE_P95_MS:-650}" \
HUMAN_HAND_OBJECT_MOTION="$HUMAN_HAND_OBJECT_MOTION" \
STATIC_SUPPORTED_OBJECTS="$STATIC_SUPPORTED_OBJECTS" \
RECOVERY_REINITIALIZE_CONFIRMATION_FRAMES="${RECOVERY_REINITIALIZE_CONFIRMATION_FRAMES:-3}" \
MAXIMUM_RECOVERY_PROPOSAL_AREA_RATIO="${MAXIMUM_RECOVERY_PROPOSAL_AREA_RATIO:-0.08}" \
MAXIMUM_RECOVERY_PROPOSAL_WIDTH_RATIO="${MAXIMUM_RECOVERY_PROPOSAL_WIDTH_RATIO:-0.30}" \
MAXIMUM_RECOVERY_PROPOSAL_HEIGHT_RATIO="${MAXIMUM_RECOVERY_PROPOSAL_HEIGHT_RATIO:-0.55}" \
MAXIMUM_RECOVERY_PROPOSAL_WORLD_SPAN_M="${MAXIMUM_RECOVERY_PROPOSAL_WORLD_SPAN_M:-0.24}" \
POSE_TF_READY_ATTEMPTS="${POSE_TF_READY_ATTEMPTS:-840}" \
GROUND_GATE_MAXIMUM_FRAMES="${GROUND_GATE_MAXIMUM_FRAMES:-1200}" \
G1_POST_INSPECTION_HOLD_SEC="${G1_POST_INSPECTION_HOLD_SEC:-10}" \
REQUIRE_TWIN_ACCEPTANCE=1 \
ALLOW_EMPTY_OBJECT_STREAM=0 \
ALLOW_UNVALIDATED_CAMERA_EXTRINSIC=1 \
FORMAL_ACCEPTANCE=0 \
OMNI_KIT_ACCEPT_EULA=YES \
HEADLESS="${HEADLESS:-0}" \
DURATION_SEC="${DURATION_SEC:-1200}" \
OUTPUT_DIR="$OUTPUT_DIR" \
bash tools/run_g1_complete_teleop_twin.sh

cleanup_goal_writer
trap - EXIT INT TERM

echo "[session-local-table] 运行结束。执行以下命令验收："
echo "/home/dream/miniforge3/envs/dream/bin/python tools/verify_g1_session_local_table_fine_twin.py --run-dir '$OUTPUT_DIR'"
