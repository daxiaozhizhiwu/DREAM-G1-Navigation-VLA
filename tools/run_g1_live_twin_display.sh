#!/usr/bin/env bash
set -eo pipefail

ROOT="${DREAM_ROOT:-/home/fq/BJHYZJ_FQ/DREAM}"
DREAM_ENV_BIN="${DREAM_ENV_BIN:-/home/fq/miniforge3/envs/dream/bin}"
CONDA_BIN="${CONDA_BIN:-/home/fq/miniforge3/bin/conda}"
G1_SSH="${G1_SSH:-g1-dream}"
G1_IP="${G1_IP:-192.168.0.240}"
STATE_PORT="${G1_STATE_PORT:-56030}"
FK_PORT="${G1_FK_PORT:-56031}"
LIVE_MAP_SESSION_CONTRACT="${LIVE_MAP_SESSION_CONTRACT:-}"
if [[ -n "$LIVE_MAP_SESSION_CONTRACT" ]]; then
  CALIBRATION="${SIM_MAP_CALIBRATION:-$LIVE_MAP_SESSION_CONTRACT}"
else
  CALIBRATION="${SIM_MAP_CALIBRATION:-$ROOT/configs/twin/sim_map_calibration.diagnostic_identity.json}"
fi
STAMP="$(date +%Y%m%d_%H%M%S)"
OUT="${OUT:-$ROOT/debug/g1_live_twin_display_$STAMP}"

if [[ ! -x "$DREAM_ENV_BIN/python" ]]; then
  echo "dream Python executable not found: $DREAM_ENV_BIN/python" >&2
  exit 2
fi
if [[ ! -x "$CONDA_BIN" ]]; then
  echo "Conda executable not found: $CONDA_BIN" >&2
  exit 2
fi
if [[ "${HEADLESS:-0}" != 1 && ! -x "$DREAM_ENV_BIN/rerun" ]]; then
  echo "Rerun Viewer executable not found: $DREAM_ENV_BIN/rerun" >&2
  exit 2
fi

if [[ -e "$OUT" ]]; then
  echo "refusing existing output directory: $OUT" >&2
  exit 2
fi
mkdir -p "$OUT/omnigibson" "$OUT/rerun"

odom_relay_pid=""
state_pid=""
rerun_pid=""

cleanup() {
  trap - EXIT INT TERM
  for pid in "$rerun_pid" "$state_pid" "$odom_relay_pid"; do
    if [[ -n "$pid" ]]; then
      kill "$pid" 2>/dev/null || true
    fi
  done
  for pid in "$rerun_pid" "$state_pid" "$odom_relay_pid"; do
    if [[ -n "$pid" ]]; then
      wait "$pid" 2>/dev/null || true
    fi
  done
  if [[ -n "$odom_relay_pid" && "${G1_ODOM_UDP_PORT:-0}" != 0 && -z "$LIVE_MAP_SESSION_CONTRACT" ]]; then
    ssh "$G1_SSH" \
      "pid=\$(pgrep -f '^/usr/bin/python3 /home/dev/g1_odom_udp_sender.py .*--port ${G1_ODOM_UDP_PORT}([[:space:]]|$)' | head -1); if [ -n \"\$pid\" ]; then kill -INT \"\$pid\"; fi" \
      >/dev/null 2>&1 || true
  fi
}
trap cleanup EXIT INT TERM

if [[ "${G1_ODOM_UDP_PORT:-0}" != 0 ]]; then
  if [[ -n "$LIVE_MAP_SESSION_CONTRACT" ]]; then
    source /opt/ros/humble/setup.bash
    export ROS_DOMAIN_ID="${ROS_DOMAIN_ID:-50}"
    export ROS_LOCALHOST_ONLY="${ROS_LOCALHOST_ONLY:-0}"
    export RMW_IMPLEMENTATION="${RMW_IMPLEMENTATION:-rmw_fastrtps_cpp}"
    NAVIGATION_POSE_TOPIC="$($DREAM_ENV_BIN/python - "$LIVE_MAP_SESSION_CONTRACT" <<'PY'
import json, sys
print(json.load(open(sys.argv[1], encoding="utf-8"))["navigation_pose_topic"])
PY
)"
    "$DREAM_ENV_BIN/python" "$ROOT/tools/g1_odom_udp_sender.py" \
      --odom-topic "$NAVIGATION_POSE_TOPIC" --host 127.0.0.1 \
      --port "$G1_ODOM_UDP_PORT" --qos-reliability reliable \
      --max-send-hz 50 --timestamp-mode source \
      > "$OUT/navigation_map_pose_sender.log" 2>&1 &
    odom_relay_pid=$!
  else
    : "${DREAM_HOST_IP:?Set DREAM_HOST_IP to the host address reachable from G1 when G1_ODOM_UDP_PORT is enabled}"
    existing_odom="$(ssh "$G1_SSH" "pgrep -f '^/usr/bin/python3 /home/dev/g1_odom_udp_sender.py .*--port ${G1_ODOM_UDP_PORT}([[:space:]]|$)' || true")"
    if [[ -n "$existing_odom" ]]; then
      echo "refusing to start a duplicate G1 odom relay on port ${G1_ODOM_UDP_PORT}: ${existing_odom}" >&2
      exit 3
    fi
    ssh "$G1_SSH" \
      "source /opt/ros/humble/setup.bash; export ROS_DOMAIN_ID=0 RMW_IMPLEMENTATION=rmw_cyclonedds_cpp ROS_DISABLE_DAEMON=1; unset ROS_LOCALHOST_ONLY; exec /usr/bin/python3 /home/dev/g1_odom_udp_sender.py --odom-topic /dog_odom --host $DREAM_HOST_IP --port $G1_ODOM_UDP_PORT --qos-reliability reliable --max-send-hz 50 --timestamp-mode wall" \
      > "$OUT/g1_odom_sender.log" 2>&1 &
    odom_relay_pid=$!
  fi
fi

calibration_args=(--sim-map-calibration "$CALIBRATION")
if [[ -n "${MAP_REFERENCE_ALIGNMENT:-}" ]]; then
  if [[ -n "$LIVE_MAP_SESSION_CONTRACT" ]]; then
    echo "MAP_REFERENCE_ALIGNMENT is incompatible with LIVE_MAP_SESSION_CONTRACT" >&2
    exit 2
  fi
  calibration_args+=(--map-reference-alignment "$MAP_REFERENCE_ALIGNMENT")
fi
if [[ "${ALLOW_DIAGNOSTIC_CALIBRATION:-0}" == 1 ]]; then
  calibration_args+=(--allow-diagnostic-calibration)
  calibration_args+=(--diagnostic-root-z-offset-m "${DIAGNOSTIC_ROOT_Z_OFFSET_M:-0.13}")
elif [[ "${DIAGNOSTIC_ROOT_Z_OFFSET_M:-0}" != 0 ]]; then
  echo "DIAGNOSTIC_ROOT_Z_OFFSET_M is only allowed with ALLOW_DIAGNOSTIC_CALIBRATION=1" >&2
  exit 2
fi
if [[ "${ALLOW_DIAGNOSTIC_MAP_REFERENCE_ALIGNMENT:-0}" == 1 ]]; then
  calibration_args+=(--allow-diagnostic-map-reference-alignment)
fi
headless_args=()
viewer_args=()
rerun_args=()
joint_args=()
duration_args=()
if [[ "${DURATION_SEC:-0}" != 0 ]]; then
  duration_args+=(--duration-sec "$DURATION_SEC")
fi
rerun_duration_args=()
object_mirror_args=()
object_rerun_args=()
scene_mirror_args=()
scene_rerun_args=()
live_source_args=()
nvblox_source_args=()
if [[ "${FIXED_VIEWER_CAMERA:-0}" == 1 ]]; then
  viewer_args+=(--fixed-viewer-camera)
  viewer_args+=(--viewer-camera-position-m "${VIEWER_CAMERA_POSITION_X_M:-1.25}" "${VIEWER_CAMERA_POSITION_Y_M:--1.45}" "${VIEWER_CAMERA_POSITION_Z_M:-1.35}")
  viewer_args+=(--viewer-camera-target-m "${VIEWER_CAMERA_TARGET_X_M:--0.32}" "${VIEWER_CAMERA_TARGET_Y_M:-0.0}" "${VIEWER_CAMERA_TARGET_Z_M:-0.82}")
elif [[ "${FIXED_VIEWER_CAMERA:-0}" != 0 ]]; then
  echo "FIXED_VIEWER_CAMERA must be 0 or 1" >&2
  exit 2
fi
if [[ "${DIAGNOSTIC_ROOT_PRESENTATION_YAW_OFFSET_DEG:-0}" != 0 ]]; then
  viewer_args+=(--diagnostic-root-presentation-yaw-offset-deg "${DIAGNOSTIC_ROOT_PRESENTATION_YAW_OFFSET_DEG}")
fi
if [[ "${DIAGNOSTIC_ANCHOR_ROOT_YAW_TO_FIRST_SAMPLE:-0}" == 1 ]]; then
  viewer_args+=(--diagnostic-anchor-root-yaw-to-first-sample)
elif [[ "${DIAGNOSTIC_ANCHOR_ROOT_YAW_TO_FIRST_SAMPLE:-0}" != 0 ]]; then
  echo "DIAGNOSTIC_ANCHOR_ROOT_YAW_TO_FIRST_SAMPLE must be 0 or 1" >&2
  exit 2
fi
if [[ "${DIAGNOSTIC_ANCHOR_ROOT_PLANAR_TO_FIRST_SAMPLE:-0}" == 1 ]]; then
  viewer_args+=(--diagnostic-anchor-root-planar-to-first-sample)
elif [[ "${DIAGNOSTIC_ANCHOR_ROOT_PLANAR_TO_FIRST_SAMPLE:-0}" != 0 ]]; then
  echo "DIAGNOSTIC_ANCHOR_ROOT_PLANAR_TO_FIRST_SAMPLE must be 0 or 1" >&2
  exit 2
fi
if [[ "${REQUIRE_LIVE_G1:-1}" == 1 ]]; then
  live_source_args+=(--require-live-g1)
elif [[ "${REQUIRE_LIVE_G1:-1}" != 0 ]]; then
  echo "REQUIRE_LIVE_G1 must be 0 or 1" >&2
  exit 2
fi
if [[ -n "${OBJECT_ESTIMATE_ENDPOINT:-}" ]]; then
  object_mirror_args+=(--object-estimate-subscribe-endpoint "$OBJECT_ESTIMATE_ENDPOINT")
  object_mirror_args+=(--object-asset-registry "${OBJECT_ASSET_REGISTRY:-$ROOT/configs/twin/assets.coke_can_demo.json}")
  object_mirror_args+=(--object-pool-size "${OBJECT_POOL_SIZE:-3}")
  object_mirror_args+=(--object-interpolation-delay-ms "${OBJECT_INTERPOLATION_DELAY_MS:-50}")
  object_mirror_args+=(--object-display-max-linear-speed-mps "${OBJECT_DISPLAY_MAX_LINEAR_SPEED_MPS:-0}")
  object_mirror_args+=(--object-display-max-angular-speed-deg-s "${OBJECT_DISPLAY_MAX_ANGULAR_SPEED_DEG_S:-0}")
  if [[ "${DISABLE_OBJECT_INTERPOLATION:-0}" == 1 ]]; then
    object_mirror_args+=(--disable-object-interpolation)
  elif [[ "${DISABLE_OBJECT_INTERPOLATION:-0}" != 0 ]]; then
    echo "DISABLE_OBJECT_INTERPOLATION must be 0 or 1" >&2
    exit 2
  fi
  object_rerun_args+=(--object-estimate-subscribe-endpoint "$OBJECT_ESTIMATE_ENDPOINT")
  object_rerun_args+=(--sim-map-calibration "$CALIBRATION")
  object_rerun_args+=(--object-max-updates-per-loop "${OBJECT_MAX_UPDATES_PER_LOOP:-3}")
  if [[ "${ALLOW_EMPTY_OBJECT_STREAM:-0}" == 1 ]]; then
    object_mirror_args+=(--allow-empty-object-stream)
  elif [[ "${ALLOW_EMPTY_OBJECT_STREAM:-0}" != 0 ]]; then
    echo "ALLOW_EMPTY_OBJECT_STREAM must be 0 or 1" >&2
    exit 2
  fi
  if [[ "${OBJECT_ACCEPT_DIAGNOSTIC_WORLD_AS_SIM:-0}" == 1 ]]; then
    object_mirror_args+=(--accept-diagnostic-world-frame-as-sim)
    object_rerun_args+=(--accept-diagnostic-world-frame-as-sim)
  fi
fi
if [[ -n "${MAP_POINTCLOUD:-}" ]]; then
  if [[ ! -f "$MAP_POINTCLOUD" ]]; then
    echo "MAP_POINTCLOUD not found: $MAP_POINTCLOUD" >&2
    exit 2
  fi
  if [[ "${OMNIGIBSON_SHOW_MAP_POINTCLOUD:-1}" == 1 ]]; then
    scene_mirror_args+=(--map-pointcloud "$MAP_POINTCLOUD")
  elif [[ "${OMNIGIBSON_SHOW_MAP_POINTCLOUD:-1}" != 0 ]]; then
    echo "OMNIGIBSON_SHOW_MAP_POINTCLOUD must be 0 or 1" >&2
    exit 2
  fi
  scene_rerun_args+=(--map-pointcloud "$MAP_POINTCLOUD")
  if [[ "${OMNIGIBSON_SHOW_MAP_POINTCLOUD:-1}" == 1 ]]; then
    scene_mirror_args+=(--map-pointcloud-voxel-m "${MAP_POINTCLOUD_VOXEL_M:-0.08}")
  fi
  scene_rerun_args+=(--map-pointcloud-voxel-m "${MAP_POINTCLOUD_VOXEL_M:-0.08}")
  if [[ "${OMNIGIBSON_SHOW_MAP_POINTCLOUD:-1}" == 1 ]]; then
    scene_mirror_args+=(--map-pointcloud-max-points "${MAP_POINTCLOUD_MAX_POINTS:-250000}")
  fi
  scene_rerun_args+=(--map-pointcloud-max-points "${MAP_POINTCLOUD_MAX_POINTS:-250000}")
  if [[ "${OMNIGIBSON_SHOW_MAP_POINTCLOUD:-1}" == 1 ]]; then
    scene_mirror_args+=(--map-pointcloud-point-size-m "${MAP_POINTCLOUD_POINT_SIZE_M:-0.035}")
  fi
  scene_rerun_args+=(--map-pointcloud-point-size-m "${MAP_POINTCLOUD_POINT_SIZE_M:-0.035}")
  if [[ "${OMNIGIBSON_SHOW_MAP_POINTCLOUD:-1}" == 1 ]]; then
    scene_mirror_args+=(--map-pointcloud-z-offset-m "${MAP_POINTCLOUD_Z_OFFSET_M:-0.0}")
  fi
  scene_rerun_args+=(--map-pointcloud-z-offset-m "${MAP_POINTCLOUD_Z_OFFSET_M:-0.0}")
  scene_rerun_args+=(--sim-map-calibration "$CALIBRATION")
fi
if [[ -n "${REVIEWED_MAP_MESH:-}" ]]; then
  if [[ ! -f "$REVIEWED_MAP_MESH" ]]; then
    echo "REVIEWED_MAP_MESH not found: $REVIEWED_MAP_MESH" >&2
    exit 2
  fi
  scene_mirror_args+=(--reviewed-map-mesh "$REVIEWED_MAP_MESH")
fi
if [[ -n "${REVIEWED_SCENE_OBJECTS:-}" ]]; then
  if [[ ! -f "$REVIEWED_SCENE_OBJECTS" ]]; then
    echo "REVIEWED_SCENE_OBJECTS not found: $REVIEWED_SCENE_OBJECTS" >&2
    exit 2
  fi
  scene_mirror_args+=(--reviewed-scene-objects "$REVIEWED_SCENE_OBJECTS")
  if [[ "${EXCLUDE_REVIEWED_TABLE_MESH:-0}" == 1 ]]; then
    scene_mirror_args+=(--exclude-reviewed-table-mesh)
  elif [[ "${EXCLUDE_REVIEWED_TABLE_MESH:-0}" != 0 ]]; then
    echo "EXCLUDE_REVIEWED_TABLE_MESH must be 0 or 1" >&2
    exit 2
  fi
fi
if [[ -n "${LIVE_SUPPORT_SURFACE:-}" ]]; then
  scene_mirror_args+=(--live-support-surface "$LIVE_SUPPORT_SURFACE")
fi
if [[ -n "${SCENE_EVIDENCE_ENDPOINT:-}" ]]; then
  scene_mirror_args+=(--scene-evidence-subscribe-endpoint "$SCENE_EVIDENCE_ENDPOINT")
  scene_rerun_args+=(--scene-evidence-subscribe-endpoint "$SCENE_EVIDENCE_ENDPOINT")
  if [[ -z "${MAP_POINTCLOUD:-}" ]]; then
    scene_rerun_args+=(--sim-map-calibration "$CALIBRATION")
  fi
fi
if [[ -n "${NVBLOX_MESH_ENDPOINT:-}" ]]; then
  scene_mirror_args+=(--nvblox-mesh-subscribe-endpoint "$NVBLOX_MESH_ENDPOINT")
  scene_rerun_args+=(--nvblox-mesh-subscribe-endpoint "$NVBLOX_MESH_ENDPOINT")
  if [[ -z "${MAP_POINTCLOUD:-}" && -z "${SCENE_EVIDENCE_ENDPOINT:-}" && -z "${OBJECT_ESTIMATE_ENDPOINT:-}" ]]; then
    scene_rerun_args+=(--sim-map-calibration "$CALIBRATION")
  fi
  scene_mirror_args+=(--nvblox-maximum-blocks "${NVBLOX_MAXIMUM_BLOCKS:-100000}")
  scene_mirror_args+=(--nvblox-maximum-vertices "${NVBLOX_MAXIMUM_VERTICES:-10000000}")
  scene_mirror_args+=(--nvblox-max-updates-per-loop "${NVBLOX_MAX_UPDATES_PER_LOOP:-1}")
  scene_mirror_args+=(--object-max-updates-per-loop "${OBJECT_MAX_UPDATES_PER_LOOP:-3}")
  if [[ "${REQUIRE_LIVE_NVBLOX:-1}" == 1 ]]; then
    nvblox_source_args+=(--require-live-nvblox)
  elif [[ "${REQUIRE_LIVE_NVBLOX:-1}" != 0 ]]; then
    echo "REQUIRE_LIVE_NVBLOX must be 0 or 1" >&2
    exit 2
  fi
fi
if [[ "${ADD_ROUND_TABLE_DEMO:-0}" == 1 ]]; then
  scene_mirror_args+=(--add-round-table-demo)
  scene_mirror_args+=(--table-center-x-m "${TABLE_CENTER_X_M:--0.735}")
  scene_mirror_args+=(--table-center-y-m "${TABLE_CENTER_Y_M:--0.02}")
  scene_mirror_args+=(--table-top-z-m "${TABLE_TOP_Z_M:-0.79}")
  scene_mirror_args+=(--round-table-radius-m "${ROUND_TABLE_RADIUS_M:-0.45}")
elif [[ "${ADD_ROUND_TABLE_DEMO:-0}" != 0 ]]; then
  echo "ADD_ROUND_TABLE_DEMO must be 0 or 1" >&2
  exit 2
elif [[ "${ADD_TABLE:-${ADD_TABLE_PROXY:-0}}" == 1 ]]; then
  scene_mirror_args+=(--add-table)
  scene_mirror_args+=(--table-center-x-m "${TABLE_CENTER_X_M:-0.8}")
  scene_mirror_args+=(--table-center-y-m "${TABLE_CENTER_Y_M:-0.0}")
  scene_mirror_args+=(--table-top-z-m "${TABLE_TOP_Z_M:-0.74}")
  scene_mirror_args+=(--table-size-m "${TABLE_SIZE_X_M:-1.20}" "${TABLE_SIZE_Y_M:-0.76}" "${TABLE_SIZE_Z_M:-0.74}")
  scene_rerun_args+=(--show-table)
  scene_rerun_args+=(--table-center-x-m "${TABLE_CENTER_X_M:-0.8}")
  scene_rerun_args+=(--table-center-y-m "${TABLE_CENTER_Y_M:-0.0}")
  scene_rerun_args+=(--table-top-z-m "${TABLE_TOP_Z_M:-0.74}")
  scene_rerun_args+=(--table-size-m "${TABLE_SIZE_X_M:-1.20}" "${TABLE_SIZE_Y_M:-0.76}" "${TABLE_SIZE_Z_M:-0.74}")
  if [[ "${TABLE_COLLISION_PROXY:-1}" == 0 ]]; then
    scene_mirror_args+=(--disable-table-collision-proxy)
  fi
fi
if [[ "${RERUN_DURATION_SEC:-0}" != 0 ]]; then
  rerun_duration_args+=(--duration-sec "$RERUN_DURATION_SEC")
fi
if [[ -n "${TWIN_RERUN_CONNECT_URL:-}" ]]; then
  rerun_args+=(--rerun-connect-url "$TWIN_RERUN_CONNECT_URL")
fi
if [[ "${HEADLESS:-0}" == 1 ]]; then
  headless_args+=(--headless)
elif [[ "${ENABLE_TWIN_RERUN_VIEWER:-1}" == 1 ]]; then
  rerun_args+=(--spawn)
elif [[ "${ENABLE_TWIN_RERUN_VIEWER:-1}" == 0 ]]; then
  echo "Twin Rerun live viewer disabled; RRD recording remains enabled."
else
  echo "ENABLE_TWIN_RERUN_VIEWER must be 0 or 1" >&2
  exit 2
fi
if [[ "${G1_INCLUDE_LEGS:-1}" == 1 ]]; then
  joint_args+=(--include-legs)
elif [[ "${G1_INCLUDE_LEGS:-1}" != 0 ]]; then
  echo "G1_INCLUDE_LEGS must be 0 or 1" >&2
  exit 2
fi

ssh "$G1_SSH" \
  "PYTHONPATH=/home/dev/unitree_sdk2_python python3 /home/dev/g1_joint_state_sender_dream_20260805.py --network-interface eth10 --bind-endpoint tcp://0.0.0.0:$STATE_PORT --publish-hz 50" \
  > "$OUT/g1_state_sender.log" 2>&1 &
state_pid=$!

state_relay_ready=0
for _ in {1..20}; do
  if ! kill -0 "$state_pid" 2>/dev/null; then
    wait "$state_pid" 2>/dev/null || true
    echo "G1 state relay exited before opening $G1_IP:$STATE_PORT" >&2
    tail -n 40 "$OUT/g1_state_sender.log" >&2 || true
    exit 4
  fi
  if "$DREAM_ENV_BIN/python" -c \
    'import socket, sys; connection = socket.create_connection((sys.argv[1], int(sys.argv[2])), timeout=0.5); connection.close()' \
    "$G1_IP" "$STATE_PORT" 2>/dev/null; then
    state_relay_ready=1
    break
  fi
  sleep 0.25
done
if [[ "$state_relay_ready" != 1 ]]; then
  echo "G1 state relay did not open $G1_IP:$STATE_PORT within the startup timeout" >&2
  tail -n 40 "$OUT/g1_state_sender.log" >&2 || true
  exit 4
fi
echo "G1 state relay ready at tcp://$G1_IP:$STATE_PORT"

PATH="$DREAM_ENV_BIN:$PATH" "$DREAM_ENV_BIN/python" "$ROOT/tools/run_g1_state_rerun.py" \
  --state-subscribe-endpoint "tcp://$G1_IP:$STATE_PORT" \
  --fk-subscribe-endpoint "tcp://127.0.0.1:$FK_PORT" \
  --recording "$OUT/rerun/g1_live_fk.rrd" \
  --report "$OUT/rerun/report.json" \
  "${rerun_duration_args[@]}" \
  "${object_rerun_args[@]}" \
  "${scene_rerun_args[@]}" \
  "${live_source_args[@]}" \
  "${rerun_args[@]}" \
  > "$OUT/rerun.log" 2>&1 &
rerun_pid=$!

odom_args=()
if [[ "${G1_ODOM_UDP_PORT:-0}" != 0 ]]; then
  odom_args+=(--odom-udp-port "$G1_ODOM_UDP_PORT")
fi

cd "$ROOT"
OMNI_KIT_ACCEPT_EULA=YES "$CONDA_BIN" run -n isaacsim51 python tools/run_g1_omnigibson_mirror.py \
  --state-subscribe-endpoint "tcp://$G1_IP:$STATE_PORT" \
  --fk-bind-endpoint "tcp://127.0.0.1:$FK_PORT" \
  --output-dir "$OUT/omnigibson" \
  --viewer-render-hz "${VIEWER_RENDER_HZ:-15}" \
  "${duration_args[@]}" \
  "${calibration_args[@]}" \
  "${odom_args[@]}" \
  "${joint_args[@]}" \
  "${viewer_args[@]}" \
  "${headless_args[@]}" \
  "${object_mirror_args[@]}" \
  "${scene_mirror_args[@]}" \
  "${live_source_args[@]}" \
  "${nvblox_source_args[@]}" \
  2>&1 | tee "$OUT/omnigibson.log"
