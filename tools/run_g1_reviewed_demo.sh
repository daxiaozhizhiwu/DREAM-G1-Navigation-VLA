#!/usr/bin/env bash
set -Eeuo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
BUNDLE="${G1_FIXED_COARSE_BUNDLE:-$ROOT/configs/demo/g1_reviewed_coarse_active.json}"
MODE="${DEMO_MODE:-preview}"
PYTHON="${DREAM_PYTHON:-/home/dream/miniforge3/envs/dream/bin/python}"

export G1_FIXED_COARSE_BUNDLE="$BUNDLE"

case "$MODE" in
  scene-review)
    echo "[reviewed-demo] scene-review：离线打开审核 Rerun + 无机器人 OmniGibson；不连接 G1。"
    exec bash "$ROOT/tools/run_g1_reviewed_scene_offline.sh"
    ;;
  offline-check)
    echo "[reviewed-demo] offline-check：只检查本机审核资产和入口语法，不连接 G1。"
    verification_json="$(
      "$PYTHON" "$ROOT/tools/verify_g1_frozen_coarse_bundle.py" \
        --bundle "$BUNDLE"
    )"
    "$PYTHON" -c \
      'import json,sys; p=json.load(sys.stdin); assert p["coarse_artifacts_integrity_ok"] and p["fine_target_contract_ready"]; print(json.dumps({"bundle_id":p["bundle_id"],"coarse_artifacts_integrity_ok":True,"table_ids":p["table_ids"],"fine_target_contract_ready":True,"old_navigation_ready":p["navigation_ready"]},ensure_ascii=False))' \
      <<<"$verification_json"
    "$PYTHON" -m py_compile \
      "$ROOT/tools/live_g1_dream_mapping.py" \
      "$ROOT/tools/g1_reviewed_session_navigation_bridge.py" \
      "$ROOT/tools/g1_reviewed_navigation_all_from_perception_host.py" \
      "$ROOT/tools/g1_inspection_viewpoint_review_app.py" \
      "$ROOT/tools/validate_g1_reviewed_inspection_viewpoints.py" \
      "$ROOT/tools/g1_navigation_gateway_planner_fixture.py" \
      "$ROOT/tools/run_g1_local_inspection.py" \
      "$ROOT/tools/run_g1_foundationpose_operation_service.py" \
      "$ROOT/tools/g1_complete_shadow_twin.py" \
      "$ROOT/tools/g1_complete_teleop_twin.py"
    bash -n \
      "$ROOT/tools/run_g1_reviewed_demo.sh" \
      "$ROOT/tools/run_g1_complete_teleop_twin.sh" \
      "$ROOT/tools/run_g1_semantic_mapping_from_operation.sh" \
      "$ROOT/tools/run_g1_reviewed_session_navigation_shadow.sh" \
      "$ROOT/tools/run_g1_reviewed_session_navigation_live.sh" \
      "$ROOT/tools/run_g1_reviewed_navigation_all_from_perception_host.sh" \
      "$ROOT/tools/run_g1_big_table_navigation_twin.sh" \
      "$ROOT/tools/run_g1_big_table_teleop_twin.sh" \
      "$ROOT/tools/run_g1_double_table_fixed_navigation_twin.sh" \
      "$ROOT/tools/run_g1_double_table_fixed_teleop_twin.sh" \
      "$ROOT/tools/run_g1_inspection_viewpoint_review.sh" \
      "$ROOT/tools/run_g1_reviewed_navigation_inspection_twin.sh" \
      "$ROOT/tools/run_g1_reviewed_teleop_inspection_twin.sh" \
      "$ROOT/tools/run_g1_fine_inspection_demo.sh" \
      "$ROOT/tools/run_g1_session_navigation_isolated_chain_test.sh" \
      "$ROOT/tools/run_g1_session_navigation_real_host_isolated_test.sh" \
      "$ROOT/tools/run_g1_active_object_twin.sh"
    echo "[reviewed-demo] PASS：审核粗图/细检合同、重定位增量入口和脚本语法均通过。"
    echo "[reviewed-demo] 注：冻结包内旧 LiDAR 导航图仍为 blocked；incremental 不复用旧图，navigation-shadow 使用本次 FAST-LIO 会话图和 RGB-D R_T_N。"
    ;;
  incremental|incremental-teleop)
    verification_json="$(
      "$PYTHON" "$ROOT/tools/verify_g1_frozen_coarse_bundle.py" \
        --bundle "$BUNDLE"
    )"
    "$PYTHON" -c \
      'import json,sys; p=json.load(sys.stdin); assert p["coarse_artifacts_integrity_ok"] and p["fine_target_contract_ready"]' \
      <<<"$verification_json"
    export G1_REVIEWED_INCREMENTAL=1
    export ENABLE_FINE_INSPECTION=1
    export G1_REVIEWED_SESSION_NAVIGATION_MODE=shadow
    export ENABLE_REVIEWED_SESSION_NAVIGATION_SHADOW=1
    export G1_NAVIGATION_GOAL_FILE=session_navigation_goal_latest.json
    export REQUIRE_REVIEWED_KEEPOUTS=0
    export G1_INSPECTION_OBJECT_ORDER="${G1_INSPECTION_OBJECT_ORDER:-table_1,table_2}"
    export REQUIRE_LIDAR_RELOCALIZATION_VERIFY="${REQUIRE_LIDAR_RELOCALIZATION_VERIFY:-1}"
    export RELOCALIZATION_READY_TIMEOUT_SEC="${RELOCALIZATION_READY_TIMEOUT_SEC:-420}"
    export LIDAR_RELOCALIZATION_TIMEOUT_SEC="${LIDAR_RELOCALIZATION_TIMEOUT_SEC:-420}"
    export RELOCALIZATION_USE_OCCUPANCY_SEARCH="${RELOCALIZATION_USE_OCCUPANCY_SEARCH:-0}"
    export RELOCALIZATION_PLANAR_ONLY=1
    export G1_POST_INSPECTION_HOLD_SEC="${G1_POST_INSPECTION_HOLD_SEC:-10}"
    export POSE_TF_READY_ATTEMPTS="${POSE_TF_READY_ATTEMPTS:-840}"
    export GROUND_GATE_MAXIMUM_FRAMES="${GROUND_GATE_MAXIMUM_FRAMES:-1200}"
    echo "[reviewed-demo] incremental-teleop：审核语义图/关系图只读作为初始输入。"
    echo "[reviewed-demo] RGB-D 重定位 + 当前 LiDAR 占据图交叉确认后，按配置的细检队列人工遥操；不发布运动指令。"
    exec bash "$ROOT/tools/run_g1_complete_teleop_twin.sh"
    ;;
  incremental-navigation-shadow)
    verification_json="$(
      "$PYTHON" "$ROOT/tools/verify_g1_frozen_coarse_bundle.py" \
        --bundle "$BUNDLE"
    )"
    "$PYTHON" -c \
      'import json,sys; p=json.load(sys.stdin); assert p["coarse_artifacts_integrity_ok"] and p["fine_target_contract_ready"]' \
      <<<"$verification_json"
    export G1_REVIEWED_INCREMENTAL=1
    export ENABLE_FINE_INSPECTION=1
    export ENABLE_REVIEWED_SESSION_NAVIGATION_SHADOW=1
    export G1_REVIEWED_SESSION_NAVIGATION_MODE=shadow
    export G1_NAVIGATION_GOAL_FILE=session_navigation_goal_latest.json
    export REQUIRE_REVIEWED_KEEPOUTS=0
    export G1_INSPECTION_OBJECT_ORDER="${G1_INSPECTION_OBJECT_ORDER:-table_1,table_2}"
    # RGB-D already estimates reviewed_map_T_session.  The navigation branch
    # consumes its inverse directly, so the old paired-trajectory fit is not a
    # second localization authority and is intentionally not a readiness gate.
    export REQUIRE_LIDAR_RELOCALIZATION_VERIFY=0
    export RELOCALIZATION_READY_TIMEOUT_SEC="${RELOCALIZATION_READY_TIMEOUT_SEC:-420}"
    export RELOCALIZATION_USE_OCCUPANCY_SEARCH="${RELOCALIZATION_USE_OCCUPANCY_SEARCH:-0}"
    export RELOCALIZATION_PLANAR_ONLY=1
    export G1_POST_INSPECTION_HOLD_SEC="${G1_POST_INSPECTION_HOLD_SEC:-10}"
    export POSE_TF_READY_ATTEMPTS="${POSE_TF_READY_ATTEMPTS:-840}"
    export GROUND_GATE_MAXIMUM_FRAMES="${GROUND_GATE_MAXIMUM_FRAMES:-1200}"
    echo "[reviewed-demo] incremental-navigation-shadow：审核语义/关系图增量 + 当前 FAST-LIO 会话导航支线。"
    echo "[reviewed-demo] 只做坐标投影、路径门禁和 would-send；不连接导航主机，不发布目标或速度。"
    exec bash "$ROOT/tools/run_g1_complete_teleop_twin.sh"
    ;;
  incremental-navigation-live)
    verification_json="$(
      "$PYTHON" "$ROOT/tools/verify_g1_frozen_coarse_bundle.py" \
        --bundle "$BUNDLE"
    )"
    "$PYTHON" -c \
      'import json,sys; p=json.load(sys.stdin); assert p["coarse_artifacts_integrity_ok"] and p["fine_target_contract_ready"]' \
      <<<"$verification_json"
    : "${DISPATCH_ENABLE_FILE:?请设置本次会话专用 DISPATCH_ENABLE_FILE，且启动时必须不存在}"
    : "${DREAM_NAVIGATION_LIVE_API_ACK:?请在实体急停和导航操作台就绪后设置正式高层接口确认}"
    export G1_REVIEWED_INCREMENTAL=1
    export ENABLE_FINE_INSPECTION=1
    export G1_REVIEWED_SESSION_NAVIGATION_MODE=live
    export G1_REUSE_NAVIGATION_TERMINAL1=1
    export G1_NAVIGATION_GOAL_FILE=session_navigation_goal_latest.json
    export G1_INSPECTION_OBJECT_ORDER="${G1_INSPECTION_OBJECT_ORDER:-table_1,table_2}"
    if [[ "${G1_NAVIGATION_TEST_ALLOW_UNREVIEWED_2D_MAP:-0}" == 1 ]]; then
      export REQUIRE_REVIEWED_KEEPOUTS=0
      echo "[reviewed-demo] TEST-ONLY：未审核 2D 图；保留未知区、膨胀自由区和路径门禁。"
    else
      export REQUIRE_REVIEWED_KEEPOUTS=1
    fi
    export REQUIRE_LIDAR_RELOCALIZATION_VERIFY=0
    export RELOCALIZATION_READY_TIMEOUT_SEC="${RELOCALIZATION_READY_TIMEOUT_SEC:-420}"
    export RELOCALIZATION_USE_OCCUPANCY_SEARCH="${RELOCALIZATION_USE_OCCUPANCY_SEARCH:-0}"
    export RELOCALIZATION_PLANAR_ONLY=1
    export G1_POST_INSPECTION_HOLD_SEC="${G1_POST_INSPECTION_HOLD_SEC:-10}"
    export POSE_TF_READY_ATTEMPTS="${POSE_TF_READY_ATTEMPTS:-840}"
    export GROUND_GATE_MAXIMUM_FRAMES="${GROUND_GATE_MAXIMUM_FRAMES:-1200}"
    echo "[reviewed-demo] incremental-navigation-live：复用导航终端 1，向官方高层 API 发布会话地图和配置的细检目标。"
    if [[ -n "${G1_BIG_TABLE_AUTONOMY_ACK:-}${G1_DOUBLE_TABLE_AUTONOMY_ACK:-}" ]]; then
      echo "[reviewed-demo] 启动保持派发锁定；外层一键编排在重定位、终端、POSE、方向与急停门禁通过后自动创建派发门。"
    else
      echo "[reviewed-demo] 启动保持派发锁定；仅当操作员另行创建显式派发门后才发送目标。"
    fi
    exec bash "$ROOT/tools/run_g1_complete_teleop_twin.sh"
    ;;
  preview)
    # Freeze/replay the reviewed coarse scene while the operator retains all
    # motion authority.  Fine waypoints are intentionally not committed yet.
    export ENABLE_FINE_INSPECTION=0
    echo "[reviewed-demo] preview：冻结人工审核粗图；不生成细检点位，不启动自主导航。"
    exec bash "$ROOT/tools/run_g1_complete_teleop_twin.sh"
    ;;
  active)
    # Active mode is fail-closed until both reviewed table targets and the
    # LiDAR navigation-map contract pass.  The verifier currently rejects the
    # incomplete revision before any navigation process can start.
    "$PYTHON" "$ROOT/tools/verify_g1_frozen_coarse_bundle.py" \
      --bundle "$BUNDLE" \
      --require-demo-ready
    export G1_REVIEWED_INCREMENTAL=1
    export ENABLE_FINE_INSPECTION=1
    export G1_INSPECTION_OBJECT_ORDER="${G1_INSPECTION_OBJECT_ORDER:-table_1,table_2}"
    exec bash "$ROOT/tools/run_g1_complete_active_twin.sh"
    ;;
  *)
    echo "[reviewed-demo] ERROR: DEMO_MODE 只能是 scene-review、offline-check、preview、incremental-teleop、incremental-navigation-shadow、incremental-navigation-live 或 active。" >&2
    exit 2
    ;;
esac
