#!/usr/bin/env bash
set -Eeuo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(cd -- "${SCRIPT_DIR}/.." && pwd)"

: "${MAP_SESSION_ID:?Set MAP_SESSION_ID to the complete-stack session name}"
: "${DISPATCH_ENABLE_FILE:?Set DISPATCH_ENABLE_FILE; it must not exist at startup}"
if [[ "${DRY_RUN:-0}" != 1 ]]; then
  : "${SONIC_REAL_CONTROL_ACK:?Set SONIC_REAL_CONTROL_ACK only after physical safety setup}"
fi

COMMAND=(
  /usr/bin/python3
  "${PROJECT_ROOT}/tools/g1_navigation_two_host_active.py"
  --duration-sec "${DURATION_SEC:-2400}"
  --nav-host "${NAV_HOST:-192.168.0.194}"
  --nav-user "${NAV_USER:-lgj_4090}"
  --nav-ssh-key "${NAV_SSH_KEY:-/home/fq/.ssh/id_ed25519}"
  --nx-host "${NX_HOST:-192.168.0.240}"
  --nx-user "${NX_USER:-dev}"
  --remote-root "${NAV_RUNTIME_ROOT:-/home/lgj_4090/文档/sonic_wbc/g1-navigation-runtime}"
  --nav-python "${NAV_PYTHON:-/home/lgj_4090/miniforge3/envs/groot_g1/bin/python}"
  --map-session-id "${MAP_SESSION_ID}"
  --dispatch-enable-file "${DISPATCH_ENABLE_FILE}"
  --real-control-ack "${SONIC_REAL_CONTROL_ACK:-}"
  --terminal1-ready-timeout-sec "${TERMINAL1_READY_TIMEOUT_SEC:-240}"
  --bridge-ready-timeout-sec "${ACTIVE_BRIDGE_READY_TIMEOUT_SEC:-120}"
  --terminal3-ready-timeout-sec "${TERMINAL3_READY_TIMEOUT_SEC:-30}"
  --terminal4-ready-timeout-sec "${TERMINAL4_READY_TIMEOUT_SEC:-180}"
  --token-pose-ready-timeout-sec "${TOKEN_POSE_READY_TIMEOUT_SEC:-600}"
  --direction-validation-timeout-sec "${DIRECTION_VALIDATION_TIMEOUT_SEC:-900}"
  --data-loss-grace-sec "${DATA_LOSS_GRACE_SEC:-3}"
  --goal-timeout-sec "${GOAL_TIMEOUT_SEC:-240}"
)

if [[ -n "${OUTPUT_DIR:-}" ]]; then
  COMMAND+=(--output-dir "${OUTPUT_DIR}")
fi
if [[ -n "${HANDOFF_MANIFEST:-}" ]]; then
  COMMAND+=(--handoff-manifest "${HANDOFF_MANIFEST}")
fi
if [[ -n "${INSPECTION_HOLD_FILE:-}" ]]; then
  COMMAND+=(--inspection-hold-file "${INSPECTION_HOLD_FILE}")
fi
if [[ "${REQUIRE_INSPECTION_HOLD_HANDSHAKE:-1}" == 0 ]]; then
  COMMAND+=(--no-require-inspection-hold-handshake)
elif [[ "${REQUIRE_INSPECTION_HOLD_HANDSHAKE:-1}" != 1 ]]; then
  echo "REQUIRE_INSPECTION_HOLD_HANDSHAKE must be 0 or 1" >&2
  exit 2
fi
if [[ -n "${DIRECTION_VALIDATION_RECORD:-}" ]]; then
  COMMAND+=(--direction-validation-record "${DIRECTION_VALIDATION_RECORD}")
fi
if [[ "${DRY_RUN:-0}" == 1 ]]; then
  COMMAND+=(--dry-run)
fi

cd "${PROJECT_ROOT}"
exec "${COMMAND[@]}"
