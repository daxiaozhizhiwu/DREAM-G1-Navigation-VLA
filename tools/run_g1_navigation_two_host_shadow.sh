#!/usr/bin/env bash
set -Eeuo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(cd -- "${SCRIPT_DIR}/.." && pwd)"

COMMAND=(
  /usr/bin/python3
  "${PROJECT_ROOT}/tools/g1_navigation_two_host_shadow.py"
  --duration-sec "${DURATION_SEC:-1800}"
  --nav-host "${NAV_HOST:-192.168.0.194}"
  --nav-user "${NAV_USER:-lgj_4090}"
  --nav-ssh-key "${NAV_SSH_KEY:-/home/fq/.ssh/id_ed25519}"
  --nx-host "${NX_HOST:-192.168.0.240}"
  --nx-user "${NX_USER:-dev}"
  --remote-root "${NAV_RUNTIME_ROOT:-/home/lgj_4090/文档/sonic_wbc/g1-navigation-runtime}"
  --terminal1-ready-timeout-sec "${TERMINAL1_READY_TIMEOUT_SEC:-240}"
  --shadow-ready-timeout-sec "${SHADOW_READY_TIMEOUT_SEC:-120}"
  --data-loss-grace-sec "${DATA_LOSS_GRACE_SEC:-10}"
)

if [[ -n "${OUTPUT_DIR:-}" ]]; then
  COMMAND+=(--output-dir "${OUTPUT_DIR}")
fi
if [[ "${DRY_RUN:-0}" == "1" ]]; then
  COMMAND+=(--dry-run)
fi

cd "${PROJECT_ROOT}"
exec "${COMMAND[@]}"
