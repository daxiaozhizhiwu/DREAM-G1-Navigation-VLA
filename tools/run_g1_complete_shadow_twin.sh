#!/usr/bin/env bash
set -Eeuo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
ROOT="$(cd -- "${SCRIPT_DIR}/.." && pwd)"
STAMP="$(date +%Y%m%d_%H%M%S)"

exec /usr/bin/python3 "${ROOT}/tools/g1_complete_shadow_twin.py" \
  --duration-sec "${DURATION_SEC:-1800}" \
  --output-dir "${OUTPUT_DIR:-${ROOT}/debug/g1_complete_shadow_twin_${STAMP}}" \
  --navigation-ready-timeout-sec "${NAVIGATION_READY_TIMEOUT_SEC:-300}" \
  --navigation-shutdown-budget-sec "${NAVIGATION_SHUTDOWN_BUDGET_SEC:-600}"
