#!/usr/bin/env bash
set -Eeuo pipefail

BRANCH_ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
DREAM_ROOT="$(cd -- "$BRANCH_ROOT/../.." && pwd)"
STAMP="$(date +%Y%m%d_%H%M%S)"
VLM_MODE="heuristic"

if [[ "${1:-}" == "--vlm-mode" ]]; then
  VLM_MODE="${2:?missing value after --vlm-mode}"
  shift 2
fi

if [[ "$VLM_MODE" == "live" && -z "${DASHSCOPE_API_KEY:-}" ]]; then
  read -rsp "DashScope API Key (hidden, process environment only): " DASHSCOPE_API_KEY
  printf '\n'
  export DASHSCOPE_API_KEY
fi

OUTPUT_DIR="${OUTPUT_DIR:-$DREAM_ROOT/debug/large_rect_table_active_inspection_${VLM_MODE}_${STAMP}}"

exec /home/fq/miniforge3/envs/dream/bin/python \
  "$BRANCH_ROOT/run_demo.py" \
  --vlm-mode "$VLM_MODE" \
  --output-dir "$OUTPUT_DIR" \
  "$@"

