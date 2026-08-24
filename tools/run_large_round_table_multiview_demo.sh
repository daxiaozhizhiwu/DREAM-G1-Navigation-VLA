#!/usr/bin/env bash
set -Eeuo pipefail

ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
STAMP="$(date +%Y%m%d_%H%M%S)"

exec /home/dream/miniforge3/envs/dream/bin/python \
  "$ROOT/tools/run_large_round_table_multiview_demo.py" \
  --output-dir "${OUTPUT_DIR:-$ROOT/debug/large_round_table_multiview_${STAMP}}" \
  --required-coverage "${REQUIRED_COVERAGE:-0.90}" \
  --fps "${DEMO_FPS:-24}" \
  --seconds-per-view "${SECONDS_PER_VIEW:-2.0}"
