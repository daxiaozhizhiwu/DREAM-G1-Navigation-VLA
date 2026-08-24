#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PYTHON="${G1_STACK_PYTHON:-/usr/bin/python3}"

if [[ "${1:-}" == "start" ]]; then
  fine_mode="auto"
  previous=""
  for argument in "$@"; do
    if [[ "$previous" == "--fine" ]]; then
      fine_mode="$argument"
      break
    fi
    previous="$argument"
  done
  if [[ "$fine_mode" == "on" && -z "${DASHSCOPE_API_KEY:-}" && -t 0 ]]; then
    read -rsp "DashScope API key (仅保存在本次启动进程环境): " DASHSCOPE_API_KEY
    export DASHSCOPE_API_KEY
    printf '\n' >&2
  fi
fi

exec "$PYTHON" "$ROOT/tools/g1_manual_full_stack.py" "$@"
