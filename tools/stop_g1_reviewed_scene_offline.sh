#!/usr/bin/env bash
set -Eeuo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
STATE_FILE="/tmp/g1_reviewed_scene_offline_current"
if [[ ! -f "$STATE_FILE" ]]; then
  echo "[reviewed-scene] no managed offline review session marker found."
  exit 0
fi
OUT="$(<"$STATE_FILE")"
case "$OUT" in
  "$ROOT"/debug/g1_reviewed_scene_offline_*) ;;
  *)
    echo "[reviewed-scene] refusing unsafe session path: $OUT" >&2
    exit 2
    ;;
esac
if [[ ! -f "$OUT/launcher.pid" ]]; then
  echo "[reviewed-scene] launcher PID marker missing: $OUT/launcher.pid" >&2
  exit 2
fi
launcher_pid="$(<"$OUT/launcher.pid")"
if [[ ! "$launcher_pid" =~ ^[0-9]+$ ]]; then
  echo "[reviewed-scene] invalid launcher PID: $launcher_pid" >&2
  exit 2
fi
command="$(ps -o args= -p "$launcher_pid" 2>/dev/null || true)"
if [[ "$command" != *"run_g1_reviewed_scene_offline.sh"* ]]; then
  echo "[reviewed-scene] PID $launcher_pid is not the reviewed scene launcher; refusing." >&2
  exit 2
fi
kill -INT "$launcher_pid"
echo "[reviewed-scene] stop requested for $OUT"
