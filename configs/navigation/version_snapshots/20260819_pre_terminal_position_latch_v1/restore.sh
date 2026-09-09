#!/usr/bin/env bash
set -euo pipefail

ROOT=/home/fq/BJHYZJ_FQ/DREAM
HANDOFF=/home/fq/BJHYZJ_FQ/navigation_handoff_packages/G1建图导航交接包_20260813
SNAPSHOT="$ROOT/configs/navigation/version_snapshots/20260819_pre_terminal_position_latch_v1"

if [[ "${CONFIRM_G1_NAVIGATION_SNAPSHOT_RESTORE:-}" != \
      RESTORE_20260819_PRE_TERMINAL_POSITION_LATCH_V1 ]]; then
  echo "Refusing restore without the exact confirmation environment value." >&2
  exit 2
fi

TMUX_BIN=/home/fq/BJHYZJ_FQ/navigation_handoff_packages/local_runtime_deps_20260813/usr/bin/tmux
TMUX_LD=/home/fq/BJHYZJ_FQ/navigation_handoff_packages/local_runtime_deps_20260813/usr/lib/x86_64-linux-gnu
if LD_LIBRARY_PATH="$TMUX_LD:${LD_LIBRARY_PATH:-}" \
    "$TMUX_BIN" has-session -t g1_fixed_map_relocalize_navigation 2>/dev/null; then
  echo "Stop the local workflow before restoring navigation code." >&2
  exit 3
fi

python3 - "$SNAPSHOT" <<'PY'
import hashlib, json, sys
from pathlib import Path
root = Path(sys.argv[1])
manifest = json.loads((root / "manifest.json").read_text())
for name, expected in manifest["files"].items():
    actual = hashlib.sha256((root / name).read_bytes()).hexdigest()
    if actual != expected:
        raise SystemExit(f"snapshot checksum mismatch: {name}")
print("snapshot checksums verified")
PY

cp -- "$SNAPSHOT/nav2point.py" \
  "$HANDOFF/runtime/g1pilot_ros/g1pilot/navigation/nav2point.py"
cp -- "$SNAPSHOT/turn_execution_gate.py" \
  "$HANDOFF/runtime/g1pilot_ros/g1pilot/navigation/turn_execution_gate.py"
cp -- "$SNAPSHOT/navigation_sonic.launch.py" \
  "$HANDOFF/runtime/g1pilot_ros/launch/navigation_sonic.launch.py"
cp -- "$SNAPSHOT/test_nav2point_safety.py" \
  "$HANDOFF/runtime/g1pilot_ros/test/test_nav2point_safety.py"
cp -- "$SNAPSHOT/test_turn_execution_gate.py" \
  "$HANDOFF/runtime/g1pilot_ros/test/test_turn_execution_gate.py"
cp -- "$SNAPSHOT/g1_hybrid_localization_web_view.py" \
  "$ROOT/tools/g1_hybrid_localization_web_view.py"
cp -- "$SNAPSHOT/g1_fixed_map_relocalize_navigation_workflow.sh" \
  "$ROOT/tools/g1_fixed_map_relocalize_navigation_workflow.sh"
cp -- "$SNAPSHOT/g1_local_navigation_runtime_patch_manifest.json" \
  "$ROOT/configs/navigation/g1_local_navigation_runtime_patch_manifest.json"

echo "Snapshot restored. Run the normal offline preflight before any restart."
