#!/usr/bin/env bash
set -Eeuo pipefail

# Test-session wrapper used only inside an NX terminal-1 relay process after
# the orchestrator has proved that the existing LiDAR/FAST-LIO exporter is
# healthy.  It prevents the upstream terminal script from restarting/stopping
# those containers while leaving every unrelated sudo invocation untouched.
args=("$@")
offset=0
if [[ "${args[0]:-}" == -n ]]; then
  offset=1
fi
if [[ "${args[$offset]:-}" == -v ]]; then
  exit 0
fi
if [[ "${args[$offset]:-}" == bash \
   && "${args[$((offset + 1))]:-}" == /home/dev/g1_lidar_mapping_docker.sh ]]; then
  action="${args[$((offset + 2))]:-}"
  if [[ "$action" == start || "$action" == stop ]]; then
    echo "[NX perception reuse] preserving healthy existing LiDAR/FAST-LIO containers ($action skipped)."
    exit 0
  fi
fi
exec /usr/bin/sudo "$@"
