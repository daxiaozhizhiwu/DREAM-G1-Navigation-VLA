#!/usr/bin/env bash
#
# Resume the current DREAM/S2 Codex thread with project-scoped filesystem
# isolation and outbound network access enabled for LAN tools such as SSH.
#
# Run this script from a normal Ubuntu terminal, outside the current restricted
# Codex tool sandbox.

set -euo pipefail

readonly PROJECT_ROOT="/home/fq/BJHYZJ_FQ"
readonly THREAD_ID="019f8807-3717-71c3-8c23-b7ce9455a0bf"
readonly S2_NO_PROXY_HOSTS="10.11.32.179,192.168.127.10"
readonly DEFAULT_HTTP_PROXY="http://127.0.0.1:7890/"
readonly DEFAULT_ALL_PROXY="socks://127.0.0.1:7890/"

# Python urllib does not reliably interpret CIDR entries in NO_PROXY.  Include
# the exact laptop/controller addresses so local S2 HTTP traffic never detours
# through the workstation proxy on 127.0.0.1:7890.
export HTTP_PROXY="${HTTP_PROXY:-$DEFAULT_HTTP_PROXY}"
export HTTPS_PROXY="${HTTPS_PROXY:-$DEFAULT_HTTP_PROXY}"
export ALL_PROXY="${ALL_PROXY:-$DEFAULT_ALL_PROXY}"
export http_proxy="${http_proxy:-$HTTP_PROXY}"
export https_proxy="${https_proxy:-$HTTPS_PROXY}"
export all_proxy="${all_proxy:-$ALL_PROXY}"
export NO_PROXY="${NO_PROXY:+${NO_PROXY},}${S2_NO_PROXY_HOSTS}"
export no_proxy="${no_proxy:+${no_proxy},}${S2_NO_PROXY_HOSTS}"

if ! command -v codex >/dev/null 2>&1; then
  printf 'error: codex is not available in PATH\n' >&2
  exit 127
fi

exec codex resume \
  -C "$PROJECT_ROOT" \
  -s workspace-write \
  -a on-request \
  -c 'sandbox_workspace_write.network_access=true' \
  "$THREAD_ID"
