#!/usr/bin/env bash
#
# Repair a stale proxy-less Codex Remote app-server.
#
# Run this script from a normal Ubuntu terminal after fully closing Codex
# Desktop and VS Code on the Windows client.  Do not run it inside Codex.

set -euo pipefail

readonly PROJECT_ROOT="/opt/dream-workspace"
readonly WRAPPER="$PROJECT_ROOT/DREAM/tools/codex_remote_proxy_wrapper.sh"
readonly LOCAL_BIN="/home/dream/.local/bin"
readonly REMOTE_CODEX_LINK="$LOCAL_BIN/codex"
readonly CONTROL_DIR="/home/dream/.codex/app-server-control"
readonly CONTROL_SOCKET="$CONTROL_DIR/app-server-control.sock"
readonly APP_LOG="$CONTROL_DIR/app-server.log"
readonly REAL_CODEX="/home/dream/.nvm/versions/node/v22.23.0/bin/codex"
readonly HTTP_PROXY_URL="http://127.0.0.1:7890/"
readonly ALL_PROXY_URL="socks://127.0.0.1:7890/"
readonly LOCAL_NO_PROXY="localhost,127.0.0.1,192.168.0.0/16,10.0.0.0/8,172.16.0.0/12,::1,10.11.32.179,192.168.127.10"

fail() {
  printf 'error: %s\n' "$*" >&2
  exit 1
}

[[ -x "$WRAPPER" ]] || fail "wrapper is not executable: $WRAPPER"
[[ -x "$REAL_CODEX" ]] || fail "Codex CLI is not executable: $REAL_CODEX"
command -v lsof >/dev/null 2>&1 || fail "lsof is required"

if ! timeout 2 bash -c '</dev/tcp/127.0.0.1/7890' 2>/dev/null; then
  fail "the Mihomo proxy is not listening on 127.0.0.1:7890"
fi

mapfile -t ACTIVE_PROXIES < <(pgrep -f '[c]odex app-server proxy' || true)
if ((${#ACTIVE_PROXIES[@]} > 0)); then
  printf 'Codex Remote proxy processes are still active: %s\n' "${ACTIVE_PROXIES[*]}" >&2
  fail "fully exit Codex Desktop on Windows, wait five seconds, and run this script again"
fi

install -d -m 700 "$LOCAL_BIN"
if [[ -e "$REMOTE_CODEX_LINK" && ! -L "$REMOTE_CODEX_LINK" ]]; then
  fail "$REMOTE_CODEX_LINK already exists and is not a symlink; it was not overwritten"
fi
ln -sfn "$WRAPPER" "$REMOTE_CODEX_LINK"

export HTTP_PROXY="$HTTP_PROXY_URL"
export HTTPS_PROXY="$HTTP_PROXY_URL"
export ALL_PROXY="$ALL_PROXY_URL"
export NO_PROXY="$LOCAL_NO_PROXY"
export http_proxy="$HTTP_PROXY"
export https_proxy="$HTTPS_PROXY"
export all_proxy="$ALL_PROXY"
export no_proxy="$NO_PROXY"

mapfile -t SOCKET_OWNERS < <(lsof -t -- "$CONTROL_SOCKET" 2>/dev/null | sort -u || true)
if ((${#SOCKET_OWNERS[@]} > 0)); then
  printf 'Stopping stale app-server socket owner(s): %s\n' "${SOCKET_OWNERS[*]}"
  kill -TERM "${SOCKET_OWNERS[@]}"

  for _ in {1..40}; do
    STILL_RUNNING=0
    for PID in "${SOCKET_OWNERS[@]}"; do
      if kill -0 "$PID" 2>/dev/null; then
        STILL_RUNNING=1
        break
      fi
    done
    ((STILL_RUNNING == 0)) && break
    sleep 0.2
  done

  for PID in "${SOCKET_OWNERS[@]}"; do
    if kill -0 "$PID" 2>/dev/null; then
      fail "PID $PID did not stop after SIGTERM; no socket or file was removed"
    fi
  done
fi

if lsof -t -- "$CONTROL_SOCKET" >/dev/null 2>&1; then
  fail "the control socket still has an owner; refusing to remove it"
fi

if [[ -S "$CONTROL_SOCKET" ]]; then
  rm -f -- "$CONTROL_SOCKET"
fi

if [[ -f "$APP_LOG" ]]; then
  mv -- "$APP_LOG" "$APP_LOG.before-repair-$(date +%Y%m%d-%H%M%S)"
fi

install -d -m 700 "$CONTROL_DIR"
nohup "$REAL_CODEX" -c features.code_mode_host=true app-server --listen unix:// \
  >"$APP_LOG" 2>&1 </dev/null &

NEW_OWNER=""
for _ in {1..50}; do
  NEW_OWNER="$(lsof -t -- "$CONTROL_SOCKET" 2>/dev/null | head -n 1 || true)"
  [[ -n "$NEW_OWNER" ]] && break
  sleep 0.2
done

[[ -n "$NEW_OWNER" ]] || {
  tail -n 40 "$APP_LOG" >&2 || true
  fail "the replacement app-server did not acquire the control socket"
}

for NAME in HTTP_PROXY HTTPS_PROXY ALL_PROXY; do
  if ! tr '\0' '\n' <"/proc/$NEW_OWNER/environ" | grep -q "^${NAME}="; then
    fail "replacement PID $NEW_OWNER is missing $NAME"
  fi
done

printf 'repair complete\n'
printf 'app-server PID: %s\n' "$NEW_OWNER"
printf 'control socket: %s\n' "$CONTROL_SOCKET"
printf 'persistent SSH launcher: %s -> %s\n' "$REMOTE_CODEX_LINK" "$WRAPPER"
printf 'next: reopen Codex Desktop on Windows and reconnect to this Ubuntu host\n'
