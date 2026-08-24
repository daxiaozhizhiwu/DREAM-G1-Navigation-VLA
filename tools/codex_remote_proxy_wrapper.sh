#!/usr/bin/env bash
#
# Proxy-aware Codex launcher for non-interactive SSH sessions.
#
# Codex Desktop prepends ~/.local/bin when it starts the Ubuntu app-server
# through SSH.  Install a symlink named ~/.local/bin/codex that points to this
# file so the remotely started app-server inherits the workstation proxy.

set -euo pipefail

readonly DEFAULT_HTTP_PROXY="http://127.0.0.1:7890/"
readonly DEFAULT_ALL_PROXY="socks://127.0.0.1:7890/"
readonly DEFAULT_NO_PROXY="localhost,127.0.0.1,192.168.0.0/16,10.0.0.0/8,172.16.0.0/12,::1,10.11.32.179,192.168.127.10"

export HTTP_PROXY="${HTTP_PROXY:-$DEFAULT_HTTP_PROXY}"
export HTTPS_PROXY="${HTTPS_PROXY:-$DEFAULT_HTTP_PROXY}"
export ALL_PROXY="${ALL_PROXY:-$DEFAULT_ALL_PROXY}"
export NO_PROXY="${NO_PROXY:-$DEFAULT_NO_PROXY}"
export http_proxy="${http_proxy:-$HTTP_PROXY}"
export https_proxy="${https_proxy:-$HTTPS_PROXY}"
export all_proxy="${all_proxy:-$ALL_PROXY}"
export no_proxy="${no_proxy:-$NO_PROXY}"

readonly PINNED_CODEX="/home/dream/.nvm/versions/node/v22.23.0/bin/codex"

if [[ -x "$PINNED_CODEX" && "$PINNED_CODEX" != "$0" ]]; then
  exec "$PINNED_CODEX" "$@"
fi

mapfile -t CODEX_CANDIDATES < <(
  find /home/dream/.nvm/versions/node -mindepth 3 -maxdepth 3 \
    -path '*/bin/codex' -type f -o -path '*/bin/codex' -type l 2>/dev/null |
    sort -V
)

if ((${#CODEX_CANDIDATES[@]} == 0)); then
  printf 'error: the real Codex CLI was not found under ~/.nvm/versions/node\n' >&2
  exit 127
fi

exec "${CODEX_CANDIDATES[-1]}" "$@"
