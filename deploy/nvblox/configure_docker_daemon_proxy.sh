#!/usr/bin/env bash
set -euo pipefail

# Update only DREAM's Docker systemd proxy drop-in. This intentionally does
# not install, upgrade, remove, or autoremove any package.

PROXY_URL="${1:-}"
NO_PROXY_LIST="${2:-localhost,127.0.0.1,192.168.0.0/16,10.0.0.0/8,172.16.0.0/12,::1}"
DROPIN_DIR="/etc/systemd/system/docker.service.d"
DROPIN_PATH="$DROPIN_DIR/dream-proxy.conf"
TEMP_FILE=""

cleanup() {
  if [[ -n "$TEMP_FILE" && "$TEMP_FILE" == /tmp/dream-docker-proxy.* ]]; then
    rm -f -- "$TEMP_FILE"
  fi
}
trap cleanup EXIT

if [[ "$EUID" -ne 0 ]]; then
  echo "root is required: sudo bash $0 PROXY_URL [NO_PROXY_LIST]" >&2
  exit 2
fi
if [[ ! "$PROXY_URL" =~ ^https?://[A-Za-z0-9._:-]+/?$ ]]; then
  echo "unsupported proxy URL; use an HTTP(S) URL without credentials or special characters" >&2
  exit 2
fi
if [[ "$NO_PROXY_LIST" == *'"'* || "$NO_PROXY_LIST" == *$'\n'* ]]; then
  echo "NO_PROXY_LIST contains an unsafe quote or newline" >&2
  exit 2
fi
if ! command -v docker >/dev/null 2>&1; then
  echo "Docker is not installed" >&2
  exit 2
fi

TEMP_FILE="$(mktemp /tmp/dream-docker-proxy.XXXXXX)"
printf '%s\n' \
  '[Service]' \
  "Environment=\"HTTP_PROXY=$PROXY_URL\"" \
  "Environment=\"HTTPS_PROXY=$PROXY_URL\"" \
  "Environment=\"NO_PROXY=$NO_PROXY_LIST\"" \
  > "$TEMP_FILE"
install -m 0755 -d "$DROPIN_DIR"
install -m 0644 "$TEMP_FILE" "$DROPIN_PATH"
systemctl daemon-reload
systemctl restart docker
systemctl is-active --quiet docker
systemctl show docker --property=Environment --no-pager
docker info >/dev/null
echo "PASS: Docker daemon proxy configuration is active"
