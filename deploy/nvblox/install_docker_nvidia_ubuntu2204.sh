#!/usr/bin/env bash
set -euo pipefail

# Install Docker Engine and NVIDIA Container Toolkit on the audited DREAM host.
# This script is intentionally limited to Ubuntu 22.04 amd64 and refuses
# conflicting distro packages instead of removing them automatically.

ACTION="${1:-}"
NVIDIA_CONTAINER_TOOLKIT_VERSION="${NVIDIA_CONTAINER_TOOLKIT_VERSION:-1.19.1-1}"
INSTALL_USER="${SUDO_USER:-${INSTALL_USER:-fq}}"
INSTALL_PROXY_URL="${INSTALL_PROXY_URL:-}"
INSTALL_NO_PROXY="${INSTALL_NO_PROXY:-localhost,127.0.0.1,192.168.0.0/16,10.0.0.0/8,172.16.0.0/12,::1}"
DOCKER_KEYRING="/etc/apt/keyrings/docker.asc"
DOCKER_SOURCE="/etc/apt/sources.list.d/docker.sources"
DOCKER_PROXY_DROPIN="/etc/systemd/system/docker.service.d/dream-proxy.conf"
NVIDIA_KEYRING="/usr/share/keyrings/nvidia-container-toolkit-keyring.gpg"
NVIDIA_SOURCE="/etc/apt/sources.list.d/nvidia-container-toolkit.list"
INSTALL_TEMP_DIR=""

cleanup_temp_dir() {
  if [[ -n "$INSTALL_TEMP_DIR" && "$INSTALL_TEMP_DIR" == /tmp/dream-docker-install.* ]]; then
    rm -rf -- "$INSTALL_TEMP_DIR"
  fi
}

usage() {
  echo "usage: sudo bash $0 install"
  echo "       sudo INSTALL_PROXY_URL=http://127.0.0.1:7890/ bash $0 install"
  echo "       bash $0 verify"
}

apt_get() {
  local options=(
    -o Acquire::Retries=5
    -o Acquire::http::Timeout=30
    -o Acquire::https::Timeout=30
  )
  if [[ -n "$INSTALL_PROXY_URL" ]]; then
    options+=(
      -o "Acquire::http::Proxy=$INSTALL_PROXY_URL"
      -o "Acquire::https::Proxy=$INSTALL_PROXY_URL"
    )
  fi
  DEBIAN_FRONTEND=noninteractive apt-get "${options[@]}" "$@"
}

curl_fetch() {
  local options=(
    --fail
    --silent
    --show-error
    --location
    --retry 5
    --retry-all-errors
    --connect-timeout 30
  )
  if [[ -n "$INSTALL_PROXY_URL" ]]; then
    options+=(--proxy "$INSTALL_PROXY_URL")
  fi
  curl "${options[@]}" "$@"
}

require_supported_host() {
  # shellcheck disable=SC1091
  source /etc/os-release
  if [[ "${ID:-}" != "ubuntu" || "${VERSION_ID:-}" != "22.04" || "${VERSION_CODENAME:-}" != "jammy" ]]; then
    echo "unsupported operating system: ${PRETTY_NAME:-unknown}; expected Ubuntu 22.04 Jammy" >&2
    exit 2
  fi
  if [[ "$(dpkg --print-architecture)" != "amd64" ]]; then
    echo "unsupported architecture: $(dpkg --print-architecture); expected amd64" >&2
    exit 2
  fi
  if ! getent passwd "$INSTALL_USER" >/dev/null; then
    echo "installation user does not exist: $INSTALL_USER" >&2
    exit 2
  fi
  if ! command -v nvidia-smi >/dev/null 2>&1; then
    echo "nvidia-smi is unavailable; install and validate the NVIDIA driver first" >&2
    exit 2
  fi
  if [[ -n "$INSTALL_PROXY_URL" && ! "$INSTALL_PROXY_URL" =~ ^https?://[A-Za-z0-9._:-]+/?$ ]]; then
    echo "unsupported proxy URL; use an HTTP(S) URL without credentials or special characters" >&2
    exit 2
  fi
}

installed_package() {
  dpkg-query -W -f='${Status}' "$1" 2>/dev/null | grep -qx 'install ok installed'
}

refuse_conflicting_packages() {
  local conflicts=()
  local package
  for package in docker.io docker-compose docker-compose-v2 docker-doc podman-docker containerd runc; do
    if installed_package "$package"; then
      conflicts+=("$package")
    fi
  done
  if (( ${#conflicts[@]} > 0 )); then
    echo "refusing to remove conflicting packages automatically: ${conflicts[*]}" >&2
    echo "review them manually before retrying the official Docker Engine installation" >&2
    exit 3
  fi
}

verify_installation() {
  require_supported_host
  local failed=0
  echo "[verify] host GPU"
  nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv,noheader || failed=1
  echo "[verify] Docker CLI"
  docker --version || failed=1
  echo "[verify] Docker daemon"
  docker info >/dev/null || failed=1
  echo "[verify] NVIDIA runtime registration"
  docker info --format '{{json .Runtimes}}' | grep -q 'nvidia' || failed=1
  echo "[verify] unprivileged hello-world"
  docker run --rm hello-world >/dev/null || failed=1
  echo "[verify] unprivileged GPU container"
  docker run --rm --gpus all ubuntu:22.04 nvidia-smi || failed=1
  if [[ "$failed" != 0 ]]; then
    echo "verification failed" >&2
    return 4
  fi
  echo "PASS: Docker Engine and NVIDIA Container Toolkit are operational for $USER"
}

install_packages() {
  if [[ "$EUID" -ne 0 ]]; then
    echo "installation requires root; run: sudo bash $0 install" >&2
    exit 2
  fi
  if [[ "$INSTALL_USER" == "root" ]]; then
    echo "refusing to configure root as the unprivileged Docker user" >&2
    exit 2
  fi
  require_supported_host
  refuse_conflicting_packages

  local stamp log_path temp_dir docker_key_tmp docker_source_tmp docker_proxy_tmp nvidia_key_tmp nvidia_list_tmp
  stamp="$(date +%Y%m%d_%H%M%S)"
  log_path="/var/log/dream_docker_nvidia_install_${stamp}.log"
  exec > >(tee -a "$log_path") 2>&1
  echo "Installation log: $log_path"
  echo "Install user: $INSTALL_USER"
  echo "Install proxy: ${INSTALL_PROXY_URL:-none}"
  nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv,noheader

  temp_dir="$(mktemp -d /tmp/dream-docker-install.XXXXXX)"
  INSTALL_TEMP_DIR="$temp_dir"
  trap cleanup_temp_dir EXIT
  docker_key_tmp="$temp_dir/docker.asc"
  docker_source_tmp="$temp_dir/docker.sources"
  docker_proxy_tmp="$temp_dir/dream-proxy.conf"
  nvidia_key_tmp="$temp_dir/nvidia-container-toolkit-keyring.gpg"
  nvidia_list_tmp="$temp_dir/nvidia-container-toolkit.list"

  apt_get update
  apt_get install -y --no-install-recommends ca-certificates curl gnupg2

  echo "[install] Docker official apt repository"
  install -m 0755 -d /etc/apt/keyrings
  curl_fetch \
    https://download.docker.com/linux/ubuntu/gpg \
    --output "$docker_key_tmp"
  gpg --batch --show-keys --with-fingerprint "$docker_key_tmp"
  install -m 0644 "$docker_key_tmp" "$DOCKER_KEYRING"
  printf '%s\n' \
    'Types: deb' \
    'URIs: https://download.docker.com/linux/ubuntu' \
    'Suites: jammy' \
    'Components: stable' \
    'Architectures: amd64' \
    'Signed-By: /etc/apt/keyrings/docker.asc' \
    > "$docker_source_tmp"
  install -m 0644 "$docker_source_tmp" "$DOCKER_SOURCE"

  apt_get update
  apt_get install -y \
    docker-ce \
    docker-ce-cli \
    containerd.io \
    docker-buildx-plugin \
    docker-compose-plugin
  if [[ -n "$INSTALL_PROXY_URL" ]]; then
    echo "[configure] Docker daemon proxy"
    printf '%s\n' \
      '[Service]' \
      "Environment=\"HTTP_PROXY=$INSTALL_PROXY_URL\"" \
      "Environment=\"HTTPS_PROXY=$INSTALL_PROXY_URL\"" \
      "Environment=\"NO_PROXY=$INSTALL_NO_PROXY\"" \
      > "$docker_proxy_tmp"
    install -m 0755 -d "$(dirname "$DOCKER_PROXY_DROPIN")"
    install -m 0644 "$docker_proxy_tmp" "$DOCKER_PROXY_DROPIN"
    systemctl daemon-reload
  fi
  systemctl enable --now docker.service containerd.service

  echo "[install] NVIDIA Container Toolkit production apt repository"
  curl_fetch \
    https://nvidia.github.io/libnvidia-container/gpgkey \
    | gpg --batch --yes --dearmor --output "$nvidia_key_tmp"
  gpg --batch --show-keys --with-fingerprint "$nvidia_key_tmp"
  install -m 0644 "$nvidia_key_tmp" "$NVIDIA_KEYRING"
  curl_fetch \
    https://nvidia.github.io/libnvidia-container/stable/deb/nvidia-container-toolkit.list \
    | sed 's#deb https://#deb [signed-by=/usr/share/keyrings/nvidia-container-toolkit-keyring.gpg] https://#g' \
    > "$nvidia_list_tmp"
  install -m 0644 "$nvidia_list_tmp" "$NVIDIA_SOURCE"

  apt_get update
  if ! apt-cache madison nvidia-container-toolkit \
      | awk '{print $3}' \
      | grep -Fxq "$NVIDIA_CONTAINER_TOOLKIT_VERSION"; then
    echo "requested NVIDIA Container Toolkit version is unavailable: $NVIDIA_CONTAINER_TOOLKIT_VERSION" >&2
    echo "available versions:" >&2
    apt-cache madison nvidia-container-toolkit >&2
    exit 5
  fi
  apt_get install -y \
    "nvidia-container-toolkit=$NVIDIA_CONTAINER_TOOLKIT_VERSION" \
    "nvidia-container-toolkit-base=$NVIDIA_CONTAINER_TOOLKIT_VERSION" \
    "libnvidia-container-tools=$NVIDIA_CONTAINER_TOOLKIT_VERSION" \
    "libnvidia-container1=$NVIDIA_CONTAINER_TOOLKIT_VERSION"

  echo "[configure] NVIDIA runtime for Docker"
  nvidia-ctk runtime configure --runtime=docker
  systemctl restart docker

  echo "[configure] unprivileged Docker access for $INSTALL_USER"
  getent group docker >/dev/null || groupadd docker
  usermod -aG docker "$INSTALL_USER"

  echo "[verify] root Docker and GPU access"
  docker version
  docker info --format '{{json .Runtimes}}' | grep -q 'nvidia'
  docker run --rm hello-world
  docker run --rm --gpus all ubuntu:22.04 nvidia-smi

  echo "[verify] refreshed group membership for $INSTALL_USER"
  runuser -u "$INSTALL_USER" -- id
  runuser -u "$INSTALL_USER" -- docker info >/dev/null
  runuser -u "$INSTALL_USER" -- docker run --rm --gpus all ubuntu:22.04 nvidia-smi

  echo "PASS: installation and root/unprivileged GPU container checks completed"
  echo "Log out and log back in before running Docker from the current desktop session."
  echo "The docker group grants root-equivalent host privileges; keep membership limited."
}

case "$ACTION" in
  install)
    install_packages
    ;;
  verify)
    verify_installation
    ;;
  *)
    usage >&2
    exit 2
    ;;
esac
