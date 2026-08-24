#!/usr/bin/env bash
set -euo pipefail

DEPLOY_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
BUNDLE_ROOT="${DEPLOY_ROOT}/final_20260731"
LAPTOP_HOST="${S2_LAPTOP_HOST:-10.11.32.179}"
LAPTOP_USER="${S2_LAPTOP_USER:-fq}"
IDENTITY_FILE="${S2_LAPTOP_IDENTITY:-/home/dream/.ssh/id_ed25519}"
KNOWN_HOSTS="${S2_LAPTOP_KNOWN_HOSTS:-/tmp/s2_laptop_known_hosts}"
REMOTE_STAGE="/tmp/s2_autonomous_final_20260731"

required_local=(
  "${BUNDLE_ROOT}/bin/s2_autonomous_mapping"
  "${BUNDLE_ROOT}/bin/s2_dream_readonly_relays"
  "${BUNDLE_ROOT}/tools/s2_frontier_explorer.py"
  "${BUNDLE_ROOT}/tools/s2_validate_collision_monitor.py"
  "${BUNDLE_ROOT}/tools/s2_nav2_navigation.launch.py"
  "${BUNDLE_ROOT}/tests/test_frontier_explorer.py"
  "${BUNDLE_ROOT}/tests/test_collision_monitor_validation.py"
  "${DEPLOY_ROOT}/s2_keyboard_mapping_bridge.safe.sh"
  "${DEPLOY_ROOT}/../../tools/s2_nav_state_relay_sender.py"
  "${DEPLOY_ROOT}/../../tools/s2_camera_tcp_sender.py"
  "${DEPLOY_ROOT}/../../configs/robots/s2_real_stage1.yaml"
  "${DEPLOY_ROOT}/../../src/dream/s2_relay_protocol.py"
  "${DEPLOY_ROOT}/../../src/dream/s2_camera_tcp_config.py"
  "${DEPLOY_ROOT}/../../src/dream/s2_camera_tcp_protocol.py"
  "${DEPLOY_ROOT}/../../src/dream/s2_camera_standardization.py"
)
for path in "${required_local[@]}"; do
  if [[ ! -f "${path}" ]]; then
    echo "[deploy-s2-auto] missing local artifact: ${path}" >&2
    exit 1
  fi
done

ssh_args=(
  ssh
  -F /dev/null
  -i "${IDENTITY_FILE}"
  -o IdentitiesOnly=yes
  -o StrictHostKeyChecking=yes
  -o UserKnownHostsFile="${KNOWN_HOSTS}"
  -o ConnectTimeout=5
  -o ServerAliveInterval=3
  -o ServerAliveCountMax=2
)
scp_args=(
  scp
  -F /dev/null
  -i "${IDENTITY_FILE}"
  -o IdentitiesOnly=yes
  -o StrictHostKeyChecking=yes
  -o UserKnownHostsFile="${KNOWN_HOSTS}"
  -o ConnectTimeout=5
)
remote="${LAPTOP_USER}@${LAPTOP_HOST}"

echo "[deploy-s2-auto] checking GPU-host -> laptop -> S2 links"
"${ssh_args[@]}" "${remote}" \
  "test \"\$(hostname)\" = fq-Latitude-5490 &&
   ping -c 3 -W 1 192.168.127.10 >/dev/null &&
   test -d /home/dream/nav2/.git"

running="$(
  "${ssh_args[@]}" "${remote}" \
    "pgrep -af '[s]2_keyboard_mapping_control.py|[s]2_nav2_navigation.launch.py|[t]eleop_twist_keyboard|[s]2_nav2_cmd_vel_bridge.py|[s]2_frontier_explorer.py|[s]2_registered_cloud_mapper.py|[s]2_nav_state_relay_sender.py|[s]2_camera_tcp_sender.py' || true"
)"
if [[ -n "${running}" ]]; then
  echo "[deploy-s2-auto] old control/mapping processes are still running:" >&2
  echo "${running}" >&2
  echo "[deploy-s2-auto] return to their original terminal and stop them safely" >&2
  exit 1
fi

"${ssh_args[@]}" "${remote}" \
  "mkdir -p \
    '${REMOTE_STAGE}/bridge/tools' \
    '${REMOTE_STAGE}/bridge/configs/robots' \
    '${REMOTE_STAGE}/bridge/src/dream'"
"${scp_args[@]}" \
  "${BUNDLE_ROOT}/bin/s2_autonomous_mapping" \
  "${BUNDLE_ROOT}/bin/s2_dream_readonly_relays" \
  "${BUNDLE_ROOT}/tools/s2_frontier_explorer.py" \
  "${BUNDLE_ROOT}/tools/s2_validate_collision_monitor.py" \
  "${BUNDLE_ROOT}/tools/s2_nav2_navigation.launch.py" \
  "${BUNDLE_ROOT}/tests/test_frontier_explorer.py" \
  "${BUNDLE_ROOT}/tests/test_collision_monitor_validation.py" \
  "${DEPLOY_ROOT}/s2_keyboard_mapping_bridge.safe.sh" \
  "${remote}:${REMOTE_STAGE}/"
"${scp_args[@]}" \
  "${DEPLOY_ROOT}/../../tools/s2_nav_state_relay_sender.py" \
  "${DEPLOY_ROOT}/../../tools/s2_camera_tcp_sender.py" \
  "${remote}:${REMOTE_STAGE}/bridge/tools/"
"${scp_args[@]}" \
  "${DEPLOY_ROOT}/../../configs/robots/s2_real_stage1.yaml" \
  "${remote}:${REMOTE_STAGE}/bridge/configs/robots/"
"${scp_args[@]}" \
  "${DEPLOY_ROOT}/../../src/dream/s2_relay_protocol.py" \
  "${DEPLOY_ROOT}/../../src/dream/s2_camera_tcp_config.py" \
  "${DEPLOY_ROOT}/../../src/dream/s2_camera_tcp_protocol.py" \
  "${DEPLOY_ROOT}/../../src/dream/s2_camera_standardization.py" \
  "${remote}:${REMOTE_STAGE}/bridge/src/dream/"

"${ssh_args[@]}" "${remote}" 'bash -s' <<'REMOTE'
set -euo pipefail

repo=/home/dream/nav2
bridge=/home/dream/dream_s2_bridge
stage=/tmp/s2_autonomous_final_20260731
expected_commit=fbe0e4a7491de35552fab13fea1279d2db43822e
actual_commit="$(git -C "${repo}" rev-parse HEAD)"
if [[ "${actual_commit}" != "${expected_commit}" ]]; then
  echo "[deploy-s2-auto] unexpected nav2 commit: ${actual_commit}" >&2
  exit 1
fi
require_runtime_hash() {
  local expected="$1"
  local path="$2"
  local actual
  actual="$(sha256sum "${path}" | cut -d' ' -f1)"
  if [[ "${actual}" != "${expected}" ]]; then
    echo "[deploy-s2-auto] unaudited runtime dependency: ${path}" >&2
    echo "[deploy-s2-auto] expected=${expected} actual=${actual}" >&2
    exit 1
  fi
}
require_runtime_hash \
  84f2c13c33d224e261381eb8d187ab00aada19d100b281264cf9c6603f48a1da \
  "${repo}/setup/s2_bundle_env.sh"
require_runtime_hash \
  48467135e569c787778ca0e9bca3318de0493c9bab145286d820ed2bca06afc6 \
  "${repo}/tools/s2_nav2_source_env.sh"
require_runtime_hash \
  04f942967667786700392e6df9be254d3592069c70b009fe69450cc361643e4e \
  "${repo}/tools/s2_registered_cloud_mapper.py"
require_runtime_hash \
  f6db74afed454087e0ac583e050ef7d6081f233c2c8c0cb56fb827a44c86c01a \
  "${repo}/tools/s2_nav2_navigation.sh"
require_runtime_hash \
  6f9c8bb8bb6d9fdf3fc0dc2f5256f88eabf9fa57006c2f05a93697f87ae65bda \
  "${repo}/tools/s2_emergency_stop.py"
require_runtime_hash \
  574085531c5f13a54c57b180630d293e5ae29a5d41de2b285490225ac4abb485 \
  "${repo}/tools/s2_nav2_cmd_vel_bridge.py"
require_runtime_hash \
  7a74b1c84e6d0c20d9f9037415f1f67e3e6f3c65bb78efc5402a92c9855dd7c6 \
  "${repo}/tools/s2_lidar_rviz_bridge.py"
require_runtime_hash \
  a6d4c03e79aec0bf4934da355ff1fadad3d698fcc513b81c36b75d9ebefae281 \
  "${repo}/tools/s2_safety_cloud_relay.py"
require_runtime_hash \
  d3aa85b22ede7829c42a9d9f9e96d76cd0b91b94385e145b9285ded2c27aaf18 \
  "${repo}/tools/s2_goal_pose_bridge.py"
require_runtime_hash \
  9fd073cf5a9860e382a0aaeebbbc0a379273cea040c9f2767b8fcc91fe92188f \
  "${repo}/tools/s2_ultrasonic_relay.py"
require_runtime_hash \
  16de24a1cd0970cb22fedc16a1c8009abe1ba14689705748fd702c458c5e15cd \
  "${repo}/tools/s2_robot_model.py"
require_runtime_hash \
  7522df363f968147c6ee507e0a00be6631d70cf342ecb77876a5689e241c73ba \
  "${repo}/configs/navigation/s2_nav2_params.yaml"
require_runtime_hash \
  1e4f9628e131e680cf3287a10918072d319ef0e3a481023dbac2795f0203a5ad \
  "${repo}/robot_description/S2_3DURDF_gazebo_clean.urdf"
require_runtime_hash \
  2ee4dd4476d986a18711877bdee8c77dc87b58d882943c00a94c84f566c29781 \
  "${repo}/nav2_ws/install/setup.bash"

stamp="$(date +%Y%m%d_%H%M%S)"
backup="/home/dream/s2_nav2_backups/s2_autonomous_final_${stamp}"
mkdir -p \
  "${backup}/nav2/bin" \
  "${backup}/nav2/tools" \
  "${backup}/nav2/tests" \
  "${backup}/bridge/tools" \
  "${backup}/bridge/configs/robots" \
  "${backup}/bridge/src/dream"
for relative in \
  bin/s2_autonomous_mapping \
  bin/s2_dream_readonly_relays \
  tools/s2_frontier_explorer.py \
  tools/s2_validate_collision_monitor.py \
  tools/s2_nav2_navigation.launch.py \
  tools/s2_keyboard_mapping_bridge.sh \
  tests/test_frontier_explorer.py \
  tests/test_collision_monitor_validation.py; do
  if [[ -e "${repo}/${relative}" ]]; then
    cp --preserve=mode,timestamps \
      "${repo}/${relative}" "${backup}/nav2/${relative}"
  fi
done
for relative in \
  tools/s2_nav_state_relay_sender.py \
  tools/s2_camera_tcp_sender.py \
  configs/robots/s2_real_stage1.yaml \
  src/dream/s2_relay_protocol.py \
  src/dream/s2_camera_tcp_config.py \
  src/dream/s2_camera_tcp_protocol.py \
  src/dream/s2_camera_standardization.py; do
  if [[ -e "${bridge}/${relative}" ]]; then
    cp --preserve=mode,timestamps \
      "${bridge}/${relative}" "${backup}/bridge/${relative}"
  fi
done

install -m 0755 "${stage}/s2_autonomous_mapping" \
  "${repo}/bin/s2_autonomous_mapping"
install -m 0755 "${stage}/s2_dream_readonly_relays" \
  "${repo}/bin/s2_dream_readonly_relays"
install -m 0755 "${stage}/s2_frontier_explorer.py" \
  "${repo}/tools/s2_frontier_explorer.py"
install -m 0755 "${stage}/s2_validate_collision_monitor.py" \
  "${repo}/tools/s2_validate_collision_monitor.py"
install -m 0644 "${stage}/s2_nav2_navigation.launch.py" \
  "${repo}/tools/s2_nav2_navigation.launch.py"
install -m 0755 "${stage}/s2_keyboard_mapping_bridge.safe.sh" \
  "${repo}/tools/s2_keyboard_mapping_bridge.sh"
install -m 0755 "${stage}/test_frontier_explorer.py" \
  "${repo}/tests/test_frontier_explorer.py"
install -m 0755 "${stage}/test_collision_monitor_validation.py" \
  "${repo}/tests/test_collision_monitor_validation.py"
mkdir -p \
  "${bridge}/tools" \
  "${bridge}/configs/robots" \
  "${bridge}/src/dream"
install -m 0755 "${stage}/bridge/tools/s2_nav_state_relay_sender.py" \
  "${bridge}/tools/s2_nav_state_relay_sender.py"
install -m 0755 "${stage}/bridge/tools/s2_camera_tcp_sender.py" \
  "${bridge}/tools/s2_camera_tcp_sender.py"
install -m 0644 "${stage}/bridge/configs/robots/s2_real_stage1.yaml" \
  "${bridge}/configs/robots/s2_real_stage1.yaml"
for module in \
  s2_relay_protocol.py \
  s2_camera_tcp_config.py \
  s2_camera_tcp_protocol.py \
  s2_camera_standardization.py; do
  install -m 0644 "${stage}/bridge/src/dream/${module}" \
    "${bridge}/src/dream/${module}"
done

test "$(sha256sum "${repo}/bin/s2_autonomous_mapping" | cut -d' ' -f1)" = \
  4efec0875f98dbc1708448af23410ac5659219ab7059af86366c3d6ff2bfc76e
test "$(sha256sum "${repo}/bin/s2_dream_readonly_relays" | cut -d' ' -f1)" = \
  883771cdcab899970944ac61733e14af4a74fa64ef61412c5a26a594b4fe9b51
test "$(sha256sum "${repo}/tools/s2_frontier_explorer.py" | cut -d' ' -f1)" = \
  4985cee74c8d19a94d96581035fbad057c0b06f71fe5a0da90b550ddaffbd1ea
test "$(sha256sum "${repo}/tools/s2_validate_collision_monitor.py" | cut -d' ' -f1)" = \
  ff740b7307ebf1acd2ff2d21f4db70113555c0def6e4765300e33351578e8c87
test "$(sha256sum "${repo}/tools/s2_nav2_navigation.launch.py" | cut -d' ' -f1)" = \
  d88620ca2809c020ae5ab0a2127ca5391ae9b19173345e8ac2ead7868b7acb2c
test "$(sha256sum "${repo}/tools/s2_keyboard_mapping_bridge.sh" | cut -d' ' -f1)" = \
  ee5d1751cc4105e3241e8a44d5ff59bd9c279931bccf8d01417435e36fd5d162
test "$(sha256sum "${repo}/tests/test_frontier_explorer.py" | cut -d' ' -f1)" = \
  1c69326d7cc5dab2541edca974cd6dacd5255341bfe0ff8d43c2ad0c0013c8c0
test "$(sha256sum "${repo}/tests/test_collision_monitor_validation.py" | cut -d' ' -f1)" = \
  d548e847c378c85df77615a82ca873bc2d5f31a32c1b1e4f0519c193f3044f8d
test "$(sha256sum "${bridge}/tools/s2_nav_state_relay_sender.py" | cut -d' ' -f1)" = \
  1bf9b273016eec0565ace02394d7d83dc7bf67ae07009f8a2f7b4848827f5464
test "$(sha256sum "${bridge}/tools/s2_camera_tcp_sender.py" | cut -d' ' -f1)" = \
  c6f997be8035b01177968745a27887d334401465b379dfb22a69feceffd14d43
test "$(sha256sum "${bridge}/configs/robots/s2_real_stage1.yaml" | cut -d' ' -f1)" = \
  41234f14aeff56b3c447648cfbbbf3431531c369166cb1d610f5f9735f37322c
test "$(sha256sum "${bridge}/src/dream/s2_relay_protocol.py" | cut -d' ' -f1)" = \
  6063eb4a7d45fb02424902ae3a37922371ec17126e5a9105ddf9bbdeb7d0de4f
test "$(sha256sum "${bridge}/src/dream/s2_camera_tcp_config.py" | cut -d' ' -f1)" = \
  c906e976a4539549cde9cd39635d07550014fc1c782d467a368e972af5a36099
test "$(sha256sum "${bridge}/src/dream/s2_camera_tcp_protocol.py" | cut -d' ' -f1)" = \
  19adb64a2c2a81d00f918c486b5edc8631ab237e38fbc9afa848e39f8af953c9
test "$(sha256sum "${bridge}/src/dream/s2_camera_standardization.py" | cut -d' ' -f1)" = \
  f7873b849e543eb7ad89c231d6ebb37f111de7bcc4155c7c839c6e6b02ea87b1

bash -n "${repo}/bin/s2_autonomous_mapping"
bash -n "${repo}/bin/s2_dream_readonly_relays"
bash -n "${repo}/tools/s2_keyboard_mapping_bridge.sh"
/usr/bin/python3 -m py_compile \
  "${repo}/tools/s2_frontier_explorer.py" \
  "${repo}/tools/s2_validate_collision_monitor.py" \
  "${repo}/tools/s2_nav2_navigation.launch.py" \
  "${bridge}/tools/s2_nav_state_relay_sender.py" \
  "${bridge}/tools/s2_camera_tcp_sender.py" \
  "${bridge}/src/dream/s2_relay_protocol.py" \
  "${bridge}/src/dream/s2_camera_tcp_config.py" \
  "${bridge}/src/dream/s2_camera_tcp_protocol.py" \
  "${bridge}/src/dream/s2_camera_standardization.py"
(
  cd "${repo}"
  PYTHONPATH="${repo}" /usr/bin/python3 tests/test_frontier_explorer.py
  PYTHONPATH="${repo}" /usr/bin/python3 \
    tests/test_collision_monitor_validation.py
  git diff --check -- \
    bin/s2_autonomous_mapping \
    bin/s2_dream_readonly_relays \
    tools/s2_frontier_explorer.py \
    tools/s2_validate_collision_monitor.py \
    tools/s2_nav2_navigation.launch.py \
    tools/s2_keyboard_mapping_bridge.sh \
    tests/test_frontier_explorer.py \
    tests/test_collision_monitor_validation.py
)

echo "[deploy-s2-auto] deployment and static tests: PASS"
echo "[deploy-s2-auto] backup: ${backup}"
echo "[deploy-s2-auto] no motion command was issued"
REMOTE

echo
echo "[deploy-s2-auto] next step (interactive laptop SSH):"
echo "  cd /home/dream/nav2"
echo "  export S2_NETWORK_INTERFACE=enp0s31f6"
echo "  export S2_NAV2_USE_RVIZ=false"
echo "  export S2_AUTO_MAPPING_MAX_RUNTIME_SEC=180"
echo "  export S2_AUTO_MAPPING_MAX_GOALS=1"
echo "  unset S2_AUTONOMOUS_ARM"
echo "  ./bin/s2_autonomous_mapping preview"
