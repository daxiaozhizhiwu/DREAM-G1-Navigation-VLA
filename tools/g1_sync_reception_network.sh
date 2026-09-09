#!/usr/bin/env bash
set -Eeuo pipefail

ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
SITE_CONFIG="${G1_RECEPTION_NETWORK_CONFIG:-$ROOT/configs/network/g1_reception_network.env}"
VLA_USER="${G1_VLA_USER:-lgj_4090}"
NX_USER="${NX_USER:-dev}"
IDENTITY="${G1_VLA_SSH_IDENTITY:-/home/fq/.ssh/id_ed25519}"
ACTION="${1:-sync}"

[[ -r "$SITE_CONFIG" ]] || { echo "Missing $SITE_CONFIG" >&2; exit 2; }
source "$SITE_CONFIG"

case "$ACTION" in sync|check|runtime-sync) ;; *) echo "Usage: $0 {sync|check|runtime-sync}" >&2; exit 2 ;; esac

for value in "$G1_DREAM_HOST" "$G1_AGENT_HOST" "$G1_VLA_HOST" "$G1_NX_HOST"; do
  [[ "$value" =~ ^([0-9]{1,3}\.){3}[0-9]{1,3}$ ]] || {
    echo "Invalid IPv4 address in $SITE_CONFIG: $value" >&2
    exit 2
  }
done
[[ "$(printf '%s\n' "$G1_DREAM_HOST" "$G1_AGENT_HOST" "$G1_VLA_HOST" "$G1_NX_HOST" | sort -u | wc -l)" -eq 4 ]] || {
  echo "Reception hosts must have four distinct addresses." >&2
  exit 2
}
ip -br -4 addr | grep -Fq "$G1_DREAM_HOST/" || {
  echo "This DREAM host does not own $G1_DREAM_HOST." >&2
  exit 3
}

targets=("$VLA_USER@$G1_VLA_HOST" "$NX_USER@$G1_NX_HOST")
[[ "$ACTION" == runtime-sync ]] || targets+=("Administrator@$G1_AGENT_HOST")
for target in "${targets[@]}"; do
  if [[ "$target" == Administrator@* ]]; then
    ssh -o BatchMode=yes -o ConnectTimeout=5 -o HostKeyAlias=192.168.0.108 -i "$IDENTITY" "$target" ver >/dev/null
  else
    ssh -o BatchMode=yes -o ConnectTimeout=5 -i "$IDENTITY" "$target" true
  fi
done

if [[ "$ACTION" == sync || "$ACTION" == runtime-sync ]]; then
  scp -q -o BatchMode=yes -o ConnectTimeout=5 -i "$IDENTITY" \
    "$SITE_CONFIG" \
    "$VLA_USER@$G1_VLA_HOST:/home/$VLA_USER/文档/sonic_wbc/config/g1_reception_network.env"

  ssh -o BatchMode=yes -o ConnectTimeout=5 -i "$IDENTITY" \
    "$VLA_USER@$G1_VLA_HOST" \
    python3 - "http://$G1_DREAM_HOST:$G1_DREAM_AGENT_PORT" "$G1_NX_HOST" <<'PY'
import json
import sys
from pathlib import Path

path = Path("/home/lgj_4090/文档/sonic_wbc/g1_brain_vla_bridge/config.json")
payload = json.loads(path.read_text(encoding="utf-8"))
payload["dream"]["base_url"] = sys.argv[1]
payload["camera"]["host"] = sys.argv[2]
path.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
PY

  scp -q -o BatchMode=yes -o ConnectTimeout=5 -i "$IDENTITY" \
    "$ROOT/configs/navigation/g1_dual_nic_fastrtps.xml" \
    "$NX_USER@$G1_NX_HOST:/home/$NX_USER/g1_dual_nic_fastrtps.xml"

  if [[ "$ACTION" == sync ]]; then
    scp -q -o BatchMode=yes -o ConnectTimeout=5 -o HostKeyAlias=192.168.0.108 -i "$IDENTITY" \
      "$ROOT/../agent_alignment_20260831/Set-G1ReceptionNetwork.ps1" \
      "Administrator@$G1_AGENT_HOST:C:/Users/Administrator/Desktop/Set-G1ReceptionNetwork.ps1"
    ssh -o BatchMode=yes -o ConnectTimeout=5 -o HostKeyAlias=192.168.0.108 -i "$IDENTITY" \
      "Administrator@$G1_AGENT_HOST" \
      "powershell.exe -NoProfile -ExecutionPolicy Bypass -File C:\\Users\\Administrator\\Desktop\\Set-G1ReceptionNetwork.ps1 -DreamBaseUrl http://$G1_DREAM_HOST:$G1_DREAM_AGENT_PORT -DreamReviewUrl http://$G1_DREAM_HOST:$G1_DREAM_REVIEW_PORT -VlaBaseUrl http://$G1_VLA_HOST:$G1_VLA_HTTP_PORT -AgentHost $G1_AGENT_HOST"
  fi
fi

grep -Fq "$G1_DREAM_HOST" "$ROOT/configs/navigation/g1_workstation_fastrtps_udp.xml" || \
  grep -Fq '${G1_DREAM_HOST}' "$ROOT/configs/navigation/g1_workstation_fastrtps_udp.xml"
ssh -o BatchMode=yes -o ConnectTimeout=5 -i "$IDENTITY" "$VLA_USER@$G1_VLA_HOST" \
  "grep -Fq '$G1_NX_HOST' '/home/$VLA_USER/文档/sonic_wbc/g1_brain_vla_bridge/config.json'"
if [[ "$ACTION" != runtime-sync ]]; then
  ssh -o BatchMode=yes -o ConnectTimeout=5 -o HostKeyAlias=192.168.0.108 -i "$IDENTITY" "Administrator@$G1_AGENT_HOST" \
    "findstr /C:\"http://$G1_DREAM_HOST:$G1_DREAM_AGENT_PORT\" \"C:\\Program Files (x86)\\brain\\master\\config.yaml\" >nul"
fi

echo "G1_RECEPTION_NETWORK_${ACTION^^}_OK dream=$G1_DREAM_HOST agent=$G1_AGENT_HOST vla=$G1_VLA_HOST nx=$G1_NX_HOST"
