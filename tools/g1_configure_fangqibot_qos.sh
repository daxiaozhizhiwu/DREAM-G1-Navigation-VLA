#!/usr/bin/env bash
set -Eeuo pipefail

interface="${1:?network interface is required}"
command -v tc >/dev/null
ip link show "$interface" >/dev/null

for rule in \
  "-p tcp --sport 5557 -j DSCP --set-dscp-class EF" \
  "-p tcp --dport 5557 -j DSCP --set-dscp-class EF" \
  "-p tcp --sport 5556 -j DSCP --set-dscp-class EF" \
  "-p tcp --dport 5556 -j DSCP --set-dscp-class EF"; do
  # shellcheck disable=SC2086
  iptables -t mangle -C OUTPUT $rule 2>/dev/null || \
    iptables -t mangle -A OUTPUT $rule
done

if tc qdisc replace dev "$interface" root cake \
    bandwidth 20mbit diffserv4 ack-filter 2>/tmp/g1_tc_error; then
  echo "G1_QDISC=CAKE_20MBIT interface=$interface"
else
  cat /tmp/g1_tc_error >&2 || true
  if tc qdisc replace dev "$interface" root fq_codel \
      limit 1024 flows 1024 target 5ms interval 100ms ecn 2>/tmp/g1_tc_error; then
    echo "G1_QDISC=FQ_CODEL interface=$interface"
  else
    cat /tmp/g1_tc_error >&2 || true
    if tc qdisc replace dev "$interface" root tbf \
        rate 20mbit burst 64kb latency 50ms 2>/tmp/g1_tc_error; then
      echo "G1_QDISC=TBF_20MBIT interface=$interface"
    else
      cat /tmp/g1_tc_error >&2 || true
      echo "G1_QDISC=UNCHANGED interface=$interface"
    fi
  fi
fi

tc -s qdisc show dev "$interface"
echo "G1_FANGQIBOT_QOS_READY interface=$interface ports=5556,5557"
