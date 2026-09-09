#!/usr/bin/env python3
"""Bound sensor age using nonce round trips, without synchronized host clocks.

Only the workstation produces /g1pilot/perception_source_status. NX answers
/g1pilot/perception_timing_probe on /g1pilot/perception_timing_reply. A delayed
or replayed reply cannot renew a local monotonic deadline. Helpers are ROS-free.
"""
from __future__ import annotations

import json
import math
import secrets
import time

CONTRACT = 'g1/source-timing/v2'
MAX_AGE = 0.50
MAX_RTT = 0.25
FUTURE_SKEW = 0.10


def finite_number(value):
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)


def status_is_fresh(status, now):
    if not isinstance(status, dict) or status.get('contract') != CONTRACT:
        return False
    validated = status.get('validated_monotonic')
    deadline = status.get('valid_until_monotonic')
    return bool(status.get('ok') is True and finite_number(validated)
                and finite_number(deadline) and validated <= now <= deadline
                and deadline - validated <= MAX_AGE)


def sample_is_fresh(status, stamp_seconds, now):
    if not status_is_fresh(status, now) or not finite_number(stamp_seconds) or stamp_seconds <= 0:
        return False
    source_now = status.get('source_wall_time')
    sent = status.get('probe_sent_monotonic')
    received = status.get('validated_monotonic')
    if not all(finite_number(x) for x in (source_now, sent, received)) or sent > received:
        return False
    # The source measurement was made between send and receive. Counting the
    # ENTIRE round trip plus subsequent residence time is a conservative bound.
    maximum_age = source_now - stamp_seconds + now - sent
    minimum_age = source_now - stamp_seconds + now - received
    return maximum_age <= MAX_AGE and minimum_age >= -FUTURE_SKEW


class TimingExchange:
    def __init__(self):
        self.pending = {}
        self.latest_sent = -math.inf
        self.status = {'contract': CONTRACT, 'ok': False, 'reason': 'waiting for NX timing round trip'}

    def request(self, now):
        self.pending = {k: v for k, v in self.pending.items() if now - v <= MAX_RTT}
        nonce = secrets.token_hex(12)
        self.pending[nonce] = now
        return {'contract': CONTRACT, 'nonce': nonce}

    def receive(self, payload, now):
        if not isinstance(payload, dict) or payload.get('contract') != CONTRACT:
            return False
        nonce = payload.get('nonce')
        if not isinstance(nonce, str):
            return False
        sent = self.pending.pop(nonce, None)
        if sent is None or sent <= self.latest_sent or now < sent:
            return False
        rtt = now - sent
        if rtt > MAX_RTT:
            return False
        self.latest_sent = sent
        source_now = payload.get('source_wall_time')
        ages = [payload.get(k) for k in ('odom_source_age_sec', 'cloud_source_age_sec')]
        valid = (finite_number(source_now) and source_now > 0
                 and all(finite_number(v) and -FUTURE_SKEW <= v <= MAX_AGE for v in ages))
        upper_age = max(ages) + rtt if valid else math.inf
        valid = valid and upper_age <= MAX_AGE and payload.get('ok') is True
        self.status = {
            'contract': CONTRACT, 'ok': bool(valid), 'source_wall_time': source_now if finite_number(source_now) else None,
            'probe_sent_monotonic': sent, 'validated_monotonic': now,
            'valid_until_monotonic': sent + MAX_AGE - max(0., max(ages)) if valid else now - 1,
            'round_trip_sec': rtt,
            'odom_source_age_sec': ages[0] if finite_number(ages[0]) else None,
            'cloud_source_age_sec': ages[1] if finite_number(ages[1]) else None,
            'reason': 'fresh source and bounded transport' if valid else 'NX source data stale or invalid',
        }
        return True

    def snapshot(self, now):
        result = dict(self.status)
        result['ok'] = status_is_fresh(result, now)
        result['report_age_sec'] = (None if 'validated_monotonic' not in result
                                  else now - result['validated_monotonic'])
        if not result['ok'] and self.status.get('ok'):
            result['reason'] = 'NX timing round trip expired'
        return result


class TimingTrace:
    """Bounded two-file trace; diagnostics cannot grow without limit."""
    def __init__(self, directory, max_bytes=10_000_000):
        from pathlib import Path
        self.path = Path(directory) / 'timing.jsonl'
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.max_bytes = max_bytes

    def append(self, payload):
        import os
        record = json.dumps(payload, allow_nan=False, sort_keys=True) + '\n'
        if self.path.exists() and self.path.stat().st_size + len(record.encode()) > self.max_bytes:
            os.replace(self.path, self.path.with_name('timing.previous.jsonl'))
        with self.path.open('a') as output:
            output.write(record)


def main():
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output-dir')
    args = parser.parse_args()
    import rclpy
    from rclpy.node import Node
    from rclpy.qos import QoSProfile, ReliabilityPolicy
    from std_msgs.msg import String

    class TimingNode(Node):
        def __init__(self):
            super().__init__('g1_perception_timing_monitor')
            qos = QoSProfile(depth=1, reliability=ReliabilityPolicy.BEST_EFFORT)
            self.exchange = TimingExchange()
            self.trace = TimingTrace(args.output_dir) if args.output_dir else None
            self.probes = self.create_publisher(String, '/g1pilot/perception_timing_probe', qos)
            self.output = self.create_publisher(String, '/g1pilot/perception_source_status', qos)
            self.create_subscription(String, '/g1pilot/perception_timing_reply', self.receive, qos)
            self.create_timer(0.10, self.probe)
            self.create_timer(0.05, self.publish)
            self.last_log = 0.0

        def probe(self):
            self.probes.publish(String(data=json.dumps(self.exchange.request(time.monotonic()))))

        def receive(self, message):
            try:
                if self.exchange.receive(json.loads(message.data), time.monotonic()) and self.trace:
                    self.trace.append(dict(self.exchange.snapshot(time.monotonic()), local_wall_time=time.time()))
            except (TypeError, ValueError):
                pass

        def publish(self):
            now = time.monotonic()
            status = self.exchange.snapshot(now)
            self.output.publish(String(data=json.dumps(status, allow_nan=False)))
            if now - self.last_log >= 5:
                self.get_logger().info('SOURCE_TIMING ' + json.dumps(status, allow_nan=False))
                self.last_log = now

    rclpy.init()
    node = TimingNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == '__main__':
    main()
