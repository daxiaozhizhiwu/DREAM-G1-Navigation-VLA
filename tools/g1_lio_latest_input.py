#!/usr/bin/env python3
"""Completion-paced Faster-LIO input. Keeps original cloud geometry/stamps.

Run on NX, in the SLAM container. Input stays /lidar_points_filtered; nothing
bypasses detector filtering. Cold initialization is bounded separately. An
unresponsive LIO latches a fault and requires a managed perception restart.
"""
from __future__ import annotations

import json
import math
import time


class LatestLioInput:
    def __init__(self, maximum_age=.30, output_timeout=.50, bootstrap_frames=10):
        self.maximum_age = maximum_age
        self.output_timeout = output_timeout
        self.bootstrap_frames = bootstrap_frames
        self.latest = None
        self.inflight = None
        self.last_received_stamp = -math.inf
        self.last_output_stamp = -math.inf
        self.last_send = -math.inf
        self.first_send = None
        self.initialized = False
        self.sent = 0
        self.dropped = 0
        self.fault = ''

    def offer(self, stamp, message, wall_now):
        if (not math.isfinite(stamp) or stamp <= 0 or stamp <= self.last_received_stamp
                or not -.10 <= wall_now - stamp <= self.maximum_age):
            self.dropped += 1
            return False
        self.last_received_stamp = stamp
        if self.latest is not None:
            self.dropped += 1
        self.latest = (stamp, message)
        return True

    def acknowledge(self, stamp, wall_now):
        if (not math.isfinite(stamp) or stamp <= self.last_output_stamp
                or not -.10 <= wall_now - stamp <= self.output_timeout):
            return
        self.last_output_stamp = stamp
        self.initialized = True
        if self.inflight is not None and stamp >= self.inflight[0]:
            self.inflight = None

    def take(self, wall_now, mono_now):
        if self.fault:
            return None
        if self.inflight is not None and self.initialized:
            if mono_now - self.inflight[1] > self.output_timeout:
                self.fault = 'LIO output timeout; restart perception after inspection'
            return None
        if not self.initialized:
            if self.first_send is not None and mono_now - self.first_send > 5.0:
                self.fault = 'LIO initialization timeout; no fresh odometry'
                return None
            # Initialization may consume several scans before producing any
            # odometry. Bound both frame count and feed rate; never flood LIO.
            if self.sent >= self.bootstrap_frames or mono_now - self.last_send < .20:
                return None
        if self.latest is None:
            return None
        stamp, message = self.latest
        self.latest = None
        if not -.10 <= wall_now - stamp <= self.maximum_age:
            self.dropped += 1
            return None
        self.inflight = (stamp, mono_now)
        self.first_send = mono_now if self.first_send is None else self.first_send
        self.last_send = mono_now
        self.sent += 1
        return message


def main():
    import rclpy
    from rclpy.node import Node
    from rclpy.qos import QoSProfile, ReliabilityPolicy
    from sensor_msgs.msg import PointCloud2
    from nav_msgs.msg import Odometry
    from std_msgs.msg import String

    class Feeder(Node):
        def __init__(self):
            super().__init__('g1_lio_latest_input')
            self.control = LatestLioInput()
            qos = QoSProfile(depth=1, reliability=ReliabilityPolicy.BEST_EFFORT)
            # The vendor LIO reader may require a reliable offered writer.
            self.output = self.create_publisher(PointCloud2, '/g1_lio/lidar_latest', QoSProfile(depth=1))
            self.status = self.create_publisher(String, '/g1pilot/lio_input_status', qos)
            self.create_subscription(PointCloud2, '/lidar_points_filtered', self.cloud, qos)
            self.create_subscription(Odometry, '/localization/odom', self.odom, qos)
            self.create_timer(.01, self.tick)
            self.create_timer(.20, self.report)
            self.last_log = 0.0

        def wall(self):
            return self.get_clock().now().nanoseconds * 1e-9

        @staticmethod
        def stamp(message):
            return message.header.stamp.sec + message.header.stamp.nanosec * 1e-9

        def cloud(self, message):
            self.control.offer(self.stamp(message), message, self.wall())

        def odom(self, message):
            self.control.acknowledge(self.stamp(message), self.wall())

        def tick(self):
            message = self.control.take(self.wall(), time.monotonic())
            if message is not None:
                self.output.publish(message)

        def report(self):
            c = self.control
            payload = dict(initialized=c.initialized, sent=c.sent, dropped=c.dropped,
                           fault=c.fault, maximum_input_age_sec=c.maximum_age,
                           pending=int(c.latest is not None), inflight=int(c.inflight is not None))
            self.status.publish(String(data=json.dumps(payload)))
            if time.monotonic() - self.last_log >= 5:
                self.get_logger().info('LIO_INPUT ' + json.dumps(payload))
                self.last_log = time.monotonic()

    rclpy.init()
    node = Feeder()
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
