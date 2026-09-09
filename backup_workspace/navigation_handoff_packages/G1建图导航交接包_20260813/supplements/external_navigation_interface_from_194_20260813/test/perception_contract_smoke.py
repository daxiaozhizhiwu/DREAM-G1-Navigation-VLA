#!/usr/bin/env python3
"""Isolated DDS contract test; starts no planner, adapter or robot process."""

import time

import rclpy
from geometry_msgs.msg import PoseStamped, PoseWithCovarianceStamped
from nav_msgs.msg import OccupancyGrid, Odometry
from rclpy.node import Node
from rclpy.qos import DurabilityPolicy, QoSProfile, ReliabilityPolicy
from std_msgs.msg import Bool, Float32, String


class ContractClient(Node):
    def __init__(self):
        super().__init__('perception_navigation_contract_client')
        transient = QoSProfile(depth=1)
        transient.reliability = ReliabilityPolicy.RELIABLE
        transient.durability = DurabilityPolicy.TRANSIENT_LOCAL
        reliable = QoSProfile(depth=10)
        reliable.reliability = ReliabilityPolicy.RELIABLE

        self.map_id_pub = self.create_publisher(
            String, '/perception_navigation/map_id', transient)
        self.session_pub = self.create_publisher(
            String,
            '/perception_navigation/localization_session_id',
            transient,
        )
        self.map_pub = self.create_publisher(
            OccupancyGrid, '/perception_navigation/map', transient)
        self.pose_pub = self.create_publisher(
            PoseWithCovarianceStamped,
            '/perception_navigation/pose',
            reliable,
        )
        self.confidence_pub = self.create_publisher(
            Float32, '/perception_navigation/confidence', reliable)
        self.heartbeat_pub = self.create_publisher(
            Bool, '/perception_navigation/heartbeat', reliable)
        self.goal_pub = self.create_publisher(
            PoseStamped, '/perception_navigation/goal', reliable)
        self.operator_pub = self.create_publisher(
            Bool, '/g1pilot/auto_enable', reliable)
        self.estop_pub = self.create_publisher(
            Bool, '/g1pilot/emergency_stop', reliable)

        self.seen = {
            'ready': False,
            'map': False,
            'pose': False,
            'goal_count': 0,
            'cancel_count': 0,
        }
        self.create_subscription(
            Bool,
            '/perception_navigation/ready',
            self._on_ready,
            transient,
        )
        self.create_subscription(
            OccupancyGrid,
            '/g1pilot/navigation_map',
            lambda _: self.seen.__setitem__('map', True),
            transient,
        )
        self.create_subscription(
            Odometry,
            '/lidar_odometry/pose_fixed',
            lambda _: self.seen.__setitem__('pose', True),
            reliable,
        )
        self.create_subscription(
            PoseStamped,
            '/g1pilot/goal',
            self._on_internal_goal,
            reliable,
        )
        self.create_subscription(
            Bool,
            '/g1pilot/cancel',
            self._on_internal_cancel,
            reliable,
        )

        self.pose = PoseWithCovarianceStamped()
        self.pose.header.frame_id = 'map'
        self.pose.pose.pose.orientation.w = 1.0
        self.pose.pose.covariance[0] = 0.01
        self.pose.pose.covariance[7] = 0.01
        self.pose.pose.covariance[35] = 0.01

    def _on_ready(self, message):
        self.seen['ready'] = bool(message.data)

    def _on_internal_goal(self, _message):
        self.seen['goal_count'] += 1

    def _on_internal_cancel(self, message):
        if message.data:
            self.seen['cancel_count'] += 1

    def spin_for(self, duration, *, healthy=False):
        deadline = time.monotonic() + duration
        while time.monotonic() < deadline:
            if healthy:
                self.pose.header.stamp = self.get_clock().now().to_msg()
                self.pose_pub.publish(self.pose)
                self.confidence_pub.publish(Float32(data=0.90))
                self.heartbeat_pub.publish(Bool(data=True))
                self.operator_pub.publish(Bool(data=True))
                self.estop_pub.publish(Bool(data=False))
            rclpy.spin_once(self, timeout_sec=0.02)

    def publish_map_transaction(self):
        self.map_id_pub.publish(String(data='office-map-v1'))
        self.spin_for(0.25)
        grid = OccupancyGrid()
        grid.header.frame_id = 'map'
        grid.header.stamp = self.get_clock().now().to_msg()
        grid.info.resolution = 0.10
        grid.info.width = 20
        grid.info.height = 20
        grid.info.origin.position.x = -1.0
        grid.info.origin.position.y = -1.0
        grid.info.origin.orientation.w = 1.0
        grid.data = [0] * 400
        self.map_pub.publish(grid)
        self.spin_for(0.25)
        self.session_pub.publish(String(data='localization-session-1'))

    def publish_goal(self):
        goal = PoseStamped()
        goal.header.frame_id = 'map'
        goal.header.stamp = self.get_clock().now().to_msg()
        goal.pose.position.x = 0.50
        goal.pose.orientation.w = 1.0
        self.goal_pub.publish(goal)


def main():
    rclpy.init()
    node = ContractClient()
    try:
        node.spin_for(0.50)
        node.publish_map_transaction()
        node.spin_for(1.80, healthy=True)
        assert node.seen['ready'], node.seen
        assert node.seen['map'], node.seen
        assert node.seen['pose'], node.seen

        node.publish_goal()
        node.spin_for(0.30, healthy=True)
        assert node.seen['goal_count'] == 1, node.seen

        stale_pose = node.pose
        now = node.get_clock().now().nanoseconds * 1.0e-9
        stale_seconds = now - 2.0
        stale_pose.header.stamp.sec = int(stale_seconds)
        stale_pose.header.stamp.nanosec = int(
            (stale_seconds - int(stale_seconds)) * 1.0e9)
        node.pose_pub.publish(stale_pose)
        node.spin_for(0.30)
        assert not node.seen['ready'], node.seen
        assert node.seen['cancel_count'] >= 1, node.seen
        print('PERCEPTION_NAVIGATION_CONTRACT_SMOKE_PASS', node.seen)
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == '__main__':
    main()
