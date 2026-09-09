#!/usr/bin/env python3
"""MuJoCo regression for sequential goals and final-yaw completion."""

import argparse
import json
import math
import time

import rclpy
from geometry_msgs.msg import PoseStamped, Twist
from nav_msgs.msg import Odometry
from rclpy.node import Node
from std_msgs.msg import Bool


def normalize_angle(angle):
    return math.atan2(math.sin(angle), math.cos(angle))


def yaw_from_quaternion(q):
    return math.atan2(
        2.0 * (q.w * q.z + q.x * q.y),
        1.0 - 2.0 * (q.y * q.y + q.z * q.z),
    )


class GoalSequenceMonitor(Node):
    def __init__(self):
        super().__init__("g1pilot_final_yaw_regression")
        self.goal_pub = self.create_publisher(PoseStamped, "/g1pilot/goal", 10)
        self.create_subscription(
            Odometry, "/lidar_odometry/pose_fixed", self._on_odom, 10
        )
        self.create_subscription(Twist, "/g1pilot/cmd_vel", self._on_cmd, 10)
        self.create_subscription(
            Bool, "/g1pilot/goal_reached", self._on_reached, 10
        )
        self.pose = None
        self.command = Twist()
        self.reached_count = 0

    def _on_odom(self, msg):
        self.pose = (
            float(msg.pose.pose.position.x),
            float(msg.pose.pose.position.y),
            yaw_from_quaternion(msg.pose.pose.orientation),
        )

    def _on_cmd(self, msg):
        self.command = msg

    def _on_reached(self, msg):
        if msg.data:
            self.reached_count += 1

    def spin_until(self, predicate, timeout_s):
        deadline = time.monotonic() + timeout_s
        while time.monotonic() < deadline:
            rclpy.spin_once(self, timeout_sec=0.05)
            if predicate():
                return True
        return False

    def send_goal(self, x, y, yaw):
        message = PoseStamped()
        message.header.stamp = self.get_clock().now().to_msg()
        message.header.frame_id = "map"
        message.pose.position.x = float(x)
        message.pose.position.y = float(y)
        message.pose.orientation.z = math.sin(yaw / 2.0)
        message.pose.orientation.w = math.cos(yaw / 2.0)
        self.goal_pub.publish(message)

    def run_goal(self, x, y, yaw, timeout_s):
        reached_before = self.reached_count
        alignment_seen = False
        max_abs_linear_x = 0.0
        max_abs_yaw_rate = 0.0
        self.send_goal(x, y, yaw)
        deadline = time.monotonic() + timeout_s
        while time.monotonic() < deadline:
            rclpy.spin_once(self, timeout_sec=0.05)
            max_abs_linear_x = max(
                max_abs_linear_x, abs(float(self.command.linear.x)))
            max_abs_yaw_rate = max(
                max_abs_yaw_rate, abs(float(self.command.angular.z)))
            if self.pose is not None:
                distance = math.hypot(x - self.pose[0], y - self.pose[1])
                if (
                    distance <= 0.18
                    and abs(self.command.linear.x) <= 1.0e-3
                    and abs(self.command.linear.y) <= 1.0e-3
                    and abs(self.command.angular.z) >= 0.03
                ):
                    alignment_seen = True
            if self.reached_count > reached_before:
                break
        else:
            raise TimeoutError(
                f"goal ({x:.3f}, {y:.3f}, {math.degrees(yaw):.1f} deg) "
                f"did not complete in {timeout_s:.1f} s"
            )

        for _ in range(5):
            rclpy.spin_once(self, timeout_sec=0.05)
        final_x, final_y, final_yaw = self.pose
        return {
            "goal": [x, y, yaw],
            "final_pose": [final_x, final_y, final_yaw],
            "position_error_m": math.hypot(x - final_x, y - final_y),
            "yaw_error_deg": math.degrees(normalize_angle(yaw - final_yaw)),
            "alignment_command_seen": alignment_seen,
            "max_abs_linear_x_mps": max_abs_linear_x,
            "max_abs_yaw_rate_radps": max_abs_yaw_rate,
        }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--forward-m", type=float, default=0.5)
    parser.add_argument("--first-yaw-deg", type=float, default=90.0)
    parser.add_argument("--second-yaw-deg", type=float, default=0.0)
    parser.add_argument("--second-offset-x-m", type=float, default=0.0)
    parser.add_argument("--second-offset-y-m", type=float, default=0.0)
    parser.add_argument("--timeout-s", type=float, default=120.0)
    parser.add_argument("--post-hold-s", type=float, default=10.0)
    args = parser.parse_args()

    rclpy.init()
    node = GoalSequenceMonitor()
    try:
        if not node.spin_until(lambda: node.pose is not None, 10.0):
            raise TimeoutError("navigation odometry was not received")
        start_x, start_y, _ = node.pose
        target_x = start_x + args.forward_m
        target_y = start_y
        results = [
            node.run_goal(
                target_x,
                target_y,
                math.radians(args.first_yaw_deg),
                args.timeout_s,
            ),
            node.run_goal(
                target_x + args.second_offset_x_m,
                target_y + args.second_offset_y_m,
                math.radians(args.second_yaw_deg),
                args.timeout_s,
            ),
        ]
        hold_goal_x = target_x + args.second_offset_x_m
        hold_goal_y = target_y + args.second_offset_y_m
        hold_goal_yaw = math.radians(args.second_yaw_deg)
        hold_deadline = time.monotonic() + args.post_hold_s
        hold_correction_seen = False
        max_hold_yaw_error_deg = 0.0
        while time.monotonic() < hold_deadline:
            rclpy.spin_once(node, timeout_sec=0.05)
            if node.pose is None:
                continue
            yaw_error_deg = abs(math.degrees(
                normalize_angle(hold_goal_yaw - node.pose[2])))
            max_hold_yaw_error_deg = max(
                max_hold_yaw_error_deg, yaw_error_deg)
            if abs(node.command.angular.z) >= 0.03:
                hold_correction_seen = True
        hold_x, hold_y, hold_yaw = node.pose
        hold = {
            "duration_s": args.post_hold_s,
            "final_pose": [hold_x, hold_y, hold_yaw],
            "position_error_m": math.hypot(
                hold_goal_x - hold_x, hold_goal_y - hold_y),
            "yaw_error_deg": math.degrees(
                normalize_angle(hold_goal_yaw - hold_yaw)),
            "max_abs_yaw_error_deg": max_hold_yaw_error_deg,
            "correction_command_seen": hold_correction_seen,
        }

        failures = []
        for index, result in enumerate(results, start=1):
            if result["position_error_m"] > 0.18:
                failures.append(f"goal {index} position tolerance")
            if abs(result["yaw_error_deg"]) > 7.0:
                failures.append(f"goal {index} yaw tolerance")
            if not result["alignment_command_seen"]:
                failures.append(f"goal {index} final-yaw command not observed")
        if hold["position_error_m"] > 0.18:
            failures.append("post-completion position hold")
        if abs(hold["yaw_error_deg"]) > 7.0:
            failures.append("post-completion yaw hold")
        report = {
            "start_pose": [start_x, start_y],
            "goals": results,
            "post_completion_hold": hold,
        }
        print(json.dumps(report, indent=2))
        if failures:
            raise RuntimeError("; ".join(failures))
    finally:
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == "__main__":
    main()
