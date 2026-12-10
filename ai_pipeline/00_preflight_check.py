#!/usr/bin/env python3
"""Pre-flight ROS 2 topic checker before recording training bags."""

import argparse
import sys
import time
from typing import Dict, List

from common import load_contract


def main() -> None:
    parser = argparse.ArgumentParser(description="Verify required ROS 2 topics before bag recording.")
    parser.add_argument("--seconds", type=float, default=3.0, help="Listening window in seconds.")
    parser.add_argument(
        "--allow-missing-cmd",
        action="store_true",
        help="Do not fail if /cmd_vel is idle when robot is stationary.",
    )
    args = parser.parse_args()

    import rclpy
    from rclpy.node import Node
    from rclpy.qos import qos_profile_sensor_data
    from geometry_msgs.msg import Twist
    from nav_msgs.msg import Odometry
    from sensor_msgs.msg import Imu, JointState
    from std_msgs.msg import Float64MultiArray

    contract = load_contract()
    tcfg = contract["topics"]
    expected_joints: List[str] = contract["robot"]["wheel_joint_names"]

    rclpy.init()

    class PreflightNode(Node):
        def __init__(self) -> None:
            super().__init__("ai_preflight_check")
            self.counts: Dict[str, int] = {
                "odom_ekf": 0,
                "imu": 0,
                "joint_states": 0,
                "wheel_effort_cmd": 0,
                "cmd_vel_mpc": 0,
                "ground_truth_odom": 0,
            }
            self.joint_ok = False
            self.effort_len = 0

            self.create_subscription(Odometry, tcfg["odom_ekf"], lambda _: self._inc("odom_ekf"), 10)
            self.create_subscription(Imu, tcfg["imu"], lambda _: self._inc("imu"), qos_profile_sensor_data)
            self.create_subscription(JointState, tcfg["joint_states"], self._on_joints, qos_profile_sensor_data)
            self.create_subscription(Float64MultiArray, tcfg["wheel_effort_cmd"], self._on_effort, 10)
            self.create_subscription(Twist, tcfg["cmd_vel_mpc"], lambda _: self._inc("cmd_vel_mpc"), 10)
            self.create_subscription(Odometry, tcfg["ground_truth_odom"], lambda _: self._inc("ground_truth_odom"), 10)

        def _inc(self, key: str) -> None:
            self.counts[key] += 1

        def _on_joints(self, msg: JointState) -> None:
            self.counts["joint_states"] += 1
            if len(msg.velocity) >= 4 and all(j in msg.name for j in expected_joints):
                self.joint_ok = True

        def _on_effort(self, msg: Float64MultiArray) -> None:
            self.counts["wheel_effort_cmd"] += 1
            self.effort_len = len(msg.data)

    node = PreflightNode()
    t_end = time.monotonic() + args.seconds
    try:
        while time.monotonic() < t_end:
            rclpy.spin_once(node, timeout_sec=0.05)
    finally:
        counts = dict(node.counts)
        joint_ok = node.joint_ok
        effort_len = node.effort_len
        node.destroy_node()
        rclpy.shutdown()

    print(f"\n=== Pre-flight topic check ({args.seconds:.1f} s) ===")
    failed = False
    for key, count in counts.items():
        hz = count / max(args.seconds, 1e-3)
        optional = args.allow_missing_cmd and key == "cmd_vel_mpc"
        ok = count > 0 or optional
        status = "OK" if ok else "FAIL"
        if not ok:
            failed = True
        print(f"[{status:4s}] {key:18s} ({tcfg[key]:35s}) : {count:4d} msgs (~{hz:5.1f} Hz)")

    if counts["joint_states"] > 0 and not joint_ok:
        print(f"[WARN] /joint_states missing expected wheel_joint_names: {expected_joints}")
    if counts["wheel_effort_cmd"] > 0 and effort_len < 4:
        print(f"[FAIL] /wheel_effort_controller/commands length={effort_len} (expected >= 4)")
        failed = True

    sys.exit(1 if failed else 0)


if __name__ == "__main__":
    main()
