#!/usr/bin/env python3
"""Publish rich cmd_vel excitation patterns (20 Hz) for data collection before MPC is ready."""

import argparse
import math
import time
import numpy as np

from common import load_contract, set_seed


def _clamp_mecanum(vx: float, vy: float, wz: float, limit: float) -> tuple[float, float, float]:
    norm = abs(vx) + abs(vy) + 0.4 * abs(wz)
    if norm > limit and norm > 1e-6:
        scale = limit / norm
        return vx * scale, vy * scale, wz * scale
    return vx, vy, wz


def _compute_twist(pattern: str, t: float, seed: int) -> tuple[float, float, float]:
    if pattern == "straight":
        vx = 0.55 * math.sin(0.4 * t) + 0.25
        return vx, 0.0, 0.0
    if pattern == "lateral":
        vy = 0.50 * math.sin(0.5 * t)
        return 0.0, vy, 0.0
    if pattern == "circle":
        return 0.45, 0.0, 0.65
    if pattern == "figure8":
        return 0.50, 0.18 * math.sin(0.5 * t), 0.75 * math.sin(0.35 * t)
    if pattern == "excitation":
        # Multi-sine + step-like modulation covering forward, lateral, and yaw dynamics
        phase = seed * 0.37
        vx = 0.45 * math.sin(0.55 * t + phase) + 0.25 * float(np.sign(math.sin(0.2 * t)))
        vy = 0.35 * math.sin(0.85 * t + 1.1 * phase)
        wz = 0.70 * math.sin(0.45 * t + 0.7 * phase)
        return float(vx), float(vy), float(wz)
    raise ValueError(f"Unknown pattern: {pattern}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Publish cmd_vel excitation trajectories at 20 Hz.")
    parser.add_argument(
        "--pattern",
        choices=["straight", "lateral", "circle", "figure8", "excitation"],
        default="excitation",
    )
    parser.add_argument("--duration-s", type=float, default=45.0)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    import rclpy
    from rclpy.node import Node
    from geometry_msgs.msg import Twist

    contract = load_contract()
    set_seed(args.seed)
    cmd_topic = contract["topics"]["cmd_vel_mpc"]
    rate_hz = float(contract["rates_hz"]["mpc"])
    max_vel = float(contract["robot"]["max_linear_vel_mps"])

    rclpy.init()
    node = Node("cmd_vel_excitator")
    pub = node.create_publisher(Twist, cmd_topic, 10)

    def _pub_twist(vx: float, vy: float, wz: float) -> None:
        msg = Twist()
        msg.linear.x = float(vx)
        msg.linear.y = float(vy)
        msg.angular.z = float(wz)
        pub.publish(msg)

    t0 = time.monotonic()
    dt = 1.0 / rate_hz
    print(f"Publishing '{args.pattern}' on {cmd_topic} for {args.duration_s:.1f}s (seed={args.seed})...")
    try:
        while rclpy.ok():
            elapsed = time.monotonic() - t0
            if elapsed >= args.duration_s:
                break
            vx, vy, wz = _compute_twist(args.pattern, elapsed, args.seed)
            vx, vy, wz = _clamp_mecanum(vx, vy, wz, max_vel)
            _pub_twist(vx, vy, wz)
            rclpy.spin_once(node, timeout_sec=0.0)
            time.sleep(dt)
    except KeyboardInterrupt:
        pass
    finally:
        _pub_twist(0.0, 0.0, 0.0)
        node.destroy_node()
        rclpy.shutdown()
        print("Stopped excitation publisher and sent zero cmd_vel.")


if __name__ == "__main__":
    main()
