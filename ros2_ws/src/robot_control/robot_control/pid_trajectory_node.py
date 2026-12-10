"""Baseline closed-loop PID trajectory follower publishing /cmd_vel at 20 Hz."""

import math
import rclpy
from rclpy.node import Node
from geometry_msgs.msg import Twist
from nav_msgs.msg import Odometry


def _wrap_angle(angle: float) -> float:
    return math.atan2(math.sin(angle), math.cos(angle))


class PIDTrajectoryNode(Node):
    """Tracks analytical reference trajectories using /odometry/filtered."""

    def __init__(self) -> None:
        super().__init__("pid_trajectory_node")
        self.declare_parameter("trajectory", "figure8")
        self.declare_parameter("kp_xy", 1.2)
        self.declare_parameter("kp_yaw", 1.5)
        self.declare_parameter("max_speed", 0.9)

        self.traj = self.get_parameter("trajectory").get_parameter_value().string_value
        self.kp_xy = self.get_parameter("kp_xy").get_parameter_value().double_value
        self.kp_yaw = self.get_parameter("kp_yaw").get_parameter_value().double_value
        self.max_speed = self.get_parameter("max_speed").get_parameter_value().double_value

        self.x = 0.0
        self.y = 0.0
        self.yaw = 0.0
        self.t0 = self.get_clock().now()

        self.create_subscription(Odometry, "/odometry/filtered", self._on_odom, 10)
        self.pub = self.create_publisher(Twist, "/cmd_vel", 10)
        self.create_timer(0.05, self._step)

    def _on_odom(self, msg: Odometry) -> None:
        self.x = msg.pose.pose.position.x
        self.y = msg.pose.pose.position.y
        q = msg.pose.pose.orientation
        self.yaw = math.atan2(2.0 * (q.w * q.z + q.x * q.y), 1.0 - 2.0 * (q.y * q.y + q.z * q.z))

    def _reference(self, t: float) -> tuple[float, float, float, float, float, float]:
        if self.traj == "straight":
            return 0.35 * t, 0.0, 0.0, 0.35, 0.0, 0.0
        if self.traj == "circle":
            r, w = 1.2, 0.35
            xr = r * math.sin(w * t)
            yr = r * (1.0 - math.cos(w * t))
            vxr = r * w * math.cos(w * t)
            vyr = r * w * math.sin(w * t)
            yaw_r = _wrap_angle(w * t)
            return xr, yr, yaw_r, vxr, vyr, w
        # Default figure8
        ax, ay, w = 1.6, 1.0, 0.25
        xr = ax * math.sin(w * t)
        yr = ay * math.sin(2.0 * w * t)
        vxr = ax * w * math.cos(w * t)
        vyr = 2.0 * ay * w * math.cos(2.0 * w * t)
        return xr, yr, 0.0, vxr, vyr, 0.0

    def _step(self) -> None:
        t = (self.get_clock().now() - self.t0).nanoseconds * 1e-9
        xr, yr, yaw_r, vxr_w, vyr_w, wr = self._reference(t)

        ex_w = xr - self.x
        ey_w = yr - self.y
        vx_w = vxr_w + self.kp_xy * ex_w
        vy_w = vyr_w + self.kp_xy * ey_w

        c, s = math.cos(self.yaw), math.sin(self.yaw)
        vx_b = c * vx_w + s * vy_w
        vy_b = -s * vx_w + c * vy_w
        wz = wr + self.kp_yaw * _wrap_angle(yaw_r - self.yaw)

        norm = abs(vx_b) + abs(vy_b) + 0.4 * abs(wz)
        if norm > self.max_speed and norm > 1e-6:
            scale = self.max_speed / norm
            vx_b, vy_b, wz = vx_b * scale, vy_b * scale, wz * scale

        msg = Twist()
        msg.linear.x = float(vx_b)
        msg.linear.y = float(vy_b)
        msg.angular.z = float(wz)
        self.pub.publish(msg)


def main(args=None) -> None:
    rclpy.init(args=args)
    node = PIDTrajectoryNode()
    try:
        rclpy.spin(node)
    finally:
        node.destroy_node()
        rclpy.shutdown()
