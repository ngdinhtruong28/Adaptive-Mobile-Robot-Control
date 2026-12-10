"""100 Hz Wheel PID effort controller with anti-windup and 50 Hz wheel odometry publisher."""

import math
import numpy as np
import rclpy
from rclpy.node import Node
from geometry_msgs.msg import Twist
from nav_msgs.msg import Odometry
from sensor_msgs.msg import JointState
from std_msgs.msg import Float64MultiArray


WHEEL_JOINT_NAMES = (
    "front_left_wheel_joint",
    "front_right_wheel_joint",
    "rear_left_wheel_joint",
    "rear_right_wheel_joint",
)


class WheelPIDNode(Node):
    """Converts /cmd_vel to 4 wheel effort commands (100 Hz) and publishes /wheel_odom."""

    def __init__(self) -> None:
        super().__init__("wheel_pid_node")
        self.declare_parameter("drive_type", "mecanum")
        self.declare_parameter("wheel_radius_m", 0.075)
        self.declare_parameter("half_wheelbase_lx_m", 0.20)
        self.declare_parameter("half_track_ly_m", 0.20)
        self.declare_parameter("kp", 0.28)
        self.declare_parameter("ki", 1.40)
        self.declare_parameter("kd", 0.004)
        self.declare_parameter("max_effort_nm", 3.0)
        self.declare_parameter("cmd_timeout_s", 0.5)

        self.drive_type = self.get_parameter("drive_type").get_parameter_value().string_value
        self.r = self.get_parameter("wheel_radius_m").get_parameter_value().double_value
        self.lx = self.get_parameter("half_wheelbase_lx_m").get_parameter_value().double_value
        self.ly = self.get_parameter("half_track_ly_m").get_parameter_value().double_value
        self.kp = self.get_parameter("kp").get_parameter_value().double_value
        self.ki = self.get_parameter("ki").get_parameter_value().double_value
        self.kd = self.get_parameter("kd").get_parameter_value().double_value
        self.max_effort = self.get_parameter("max_effort_nm").get_parameter_value().double_value
        self.cmd_timeout = self.get_parameter("cmd_timeout_s").get_parameter_value().double_value

        self.target_cmd = np.zeros(3, dtype=np.float64)
        self.last_cmd_time = self.get_clock().now()
        self.wheel_vel = np.zeros(4, dtype=np.float64)

        self.integral = np.zeros(4, dtype=np.float64)
        self.prev_err = np.zeros(4, dtype=np.float64)

        self.pose_x = 0.0
        self.pose_y = 0.0
        self.pose_yaw = 0.0
        self.last_odom_time = self.get_clock().now()

        self.create_subscription(Twist, "/cmd_vel", self._on_cmd, 10)
        self.create_subscription(JointState, "/joint_states", self._on_joints, 10)

        self.effort_pub = self.create_publisher(Float64MultiArray, "/wheel_effort_controller/commands", 10)
        self.odom_pub = self.create_publisher(Odometry, "/wheel_odom", 10)

        self.dt_pid = 0.01
        self.create_timer(self.dt_pid, self._control_step)
        self.create_timer(0.02, self._odom_step)

    def _on_cmd(self, msg: Twist) -> None:
        self.target_cmd = np.array([msg.linear.x, msg.linear.y, msg.angular.z], dtype=np.float64)
        self.last_cmd_time = self.get_clock().now()

    def _on_joints(self, msg: JointState) -> None:
        if len(msg.velocity) < 4:
            return
        if msg.name and all(n in msg.name for n in WHEEL_JOINT_NAMES):
            idx = {n: i for i, n in enumerate(msg.name)}
            self.wheel_vel = np.array([msg.velocity[idx[n]] for n in WHEEL_JOINT_NAMES], dtype=np.float64)
        else:
            self.wheel_vel = np.asarray(msg.velocity[:4], dtype=np.float64)

    def _inverse_kinematics(self, cmd: np.ndarray) -> np.ndarray:
        vx, vy, wz = cmd
        if self.drive_type == "mecanum":
            k = self.lx + self.ly
            return np.array([
                (vx - vy - k * wz) / self.r,
                (vx + vy + k * wz) / self.r,
                (vx + vy - k * wz) / self.r,
                (vx - vy + k * wz) / self.r,
            ])
        w_l = (vx - self.ly * wz) / self.r
        w_r = (vx + self.ly * wz) / self.r
        return np.array([w_l, w_r, w_l, w_r])

    def _forward_kinematics(self, w: np.ndarray) -> np.ndarray:
        if self.drive_type == "mecanum":
            vx = (self.r / 4.0) * (w[0] + w[1] + w[2] + w[3])
            vy = (self.r / 4.0) * (-w[0] + w[1] + w[2] - w[3])
            wz = (self.r / (4.0 * (self.lx + self.ly))) * (-w[0] + w[1] - w[2] + w[3])
            return np.array([vx, vy, wz])
        w_l = 0.5 * (w[0] + w[2])
        w_r = 0.5 * (w[1] + w[3])
        return np.array([
            0.5 * self.r * (w_l + w_r),
            0.0,
            (self.r / (2.0 * self.ly)) * (w_r - w_l),
        ])

    def _control_step(self) -> None:
        now = self.get_clock().now()
        age = (now - self.last_cmd_time).nanoseconds * 1e-9
        cmd = self.target_cmd if age <= self.cmd_timeout else np.zeros(3)

        w_ref = self._inverse_kinematics(cmd)
        err = w_ref - self.wheel_vel
        d_err = (err - self.prev_err) / self.dt_pid
        self.prev_err = err.copy()

        # Conditional integration anti-windup
        raw_u = self.kp * err + self.ki * self.integral + self.kd * d_err
        sat = np.abs(raw_u) >= self.max_effort
        same_sign = (raw_u * err) > 0.0
        integrate_mask = ~(sat & same_sign)
        self.integral = np.clip(
            self.integral + np.where(integrate_mask, err * self.dt_pid, 0.0),
            -self.max_effort / max(self.ki, 1e-3),
            self.max_effort / max(self.ki, 1e-3),
        )
        u = np.clip(self.kp * err + self.ki * self.integral + self.kd * d_err, -self.max_effort, self.max_effort)

        msg = Float64MultiArray()
        msg.data = [float(x) for x in u]
        self.effort_pub.publish(msg)

    def _odom_step(self) -> None:
        now = self.get_clock().now()
        dt = (now - self.last_odom_time).nanoseconds * 1e-9
        self.last_odom_time = now
        if dt <= 0.0 or dt > 0.5:
            return

        vx, vy, wz = self._forward_kinematics(self.wheel_vel)
        c, s = math.cos(self.pose_yaw), math.sin(self.pose_yaw)
        self.pose_x += (vx * c - vy * s) * dt
        self.pose_y += (vx * s + vy * c) * dt
        self.pose_yaw += wz * dt

        msg = Odometry()
        msg.header.stamp = now.to_msg()
        msg.header.frame_id = "odom"
        msg.child_frame_id = "base_footprint"
        msg.pose.pose.position.x = self.pose_x
        msg.pose.pose.position.y = self.pose_y
        msg.pose.pose.orientation.z = math.sin(0.5 * self.pose_yaw)
        msg.pose.pose.orientation.w = math.cos(0.5 * self.pose_yaw)
        msg.twist.twist.linear.x = float(vx)
        msg.twist.twist.linear.y = float(vy)
        msg.twist.twist.angular.z = float(wz)
        msg.twist.covariance[0] = 0.02
        msg.twist.covariance[7] = 0.04
        msg.twist.covariance[35] = 0.03
        self.odom_pub.publish(msg)


def main(args=None) -> None:
    rclpy.init(args=args)
    node = WheelPIDNode()
    try:
        rclpy.spin(node)
    finally:
        node.destroy_node()
        rclpy.shutdown()
