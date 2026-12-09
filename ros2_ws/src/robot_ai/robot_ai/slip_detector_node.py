"""AI 2: Real-time wheel slip detector ROS 2 node running at 50 Hz."""

from collections import deque
import json
from pathlib import Path
from typing import Optional
import numpy as np
import torch

from robot_ai.kinematics import (
    SLIP_STEP_FEATURE_NAMES,
    build_slip_step_features,
    extract_wheel_velocities,
    wheel_speeds_to_body_twist,
)
from robot_ai.models import SlipDetectorNet, load_bundle


def _default_weights_dir() -> Path:
    try:
        from ament_index_python.packages import get_package_share_directory
        return Path(get_package_share_directory("robot_ai")) / "weights"
    except Exception:
        return Path(__file__).resolve().parent.parent / "weights"


class SlipInferenceEngine:
    """Sliding-window 1D-CNN inference with Z-score scaling and debounce."""

    def __init__(self, weights_dir: Optional[Path] = None, debounce_steps: int = 2) -> None:
        torch.set_num_threads(1)
        wdir = Path(weights_dir) if weights_dir else _default_weights_dir()
        weights_path = wdir / "slip_detector.pt"
        meta_path = wdir / "slip_meta.json"

        self.ready = False
        self.window_size = 8
        self.prob_threshold = 0.5
        self.debounce_steps = max(1, int(debounce_steps))
        self._streak = 0
        self._is_slip = False
        self.model: Optional[SlipDetectorNet] = None
        self.mean = np.zeros(len(SLIP_STEP_FEATURE_NAMES), dtype=np.float32)
        self.std = np.ones(len(SLIP_STEP_FEATURE_NAMES), dtype=np.float32)

        if weights_path.is_file() and meta_path.is_file():
            with open(meta_path, "r", encoding="utf-8") as f:
                raw = json.load(f)
            in_ch = len(raw.get("feature_names", SLIP_STEP_FEATURE_NAMES))
            hidden_ch = int(raw.get("hidden_channels", 32))
            self.model, meta = load_bundle(
                SlipDetectorNet,
                weights_path,
                meta_path,
                in_channels=in_ch,
                hidden_channels=hidden_ch,
            )
            self.window_size = int(meta.get("window_size", 8))
            self.prob_threshold = float(meta.get("prob_threshold", 0.5))
            self.mean = np.asarray(meta["mean"], dtype=np.float32)
            self.std = np.maximum(np.asarray(meta["std"], dtype=np.float32), 1e-6)
            self.ready = True

        self.buffer: deque = deque(maxlen=self.window_size)

    def push_and_predict(self, step_feat: np.ndarray) -> tuple[float, bool]:
        """Push one 50 Hz feature vector and return (slip_prob, debounced_is_slip)."""
        self.buffer.append(step_feat)
        if not self.ready or self.model is None or len(self.buffer) < self.window_size:
            return 0.0, False

        win = np.stack(self.buffer, axis=0)
        if not np.isfinite(win).all():
            return 0.0, self._is_slip
        win_norm = (win - self.mean) / self.std

        with torch.inference_mode():
            inp = torch.from_numpy(win_norm).unsqueeze(0)
            prob = float(torch.sigmoid(self.model(inp)).item())

        if prob >= self.prob_threshold:
            self._streak = min(self._streak + 1, self.debounce_steps)
            if self._streak >= self.debounce_steps:
                self._is_slip = True
        else:
            self._streak = 0
            self._is_slip = False
        return prob, self._is_slip


def main(args=None) -> None:
    """Launch slip_detector_node at 50 Hz publishing /ai/slip_state [prob, is_slip]."""
    import rclpy
    from rclpy.node import Node
    from nav_msgs.msg import Odometry
    from sensor_msgs.msg import Imu, JointState
    from std_msgs.msg import Float32MultiArray, Float64MultiArray

    class SlipDetectorNode(Node):
        def __init__(self) -> None:
            super().__init__("slip_detector_node")
            self.declare_parameter("rate_hz", 50.0)
            self.declare_parameter("debounce_steps", 2)
            self.declare_parameter("drive_type", "mecanum")
            self.declare_parameter("wheel_radius_m", 0.075)
            self.declare_parameter("half_wheelbase_lx_m", 0.20)
            self.declare_parameter("half_track_ly_m", 0.20)
            self.declare_parameter("odom_topic", "/odometry/filtered")
            self.declare_parameter("imu_topic", "/imu/data")
            self.declare_parameter("joint_states_topic", "/joint_states")
            self.declare_parameter("wheel_effort_topic", "/wheel_effort_controller/commands")
            self.declare_parameter("slip_topic", "/ai/slip_state")

            debounce = self.get_parameter("debounce_steps").get_parameter_value().integer_value
            self.engine = SlipInferenceEngine(debounce_steps=debounce)
            if not self.engine.ready:
                self.get_logger().warn("Slip detector weights not found; outputting prob=0.0.")

            self.drive_type = self.get_parameter("drive_type").get_parameter_value().string_value
            self.radius = self.get_parameter("wheel_radius_m").get_parameter_value().double_value
            self.lx = self.get_parameter("half_wheelbase_lx_m").get_parameter_value().double_value
            self.ly = self.get_parameter("half_track_ly_m").get_parameter_value().double_value

            self.v_ekf = np.zeros(3, dtype=np.float32)
            self.wheel_vel = np.zeros(4, dtype=np.float32)
            self.effort = np.zeros(4, dtype=np.float32)
            self.imu = np.zeros(3, dtype=np.float32)

            self.create_subscription(
                Odometry, self.get_parameter("odom_topic").get_parameter_value().string_value, self._on_odom, 10
            )
            self.create_subscription(
                Imu, self.get_parameter("imu_topic").get_parameter_value().string_value, self._on_imu, 10
            )
            self.create_subscription(
                JointState,
                self.get_parameter("joint_states_topic").get_parameter_value().string_value,
                self._on_joints,
                10,
            )
            self.create_subscription(
                Float64MultiArray,
                self.get_parameter("wheel_effort_topic").get_parameter_value().string_value,
                self._on_effort,
                10,
            )

            slip_topic = self.get_parameter("slip_topic").get_parameter_value().string_value
            self.pub = self.create_publisher(Float32MultiArray, slip_topic, 10)
            rate = self.get_parameter("rate_hz").get_parameter_value().double_value
            self.create_timer(1.0 / rate, self._step)

        def _on_odom(self, msg: Odometry) -> None:
            t = msg.twist.twist
            self.v_ekf = np.array([t.linear.x, t.linear.y, t.angular.z], dtype=np.float32)

        def _on_imu(self, msg: Imu) -> None:
            self.imu = np.array(
                [msg.linear_acceleration.x, msg.linear_acceleration.y, msg.angular_velocity.z],
                dtype=np.float32,
            )

        def _on_joints(self, msg: JointState) -> None:
            self.wheel_vel = extract_wheel_velocities(msg.name, msg.velocity)

        def _on_effort(self, msg: Float64MultiArray) -> None:
            if len(msg.data) >= 4:
                self.effort = np.asarray(msg.data[:4], dtype=np.float32)

        def _step(self) -> None:
            v_enc = wheel_speeds_to_body_twist(
                self.wheel_vel,
                radius=self.radius,
                lx=self.lx,
                ly=self.ly,
                drive_type=self.drive_type,
            )
            feat = build_slip_step_features(self.v_ekf, v_enc, self.wheel_vel, self.effort, self.imu)
            prob, is_slip = self.engine.push_and_predict(feat)

            msg = Float32MultiArray()
            msg.data = [float(prob), 1.0 if is_slip else 0.0]
            self.pub.publish(msg)

    rclpy.init(args=args)
    node = SlipDetectorNode()
    try:
        rclpy.spin(node)
    finally:
        node.destroy_node()
        rclpy.shutdown()
