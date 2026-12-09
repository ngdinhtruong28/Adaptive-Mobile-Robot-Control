"""AI 1: Residual dynamics predictor for MPC (direct Python API + optional 20 Hz ROS 2 node)."""

from pathlib import Path
from typing import Optional, Sequence, Tuple
import numpy as np
import torch

from robot_ai.kinematics import RESIDUAL_FEATURE_NAMES, build_residual_features
from robot_ai.models import ResidualMLP, load_bundle
from robot_ai.safety_guard import SafetyGuard


def _default_weights_dir() -> Path:
    try:
        from ament_index_python.packages import get_package_share_directory
        return Path(get_package_share_directory("robot_ai")) / "weights"
    except Exception:
        return Path(__file__).resolve().parent.parent / "weights"


class ResidualPredictor:
    """Fast CPU residual velocity predictor with OOD fallback and output clipping."""

    def __init__(self, weights_dir: Optional[Path] = None) -> None:
        torch.set_num_threads(1)
        wdir = Path(weights_dir) if weights_dir else _default_weights_dir()
        weights_path = wdir / "residual_mlp.pt"
        meta_path = wdir / "residual_meta.json"

        self.ready = False
        self.model: Optional[ResidualMLP] = None
        self.guard: Optional[SafetyGuard] = None

        if weights_path.is_file() and meta_path.is_file():
            import json
            with open(meta_path, "r", encoding="utf-8") as f:
                raw_meta = json.load(f)
            in_dim = len(raw_meta.get("feature_names", RESIDUAL_FEATURE_NAMES))
            hidden_dims = raw_meta.get("hidden_dims", [64, 64])
            self.model, meta = load_bundle(
                ResidualMLP,
                weights_path,
                meta_path,
                in_dim=in_dim,
                hidden_dims=hidden_dims,
            )
            clip_xy = float(meta.get("clip_dv_xy_mps", 0.25))
            clip_w = float(meta.get("clip_domega_radps", 0.50))
            self.guard = SafetyGuard(
                mean=meta["mean"],
                std=meta["std"],
                clip_bounds=[clip_xy, clip_xy, clip_w],
                ood_zscore_max=float(meta.get("ood_zscore_max", 4.5)),
            )
            self.ready = True

    def predict(
        self,
        v_t: Sequence[float],
        v_t1: Sequence[float],
        u_t: Sequence[float],
        u_t1: Sequence[float],
        effort: Sequence[float],
        imu_acc_gyro: Sequence[float],
    ) -> Tuple[np.ndarray, bool]:
        """Return (delta_v [dvx, dvy, dw], is_active). Returns zeros if OOD or unloaded."""
        if not self.ready or self.model is None or self.guard is None:
            return np.zeros(3, dtype=np.float32), False

        feat = build_residual_features(v_t, v_t1, u_t, u_t1, effort, imu_acc_gyro)
        z, valid = self.guard.normalize(feat)
        if not valid:
            return np.zeros(3, dtype=np.float32), False

        with torch.inference_mode():
            inp = torch.from_numpy(z).unsqueeze(0)
            out = self.model(inp).squeeze(0).numpy()
        return self.guard.clip_output(out), True


def main(args=None) -> None:
    """Optional standalone 20 Hz ROS 2 publisher node on /ai/residual_vel."""
    import rclpy
    from rclpy.node import Node
    from geometry_msgs.msg import Twist, TwistStamped
    from nav_msgs.msg import Odometry
    from sensor_msgs.msg import Imu
    from std_msgs.msg import Float64MultiArray

    class ResidualNode(Node):
        def __init__(self) -> None:
            super().__init__("residual_node")
            self.declare_parameter("rate_hz", 20.0)
            self.declare_parameter("residual_topic", "/ai/residual_vel")

            self.predictor = ResidualPredictor()
            if not self.predictor.ready:
                self.get_logger().warn("Residual weights not found; publishing zero residual.")

            self.v_curr = np.zeros(3, dtype=np.float32)
            self.v_prev = np.zeros(3, dtype=np.float32)
            self.u_curr = np.zeros(3, dtype=np.float32)
            self.u_prev = np.zeros(3, dtype=np.float32)
            self.effort = np.zeros(4, dtype=np.float32)
            self.imu = np.zeros(3, dtype=np.float32)

            self.create_subscription(Odometry, "/odometry/filtered", self._on_odom, 10)
            self.create_subscription(Twist, "/cmd_vel", self._on_cmd, 10)
            self.create_subscription(Float64MultiArray, "/wheel_effort_controller/commands", self._on_effort, 10)
            self.create_subscription(Imu, "/imu/data", self._on_imu, 10)

            topic = self.get_parameter("residual_topic").get_parameter_value().string_value
            self.pub = self.create_publisher(TwistStamped, topic, 10)
            rate = self.get_parameter("rate_hz").get_parameter_value().double_value
            self.create_timer(1.0 / rate, self._step)

        def _on_odom(self, msg: Odometry) -> None:
            t = msg.twist.twist
            self.v_curr = np.array([t.linear.x, t.linear.y, t.angular.z], dtype=np.float32)

        def _on_cmd(self, msg: Twist) -> None:
            self.u_curr = np.array([msg.linear.x, msg.linear.y, msg.angular.z], dtype=np.float32)

        def _on_effort(self, msg: Float64MultiArray) -> None:
            if len(msg.data) >= 4:
                self.effort = np.asarray(msg.data[:4], dtype=np.float32)

        def _on_imu(self, msg: Imu) -> None:
            self.imu = np.array(
                [msg.linear_acceleration.x, msg.linear_acceleration.y, msg.angular_velocity.z],
                dtype=np.float32,
            )

        def _step(self) -> None:
            dv, _ = self.predictor.predict(
                self.v_curr, self.v_prev, self.u_curr, self.u_prev, self.effort, self.imu
            )
            self.v_prev = self.v_curr.copy()
            self.u_prev = self.u_curr.copy()

            out = TwistStamped()
            out.header.stamp = self.get_clock().now().to_msg()
            out.header.frame_id = "base_link"
            out.twist.linear.x = float(dv[0])
            out.twist.linear.y = float(dv[1])
            out.twist.angular.z = float(dv[2])
            self.pub.publish(out)

    rclpy.init(args=args)
    node = ResidualNode()
    try:
        rclpy.spin(node)
    finally:
        node.destroy_node()
        rclpy.shutdown()
