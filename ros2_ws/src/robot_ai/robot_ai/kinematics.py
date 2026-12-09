"""Shared kinematics and feature builders for offline training and ROS 2 inference."""

from typing import Sequence
import numpy as np


RESIDUAL_FEATURE_NAMES = [
    "vx_t", "vy_t", "w_t",
    "vx_t1", "vy_t1", "w_t1",
    "vx_cmd_t", "vy_cmd_t", "w_cmd_t",
    "vx_cmd_t1", "vy_cmd_t1", "w_cmd_t1",
    "err_vx", "err_vy", "err_w",
    "tau_fl", "tau_fr", "tau_rl", "tau_rr",
    "imu_ax", "imu_ay", "imu_wz",
]

SLIP_STEP_FEATURE_NAMES = [
    "dv_ekf_enc_x", "dv_ekf_enc_y", "dw_ekf_enc",
    "w_fl", "w_fr", "w_rl", "w_rr",
    "tau_fl", "tau_fr", "tau_rl", "tau_rr",
    "imu_ax", "imu_ay", "imu_wz",
]


def extract_wheel_velocities(
    names: Sequence[str],
    velocities: Sequence[float],
    expected_names: Sequence[str] = (
        "front_left_wheel_joint",
        "front_right_wheel_joint",
        "rear_left_wheel_joint",
        "rear_right_wheel_joint",
    ),
) -> np.ndarray:
    """Reorder JointState velocities to [FL, FR, RL, RR], falling back to first 4 entries."""
    if len(velocities) < 4:
        return np.zeros(4, dtype=np.float32)
    if names and all(n in names for n in expected_names):
        idx = {name: i for i, name in enumerate(names)}
        return np.array([velocities[idx[n]] for n in expected_names], dtype=np.float32)
    return np.asarray(velocities[:4], dtype=np.float32)


def wheel_speeds_to_body_twist(
    wheel_vel: Sequence[float],
    radius: float = 0.075,
    lx: float = 0.20,
    ly: float = 0.20,
    drive_type: str = "mecanum",
) -> np.ndarray:
    """Compute body twist [vx, vy, omega] from wheel angular velocities [FL, FR, RL, RR]."""
    w = np.asarray(wheel_vel, dtype=np.float32)
    if drive_type == "mecanum":
        w_fl, w_fr, w_rl, w_rr = w[0], w[1], w[2], w[3]
        vx = (radius / 4.0) * (w_fl + w_fr + w_rl + w_rr)
        vy = (radius / 4.0) * (-w_fl + w_fr + w_rl - w_rr)
        omega = (radius / (4.0 * (lx + ly))) * (-w_fl + w_fr - w_rl + w_rr)
        return np.array([vx, vy, omega], dtype=np.float32)
    if drive_type == "diff":
        w_left = 0.5 * (w[0] + w[2]) if w.size >= 4 else w[0]
        w_right = 0.5 * (w[1] + w[3]) if w.size >= 4 else w[1]
        vx = 0.5 * radius * (w_left + w_right)
        omega = (radius / (2.0 * ly)) * (w_right - w_left)
        return np.array([vx, 0.0, omega], dtype=np.float32)
    raise ValueError(f"Unsupported drive_type: {drive_type}")


def nominal_next_velocity(
    v_curr: np.ndarray,
    u_cmd: np.ndarray,
    dt: float,
    tau: float = 0.15,
) -> np.ndarray:
    """First-order nominal body velocity step used as physics baseline for AI 1."""
    alpha = float(np.clip(dt / max(tau, dt), 0.0, 1.0))
    return (1.0 - alpha) * v_curr + alpha * u_cmd


def build_residual_features(
    v_t: Sequence[float],
    v_t1: Sequence[float],
    u_t: Sequence[float],
    u_t1: Sequence[float],
    effort: Sequence[float],
    imu_acc_gyro: Sequence[float],
) -> np.ndarray:
    """Build 22-dim input vector for AI 1 residual dynamics MLP."""
    vt = np.asarray(v_t, dtype=np.float32)
    vt1 = np.asarray(v_t1, dtype=np.float32)
    ut = np.asarray(u_t, dtype=np.float32)
    ut1 = np.asarray(u_t1, dtype=np.float32)
    eff = np.asarray(effort, dtype=np.float32)
    imu = np.asarray(imu_acc_gyro, dtype=np.float32)
    err = ut - vt
    return np.concatenate([vt, vt1, ut, ut1, err, eff, imu]).astype(np.float32)


def build_slip_step_features(
    v_ekf: Sequence[float],
    v_enc: Sequence[float],
    wheel_vel: Sequence[float],
    effort: Sequence[float],
    imu_acc_gyro: Sequence[float],
) -> np.ndarray:
    """Build 14-dim single-timestep feature vector for AI 2 slip detector."""
    dv = np.asarray(v_ekf, dtype=np.float32) - np.asarray(v_enc, dtype=np.float32)
    wv = np.asarray(wheel_vel, dtype=np.float32)
    eff = np.asarray(effort, dtype=np.float32)
    imu = np.asarray(imu_acc_gyro, dtype=np.float32)
    return np.concatenate([dv, wv, eff, imu]).astype(np.float32)
