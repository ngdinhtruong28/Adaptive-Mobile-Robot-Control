#!/usr/bin/env python3
"""Parse rosbag2 runs, synchronize to 20 Hz & 50 Hz, label slip, and split by run_id."""

import argparse
import json
from pathlib import Path
from typing import Dict, List, Tuple
import numpy as np

from common import REPO_ROOT, load_contract
from robot_ai.kinematics import (
    build_residual_features,
    build_slip_step_features,
    extract_wheel_velocities,
    nominal_next_velocity,
    wheel_speeds_to_body_twist,
)


def _read_bag_streams(bag_dir: Path, topics: Dict[str, str], wheel_names: List[str]) -> Dict[str, Tuple[np.ndarray, np.ndarray]]:
    """Read required topics from a rosbag2 directory into timestamped NumPy arrays."""
    from rclpy.serialization import deserialize_message
    from rosidl_runtime_py.utilities import get_message
    import rosbag2_py

    reader = rosbag2_py.SequentialReader()
    storage_options = rosbag2_py.StorageOptions(uri=str(bag_dir), storage_id="sqlite3")
    converter_options = rosbag2_py.ConverterOptions("", "")
    reader.open(storage_options, converter_options)

    type_map = {t.name: t.type for t in reader.get_all_topics_and_types()}
    buckets: Dict[str, List[Tuple[float, np.ndarray]]] = {k: [] for k in topics}
    topic_to_key = {v: k for k, v in topics.items()}

    while reader.has_next():
        topic_name, raw_data, t_ns = reader.read_next()
        key = topic_to_key.get(topic_name)
        if key is None or topic_name not in type_map:
            continue
        msg = deserialize_message(raw_data, get_message(type_map[topic_name]))
        t_sec = t_ns * 1e-9

        if key in ("odom_ekf", "ground_truth_odom"):
            tw = msg.twist.twist
            pos = msg.pose.pose.position
            arr = np.array([tw.linear.x, tw.linear.y, tw.angular.z, pos.x, pos.y], dtype=np.float32)
        elif key == "imu":
            arr = np.array(
                [msg.linear_acceleration.x, msg.linear_acceleration.y, msg.angular_velocity.z],
                dtype=np.float32,
            )
        elif key == "joint_states":
            arr = extract_wheel_velocities(msg.name, msg.velocity, wheel_names)
        elif key == "wheel_effort_cmd":
            arr = np.asarray(msg.data[:4], dtype=np.float32) if len(msg.data) >= 4 else np.zeros(4, dtype=np.float32)
        elif key == "cmd_vel_mpc":
            arr = np.array([msg.linear.x, msg.linear.y, msg.angular.z], dtype=np.float32)
        else:
            continue
        buckets[key].append((t_sec, arr))

    streams: Dict[str, Tuple[np.ndarray, np.ndarray]] = {}
    for key, items in buckets.items():
        if items:
            ts = np.array([x[0] for x in items], dtype=np.float64)
            vals = np.stack([x[1] for x in items], axis=0)
            order = np.argsort(ts)
            streams[key] = (ts[order], vals[order])
    return streams


def _resample(streams: Dict[str, Tuple[np.ndarray, np.ndarray]], rate_hz: float) -> Tuple[np.ndarray, Dict[str, np.ndarray]]:
    """Linearly interpolate all streams onto a common uniform time grid."""
    t_start = max(ts[0] for ts, _ in streams.values())
    t_end = min(ts[-1] for ts, _ in streams.values())
    dt = 1.0 / rate_hz
    grid = np.arange(t_start, t_end, dt, dtype=np.float64)
    synced: Dict[str, np.ndarray] = {}
    for key, (ts, vals) in streams.items():
        cols = [np.interp(grid, ts, vals[:, c]) for c in range(vals.shape[1])]
        synced[key] = np.stack(cols, axis=1).astype(np.float32)
    return grid, synced


def process_run(run_dir: Path, contract: dict) -> Tuple[dict, dict]:
    """Convert one recorded run into 20 Hz residual samples and 50 Hz slip windows."""
    with open(run_dir / "metadata.json", "r", encoding="utf-8") as f:
        meta = json.load(f)

    tcfg = contract["topics"]
    req_topics = {
        "odom_ekf": tcfg["odom_ekf"],
        "imu": tcfg["imu"],
        "joint_states": tcfg["joint_states"],
        "wheel_effort_cmd": tcfg["wheel_effort_cmd"],
        "cmd_vel_mpc": tcfg["cmd_vel_mpc"],
        "ground_truth_odom": tcfg["ground_truth_odom"],
    }
    rcfg = contract["robot"]
    streams = _read_bag_streams(run_dir / "bag", req_topics, rcfg["wheel_joint_names"])

    # 1) 20 Hz dataset for AI 1 (Residual MLP)
    _, s20 = _resample(streams, contract["rates_hz"]["ai_residual"])
    dt20 = 1.0 / contract["rates_hz"]["ai_residual"]
    tau_nom = contract["ai_residual"]["nominal_tau_s"]
    v_ekf20 = s20["odom_ekf"][:, :3]
    u20 = s20["cmd_vel_mpc"]
    eff20 = s20["wheel_effort_cmd"]
    imu20 = s20["imu"]
    v_gt20 = s20["ground_truth_odom"][:, :3]

    x_res, y_res = [], []
    for k in range(1, len(v_ekf20) - 1):
        x_res.append(build_residual_features(v_ekf20[k], v_ekf20[k - 1], u20[k], u20[k - 1], eff20[k], imu20[k]))
        v_nom_next = nominal_next_velocity(v_gt20[k], u20[k], dt20, tau=tau_nom)
        y_res.append((v_gt20[k + 1] - v_nom_next).astype(np.float32))

    # 2) 50 Hz dataset for AI 2 (Slip Detector)
    _, s50 = _resample(streams, contract["rates_hz"]["ai_slip"])
    v_ekf50 = s50["odom_ekf"][:, :3]
    v_gt50 = s50["ground_truth_odom"][:, :3]
    u50 = s50["cmd_vel_mpc"]
    wv50 = s50["joint_states"]
    eff50 = s50["wheel_effort_cmd"]
    imu50 = s50["imu"]

    w_size = int(contract["ai_slip"]["window_size"])
    slip_thresh = float(contract["ai_slip"]["slip_vel_diff_thresh"])
    min_cmd = float(contract["ai_slip"]["min_cmd_speed_mps"])

    steps, labels, enc_ekf_diff, gt_enc_diff = [], [], [], []
    for k in range(len(v_ekf50)):
        v_enc = wheel_speeds_to_body_twist(
            wv50[k],
            radius=rcfg["wheel_radius_m"],
            lx=rcfg["half_wheelbase_lx_m"],
            ly=rcfg["half_track_ly_m"],
            drive_type=rcfg["drive_type"],
        )
        steps.append(build_slip_step_features(v_ekf50[k], v_enc, wv50[k], eff50[k], imu50[k]))
        cmd_norm = float(np.linalg.norm(u50[k, :2])) + 0.4 * abs(float(u50[k, 2]))
        gt_err = float(np.linalg.norm(v_gt50[k, :2] - v_enc[:2]))
        is_moving = cmd_norm > min_cmd
        labels.append(1 if (is_moving and gt_err > slip_thresh) else 0)
        enc_ekf_diff.append(float(np.linalg.norm(v_ekf50[k, :2] - v_enc[:2])))
        gt_enc_diff.append(gt_err if is_moving else np.nan)

    steps_arr = np.stack(steps, axis=0)
    x_slip, y_slip, baseline_score, gt_err_out = [], [], [], []
    for k in range(w_size - 1, len(steps_arr)):
        x_slip.append(steps_arr[k - w_size + 1 : k + 1])
        y_slip.append(labels[k])
        baseline_score.append(enc_ekf_diff[k])
        gt_err_out.append(gt_enc_diff[k])

    res_out = {
        "X": np.stack(x_res, axis=0),
        "y": np.stack(y_res, axis=0),
        "split": meta["split"],
        "run_id": meta["run_id"],
        "surface": meta.get("surface", "dry"),
        "extra_mass_kg": float(meta.get("extra_mass_kg", 0.0)),
    }
    slip_out = {
        "X": np.stack(x_slip, axis=0),
        "y": np.asarray(y_slip, dtype=np.int64),
        "baseline_score": np.asarray(baseline_score, dtype=np.float32),
        "gt_enc_diff": np.asarray(gt_err_out, dtype=np.float32),
        "split": meta["split"],
        "run_id": meta["run_id"],
        "surface": meta.get("surface", "dry"),
        "extra_mass_kg": float(meta.get("extra_mass_kg", 0.0)),
    }
    return res_out, slip_out


def main() -> None:
    parser = argparse.ArgumentParser(description="Convert rosbag2 runs to train/val/test .npz datasets.")
    parser.add_argument("--raw-dir", type=Path, default=REPO_ROOT / "data" / "raw_bags")
    parser.add_argument("--out-dir", type=Path, default=REPO_ROOT / "data" / "processed")
    args = parser.parse_args()

    contract = load_contract()
    run_dirs = sorted(p for p in args.raw_dir.iterdir() if p.is_dir() and (p / "metadata.json").is_file())
    if not run_dirs:
        raise FileNotFoundError(f"No recorded runs with metadata.json found in {args.raw_dir}")

    res_parts, slip_parts = [], []
    for rdir in run_dirs:
        print(f"Processing {rdir.name}...")
        r_out, s_out = process_run(rdir, contract)
        res_parts.append(r_out)
        slip_parts.append(s_out)

    args.out_dir.mkdir(parents=True, exist_ok=True)
    for name, parts in [("residual_dataset.npz", res_parts), ("slip_dataset.npz", slip_parts)]:
        x_all = np.concatenate([p["X"] for p in parts], axis=0)
        y_all = np.concatenate([p["y"] for p in parts], axis=0)
        split_all = np.concatenate([np.full(len(p["y"]), p["split"]) for p in parts])
        run_all = np.concatenate([np.full(len(p["y"]), p["run_id"]) for p in parts])
        surf_all = np.concatenate([np.full(len(p["y"]), p["surface"]) for p in parts])
        mass_all = np.concatenate([np.full(len(p["y"]), p["extra_mass_kg"], dtype=np.float32) for p in parts])
        extra = {"surface": surf_all, "extra_mass_kg": mass_all}
        if "baseline_score" in parts[0]:
            extra["baseline_score"] = np.concatenate([p["baseline_score"] for p in parts], axis=0)
        if "gt_enc_diff" in parts[0]:
            extra["gt_enc_diff"] = np.concatenate([p["gt_enc_diff"] for p in parts], axis=0)
        np.savez_compressed(args.out_dir / name, X=x_all, y=y_all, split=split_all, run_id=run_all, **extra)
        print(f"Saved {args.out_dir / name}: X={x_all.shape}, y={y_all.shape}")


if __name__ == "__main__":
    main()
