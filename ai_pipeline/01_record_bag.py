#!/usr/bin/env python3
"""Record a rosbag2 episode with experiment metadata for AI training or evaluation."""

import argparse
import json
import subprocess
from pathlib import Path

from common import REPO_ROOT, load_contract


def main() -> None:
    parser = argparse.ArgumentParser(description="Record rosbag2 run with metadata sidecar.")
    parser.add_argument("--run-id", required=True, help="Unique run name, e.g. train_m5_dry_01")
    parser.add_argument("--split", choices=["train", "val", "test"], required=True)
    parser.add_argument("--scenario", default="custom", help="S1..S5 or custom")
    parser.add_argument("--extra-mass-kg", type=float, default=0.0)
    parser.add_argument("--surface", default="dry", help="dry | one_side | all_slick")
    parser.add_argument("--controller", default="pid", help="pid | mpc | mpc_ai")
    parser.add_argument("--trajectory", default="figure8")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--out-dir", type=Path, default=REPO_ROOT / "data" / "raw_bags")
    args = parser.parse_args()

    contract = load_contract()
    topics_cfg = contract["topics"]
    record_topics = [
        topics_cfg["odom_ekf"],
        topics_cfg["imu"],
        topics_cfg["joint_states"],
        topics_cfg["wheel_effort_cmd"],
        topics_cfg["cmd_vel_mpc"],
        topics_cfg["ground_truth_odom"],
        topics_cfg["ai_slip_state"],
        topics_cfg["ai_residual_vel"],
    ]

    run_dir = args.out_dir / args.run_id
    run_dir.mkdir(parents=True, exist_ok=True)
    meta = {
        "run_id": args.run_id,
        "split": args.split,
        "scenario": args.scenario,
        "extra_mass_kg": args.extra_mass_kg,
        "surface": args.surface,
        "controller": args.controller,
        "trajectory": args.trajectory,
        "seed": args.seed,
        "topics": record_topics,
    }
    with open(run_dir / "metadata.json", "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2)

    bag_path = run_dir / "bag"
    cmd = ["ros2", "bag", "record", "-o", str(bag_path), *record_topics]
    print("Recording:", " ".join(cmd))
    print("Press Ctrl+C to stop recording.")
    try:
        subprocess.run(cmd, check=False)
    except KeyboardInterrupt:
        print(f"\nSaved bag and metadata to {run_dir}")


if __name__ == "__main__":
    main()
