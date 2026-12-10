#!/usr/bin/env python3
"""Record a rosbag2 episode with experiment metadata for AI training or evaluation."""

import argparse
import json
import shutil
import signal
import subprocess
import sys
import time
from pathlib import Path
from typing import Optional

from common import REPO_ROOT, load_contract


def record_run(
    run_id: str,
    split: str,
    scenario: str = "custom",
    extra_mass_kg: float = 0.0,
    surface: str = "dry",
    controller: str = "pid",
    trajectory: str = "figure8",
    seed: int = 42,
    duration_s: Optional[float] = None,
    with_excitation: bool = False,
    out_dir: Path = REPO_ROOT / "data" / "raw_bags",
) -> Path:
    """Record one rosbag2 run with metadata.json, optionally driving cmd_vel excitation."""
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

    run_dir = out_dir / run_id
    bag_path = run_dir / "bag"
    if bag_path.exists():
        shutil.rmtree(bag_path)
    run_dir.mkdir(parents=True, exist_ok=True)

    meta = {
        "run_id": run_id,
        "split": split,
        "scenario": scenario,
        "extra_mass_kg": float(extra_mass_kg),
        "surface": surface,
        "controller": controller,
        "trajectory": trajectory,
        "duration_s": duration_s,
        "seed": int(seed),
        "topics": record_topics,
    }
    with open(run_dir / "metadata.json", "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2)

    bag_cmd = ["ros2", "bag", "record", "-o", str(bag_path), *record_topics]
    print(f"[{run_id}] Recording -> {bag_path}")
    bag_proc = subprocess.Popen(bag_cmd)

    exc_proc = None
    if with_excitation:
        exc_dur = float(duration_s) if duration_s and duration_s > 0 else 45.0
        exc_script = Path(__file__).resolve().parent / "01a_cmd_vel_excitator.py"
        exc_cmd = [
            sys.executable,
            str(exc_script),
            "--pattern",
            trajectory,
            "--duration-s",
            str(exc_dur),
            "--seed",
            str(seed),
        ]
        time.sleep(1.0)  # Let rosbag2 finish subscribing before motion starts
        exc_proc = subprocess.Popen(exc_cmd)

    try:
        if duration_s and duration_s > 0:
            time.sleep(float(duration_s) + (1.0 if with_excitation else 0.0))
            bag_proc.send_signal(signal.SIGINT)
            bag_proc.wait(timeout=10)
        else:
            print("Press Ctrl+C to stop recording.")
            bag_proc.wait()
    except KeyboardInterrupt:
        bag_proc.send_signal(signal.SIGINT)
        bag_proc.wait(timeout=10)
    finally:
        if exc_proc is not None and exc_proc.poll() is None:
            exc_proc.send_signal(signal.SIGINT)
            exc_proc.wait(timeout=5)
        if bag_proc.poll() is None:
            bag_proc.terminate()
            bag_proc.wait(timeout=5)

    print(f"[{run_id}] Saved bag and metadata to {run_dir}")
    return run_dir


def main() -> None:
    parser = argparse.ArgumentParser(description="Record rosbag2 run with metadata sidecar.")
    parser.add_argument("--run-id", required=True, help="Unique run name, e.g. train_m0_dry_fig8_01")
    parser.add_argument("--split", choices=["train", "val", "test"], required=True)
    parser.add_argument("--scenario", default="custom", help="S1..S5 or custom")
    parser.add_argument("--extra-mass-kg", type=float, default=0.0)
    parser.add_argument("--surface", default="dry", help="dry | one_side | all_slick")
    parser.add_argument("--controller", default="pid", help="pid | mpc | mpc_ai")
    parser.add_argument("--trajectory", default="figure8")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--duration-s", type=float, default=None, help="Auto-stop after N seconds.")
    parser.add_argument(
        "--with-excitation",
        action="store_true",
        help="Also publish cmd_vel excitation trajectory using 01a_cmd_vel_excitator.py.",
    )
    parser.add_argument("--out-dir", type=Path, default=REPO_ROOT / "data" / "raw_bags")
    args = parser.parse_args()

    record_run(
        run_id=args.run_id,
        split=args.split,
        scenario=args.scenario,
        extra_mass_kg=args.extra_mass_kg,
        surface=args.surface,
        controller=args.controller,
        trajectory=args.trajectory,
        seed=args.seed,
        duration_s=args.duration_s,
        with_excitation=args.with_excitation,
        out_dir=args.out_dir,
    )


if __name__ == "__main__":
    main()
