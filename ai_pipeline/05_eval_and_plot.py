#!/usr/bin/env python3
"""Evaluate closed-loop S1-S5 experiment runs (PID vs MPC vs MPC+AI) and export tables/plots."""

import argparse
import csv
import json
from pathlib import Path
from typing import Dict, List
import matplotlib.pyplot as plt
import numpy as np

from common import REPO_ROOT, load_contract


def _read_eval_bag(bag_dir: Path, topics: Dict[str, str]) -> Dict[str, np.ndarray]:
    """Extract ground truth trajectory, effort, and reference (if recorded) from an eval bag."""
    from rclpy.serialization import deserialize_message
    from rosidl_runtime_py.utilities import get_message
    import rosbag2_py

    reader = rosbag2_py.SequentialReader()
    reader.open(
        rosbag2_py.StorageOptions(uri=str(bag_dir), storage_id="sqlite3"),
        rosbag2_py.ConverterOptions("", ""),
    )
    type_map = {t.name: t.type for t in reader.get_all_topics_and_types()}
    gt_t, gt_xy = [], []
    eff_t, eff_vals = [], []
    wv_t, wv_vals = [], []

    while reader.has_next():
        topic_name, raw_data, t_ns = reader.read_next()
        if topic_name not in type_map:
            continue
        msg = deserialize_message(raw_data, get_message(type_map[topic_name]))
        t_sec = t_ns * 1e-9

        if topic_name == topics["ground_truth_odom"]:
            p = msg.pose.pose.position
            gt_t.append(t_sec)
            gt_xy.append([p.x, p.y])
        elif topic_name == topics["wheel_effort_cmd"] and len(msg.data) >= 4:
            eff_t.append(t_sec)
            eff_vals.append(list(msg.data[:4]))
        elif topic_name == topics["joint_states"] and len(msg.velocity) >= 4:
            wv_t.append(t_sec)
            wv_vals.append(list(msg.velocity[:4]))

    return {
        "gt_t": np.asarray(gt_t, dtype=np.float64),
        "gt_xy": np.asarray(gt_xy, dtype=np.float32),
        "eff_t": np.asarray(eff_t, dtype=np.float64),
        "eff": np.asarray(eff_vals, dtype=np.float32),
        "wv_t": np.asarray(wv_t, dtype=np.float64),
        "wv": np.asarray(wv_vals, dtype=np.float32),
    }


def _compute_metrics(data: Dict[str, np.ndarray], ref: np.ndarray) -> Dict[str, float]:
    """Compute RMS tracking error, max tracking error, and mechanical effort energy."""
    gt_t, gt_xy = data["gt_t"], data["gt_xy"]
    if len(gt_xy) == 0 or len(ref) == 0:
        return {"rms_error_m": float("nan"), "max_error_m": float("nan"), "energy_j": float("nan")}

    t_rel = gt_t - gt_t[0]
    if ref.shape[1] >= 3:
        ref_t = ref[:, 0] - ref[0, 0]
        ref_xy_interp = np.stack(
            [np.interp(t_rel, ref_t, ref[:, 1]), np.interp(t_rel, ref_t, ref[:, 2])],
            axis=1,
        )
    else:
        ref_t = np.linspace(0.0, t_rel[-1], len(ref))
        ref_xy_interp = np.stack(
            [np.interp(t_rel, ref_t, ref[:, 0]), np.interp(t_rel, ref_t, ref[:, 1])],
            axis=1,
        )
    err = np.linalg.norm(gt_xy - ref_xy_interp, axis=1)

    energy = 0.0
    if len(data["eff_t"]) > 1 and len(data["wv_t"]) > 1:
        t_grid = data["eff_t"]
        wv_interp = np.stack(
            [np.interp(t_grid, data["wv_t"], data["wv"][:, i]) for i in range(4)],
            axis=1,
        )
        power = np.sum(np.abs(data["eff"] * wv_interp), axis=1)
        energy = float(np.trapz(power, t_grid))

    return {
        "rms_error_m": float(np.sqrt(np.mean(err ** 2))),
        "max_error_m": float(np.max(err)),
        "energy_j": energy,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate S1-S5 closed-loop bags.")
    parser.add_argument("--raw-dir", type=Path, default=REPO_ROOT / "data" / "raw_bags")
    parser.add_argument("--ref-npy", type=Path, required=True, help="Reference trajectory [N, 2] matching eval runs")
    args = parser.parse_args()

    contract = load_contract()
    ref_xy = np.load(args.ref_npy)
    ref_plot_xy = ref_xy[:, 1:3] if ref_xy.shape[1] >= 3 else ref_xy[:, :2]
    rows: List[Dict[str, str]] = []

    fig_dir = REPO_ROOT / "results" / "figures"
    tbl_dir = REPO_ROOT / "results" / "tables"
    fig_dir.mkdir(parents=True, exist_ok=True)
    tbl_dir.mkdir(parents=True, exist_ok=True)

    by_scenario: Dict[str, Dict[str, np.ndarray]] = {}
    for rdir in sorted(args.raw_dir.iterdir()):
        meta_file = rdir / "metadata.json"
        if not rdir.is_dir() or not meta_file.is_file():
            continue
        with open(meta_file, "r", encoding="utf-8") as f:
            meta = json.load(f)
        if meta.get("split") != "test" or not str(meta.get("scenario", "")).startswith("S"):
            continue

        data = _read_eval_bag(rdir / "bag", contract["topics"])
        metrics = _compute_metrics(data, ref_xy)
        sc = meta["scenario"]
        ctrl = meta["controller"]
        by_scenario.setdefault(sc, {})[ctrl] = data["gt_xy"]

        rows.append({
            "scenario": sc,
            "controller": ctrl,
            "rms_error_m": f"{metrics['rms_error_m']:.4f}",
            "max_error_m": f"{metrics['max_error_m']:.4f}",
            "energy_j": f"{metrics['energy_j']:.2f}",
        })

    out_csv = tbl_dir / "s1_s5_summary.csv"
    with open(out_csv, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=["scenario", "controller", "rms_error_m", "max_error_m", "energy_j"])
        writer.writeheader()
        writer.writerows(rows)
    print(f"Wrote {out_csv} ({len(rows)} rows)")

    for sc, paths in sorted(by_scenario.items()):
        plt.figure(figsize=(6, 5))
        plt.plot(ref_plot_xy[:, 0], ref_plot_xy[:, 1], "k--", label="Reference")
        for ctrl, xy in sorted(paths.items()):
            plt.plot(xy[:, 0], xy[:, 1], label=ctrl.upper())
        plt.axis("equal")
        plt.xlabel("x [m]")
        plt.ylabel("y [m]")
        plt.title(f"Trajectory Tracking — {sc}")
        plt.legend()
        plt.grid(True, alpha=0.3)
        plt.tight_layout()
        plt.savefig(fig_dir / f"traj_{sc}.png", dpi=150)
        plt.close()


if __name__ == "__main__":
    main()
