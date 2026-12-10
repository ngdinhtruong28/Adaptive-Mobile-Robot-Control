#!/usr/bin/env python3
"""Inspect converted datasets for NaNs, split balance, and slip threshold calibration."""

import argparse
from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np

from common import REPO_ROOT, load_contract


def _inspect_residual(path: Path) -> None:
    ds = np.load(path)
    X, y, split = ds["X"], ds["y"], ds["split"]
    print(f"\n=== Residual Dataset: {path.name} ===")
    print(f"Shape: X={X.shape}, y={y.shape} | Finite X={np.isfinite(X).all()}, y={np.isfinite(y).all()}")
    for sp in ("train", "val", "test"):
        m = split == sp
        n_runs = len(np.unique(ds["run_id"][m])) if m.any() else 0
        print(f"  {sp:5s}: {int(np.sum(m)):6d} samples across {n_runs} runs")
    print(f"  Target y std [dvx, dvy, dw]: {np.round(y.std(axis=0), 5)}")


def _inspect_slip(path: Path, current_thresh: float) -> None:
    ds = np.load(path)
    X, y, split = ds["X"], ds["y"], ds["split"]
    print(f"\n=== Slip Dataset: {path.name} ===")
    print(f"Shape: X={X.shape}, y={y.shape} | Finite X={np.isfinite(X).all()}")
    for sp in ("train", "val", "test"):
        m = split == sp
        pos_pct = (100.0 * float(np.mean(y[m]))) if m.any() else 0.0
        n_runs = len(np.unique(ds["run_id"][m])) if m.any() else 0
        print(f"  {sp:5s}: {int(np.sum(m)):6d} windows ({n_runs} runs) | slip_rate={pos_pct:.1f}%")

    if "gt_enc_diff" not in ds or "surface" not in ds:
        return

    diff = ds["gt_enc_diff"]
    surf = ds["surface"]
    dry_vals = diff[(surf == "dry") & np.isfinite(diff)]
    slick_vals = diff[(surf != "dry") & np.isfinite(diff)]

    if len(dry_vals) > 0:
        p = np.percentile(dry_vals, [50, 90, 95, 99])
        print(f"  Dry ||v_gt - v_enc|| percentiles [50,90,95,99]: {np.round(p, 4)}")
    if len(slick_vals) > 0:
        p = np.percentile(slick_vals, [50, 90, 95, 99])
        print(f"  Slick ||v_gt - v_enc|| percentiles [50,90,95,99]: {np.round(p, 4)}")

    if len(dry_vals) > 0 or len(slick_vals) > 0:
        fig_dir = REPO_ROOT / "results" / "figures"
        fig_dir.mkdir(parents=True, exist_ok=True)
        plt.figure(figsize=(7, 4))
        if len(dry_vals) > 0:
            plt.hist(dry_vals, bins=50, density=True, alpha=0.55, label="Dry surface")
        if len(slick_vals) > 0:
            plt.hist(slick_vals, bins=50, density=True, alpha=0.55, label="Slick / One-side")
        plt.axvline(current_thresh, color="r", linestyle="--", label=f"Current thresh ({current_thresh:.3f} m/s)")
        plt.xlabel("||v_gt - v_enc|| [m/s] (when moving)")
        plt.ylabel("Density")
        plt.title("Slip Labeling Threshold Calibration")
        plt.legend()
        plt.grid(True, alpha=0.3)
        plt.tight_layout()
        out_fig = fig_dir / "slip_threshold_calibration.png"
        plt.savefig(out_fig, dpi=150)
        plt.close()
        print(f"  Saved calibration plot -> {out_fig}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Inspect processed datasets and calibrate slip threshold.")
    parser.add_argument("--data-dir", type=Path, default=REPO_ROOT / "data" / "processed")
    args = parser.parse_args()

    contract = load_contract()
    res_path = args.data_dir / "residual_dataset.npz"
    slip_path = args.data_dir / "slip_dataset.npz"

    if res_path.is_file():
        _inspect_residual(res_path)
    else:
        print(f"Missing {res_path}")

    if slip_path.is_file():
        _inspect_slip(slip_path, float(contract["ai_slip"]["slip_vel_diff_thresh"]))
    else:
        print(f"Missing {slip_path}")


if __name__ == "__main__":
    main()
