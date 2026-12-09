#!/usr/bin/env python3
"""Evaluate threshold baseline & train AI 2 (SlipDetectorNet 1D-CNN)."""

import argparse
import json
from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

from common import (
    REPO_ROOT,
    binary_metrics,
    detection_latency_ms,
    fit_zscore,
    load_contract,
    set_seed,
)
from robot_ai.kinematics import SLIP_STEP_FEATURE_NAMES
from robot_ai.models import SlipDetectorNet, save_bundle


def _tune_threshold(y_true: np.ndarray, scores: np.ndarray, grid: np.ndarray) -> float:
    best_th, best_f1 = float(grid[0]), -1.0
    for th in grid:
        m = binary_metrics(y_true, scores >= th)
        if m["f1"] > best_f1:
            best_f1 = m["f1"]
            best_th = float(th)
    return best_th


def main() -> None:
    parser = argparse.ArgumentParser(description="Train AI 2 slip detector & compare with threshold baseline.")
    parser.add_argument("--data", type=Path, default=REPO_ROOT / "data" / "processed" / "slip_dataset.npz")
    args = parser.parse_args()

    contract = load_contract()
    tcfg = contract["training"]
    scfg = contract["ai_slip"]
    dt_ms = 1000.0 / float(contract["rates_hz"]["ai_slip"])
    set_seed(int(tcfg["seed"]))

    ds = np.load(args.data)
    X, y, split, run_id = ds["X"], ds["y"], ds["split"], ds["run_id"]
    base_score = ds["baseline_score"]
    tr, va, te = split == "train", split == "val", split == "test"
    if not (tr.any() and va.any() and te.any()):
        raise ValueError("Dataset must contain non-empty train, val, and test splits.")

    # 1) Non-AI threshold baseline on ||v_ekf - v_enc||
    base_th = _tune_threshold(y[va], base_score[va], np.linspace(0.02, 0.40, 40))
    base_pred_te = (base_score[te] >= base_th).astype(np.int64)
    base_m = binary_metrics(y[te], base_pred_te)
    base_m["latency_ms"] = detection_latency_ms(y[te], base_pred_te, run_id[te], dt_ms=dt_ms)
    base_m["threshold"] = base_th
    print("Baseline threshold test:", base_m)

    # 2) Train 1D-CNN slip detector
    mean, std = fit_zscore(X[tr])
    Xn = (X - mean) / std

    pos = max(int(np.sum(y[tr] == 1)), 1)
    neg = max(int(np.sum(y[tr] == 0)), 1)
    pos_weight = torch.tensor([neg / pos], dtype=torch.float32)

    train_loader = DataLoader(
        TensorDataset(torch.from_numpy(Xn[tr]), torch.from_numpy(y[tr].astype(np.float32))),
        batch_size=int(tcfg["batch_size"]),
        shuffle=True,
    )

    hidden_ch = int(scfg["hidden_channels"])
    model = SlipDetectorNet(in_channels=X.shape[2], hidden_channels=hidden_ch)
    opt = torch.optim.Adam(model.parameters(), lr=float(tcfg["lr"]), weight_decay=1e-4)
    loss_fn = nn.BCEWithLogitsLoss(pos_weight=pos_weight)

    best_val, best_state, wait = float("inf"), None, 0
    tr_hist, va_hist = [], []
    x_va_t = torch.from_numpy(Xn[va])
    y_va_t = torch.from_numpy(y[va].astype(np.float32))

    for epoch in range(int(tcfg["epochs"])):
        model.train()
        total, n_samp = 0.0, 0
        for bx, by in train_loader:
            opt.zero_grad()
            loss = loss_fn(model(bx), by)
            loss.backward()
            opt.step()
            total += float(loss.item()) * len(bx)
            n_samp += len(bx)

        model.eval()
        with torch.inference_mode():
            val_loss = float(loss_fn(model(x_va_t), y_va_t).item())
        tr_hist.append(total / max(n_samp, 1))
        va_hist.append(val_loss)

        if val_loss < best_val:
            best_val = val_loss
            best_state = {k: v.clone() for k, v in model.state_dict().items()}
            wait = 0
        else:
            wait += 1
            if wait >= int(tcfg["patience"]):
                print(f"Early stopping at epoch {epoch + 1}")
                break

    if best_state is not None:
        model.load_state_dict(best_state)
    model.eval()

    with torch.inference_mode():
        prob_va = torch.sigmoid(model(x_va_t)).numpy()
        prob_te = torch.sigmoid(model(torch.from_numpy(Xn[te]))).numpy()

    prob_th = _tune_threshold(y[va], prob_va, np.linspace(0.2, 0.8, 31))
    ai_pred_te = (prob_te >= prob_th).astype(np.int64)
    ai_m = binary_metrics(y[te], ai_pred_te)
    ai_m["latency_ms"] = detection_latency_ms(y[te], ai_pred_te, run_id[te], dt_ms=dt_ms)
    ai_m["threshold"] = prob_th
    print("AI 2 (1D-CNN) test:", ai_m)

    meta = {
        "feature_names": SLIP_STEP_FEATURE_NAMES,
        "mean": mean.tolist(),
        "std": std.tolist(),
        "window_size": int(X.shape[1]),
        "hidden_channels": hidden_ch,
        "prob_threshold": prob_th,
        "test_metrics": ai_m,
        "baseline_metrics": base_m,
        "seed": int(tcfg["seed"]),
    }

    for base in [REPO_ROOT / "weights", REPO_ROOT / "ros2_ws" / "src" / "robot_ai" / "weights"]:
        save_bundle(model, meta, base / "slip_detector.pt", base / "slip_meta.json")

    tbl_dir = REPO_ROOT / "results" / "tables"
    tbl_dir.mkdir(parents=True, exist_ok=True)
    with open(tbl_dir / "slip_eval_summary.json", "w", encoding="utf-8") as f:
        json.dump({"baseline": base_m, "ai_1d_cnn": ai_m}, f, indent=2)

    fig_dir = REPO_ROOT / "results" / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)
    plt.figure(figsize=(6, 4))
    plt.plot(tr_hist, label="Train BCE")
    plt.plot(va_hist, label="Val BCE")
    plt.xlabel("Epoch")
    plt.ylabel("Loss")
    plt.title("AI 2 Slip Detector Learning Curve")
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(fig_dir / "slip_learning_curve.png", dpi=150)
    plt.close()


if __name__ == "__main__":
    main()
