#!/usr/bin/env python3
"""Train AI 1 (ResidualMLP), evaluate RMSE vs nominal baseline, and export weights."""

import argparse
import time
from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

from common import REPO_ROOT, fit_zscore, load_contract, set_seed
from robot_ai.kinematics import RESIDUAL_FEATURE_NAMES
from robot_ai.models import ResidualMLP, save_bundle


def _rmse(pred: np.ndarray, target: np.ndarray) -> np.ndarray:
    return np.sqrt(np.mean((pred - target) ** 2, axis=0))


def main() -> None:
    parser = argparse.ArgumentParser(description="Train ResidualMLP for MPC compensation.")
    parser.add_argument("--data", type=Path, default=REPO_ROOT / "data" / "processed" / "residual_dataset.npz")
    args = parser.parse_args()

    contract = load_contract()
    tcfg = contract["training"]
    rcfg = contract["ai_residual"]
    set_seed(int(tcfg["seed"]))

    ds = np.load(args.data)
    X, y, split = ds["X"], ds["y"], ds["split"]
    tr, va, te = split == "train", split == "val", split == "test"
    if not (tr.any() and va.any() and te.any()):
        raise ValueError("Dataset must contain non-empty train, val, and test splits.")

    mean, std = fit_zscore(X[tr])
    Xn = (X - mean) / std

    train_loader = DataLoader(
        TensorDataset(torch.from_numpy(Xn[tr]), torch.from_numpy(y[tr])),
        batch_size=int(tcfg["batch_size"]),
        shuffle=True,
    )

    hidden_dims = list(rcfg["hidden_dims"])
    model = ResidualMLP(in_dim=X.shape[1], hidden_dims=hidden_dims, out_dim=3)
    opt = torch.optim.Adam(model.parameters(), lr=float(tcfg["lr"]), weight_decay=1e-5)
    loss_fn = nn.MSELoss()

    best_val, best_state, wait = float("inf"), None, 0
    tr_hist, va_hist = [], []
    x_va_t, y_va_t = torch.from_numpy(Xn[va]), torch.from_numpy(y[va])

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
        tr_loss = total / max(n_samp, 1)
        tr_hist.append(tr_loss)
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
        pred_te = model(torch.from_numpy(Xn[te])).numpy()
    rmse_nom = _rmse(np.zeros_like(y[te]), y[te])
    rmse_ai = _rmse(pred_te, y[te])
    print("Test RMSE nominal [dvx, dvy, dw]:", np.round(rmse_nom, 5))
    print("Test RMSE + AI 1  [dvx, dvy, dw]:", np.round(rmse_ai, 5))

    # Measure CPU single-sample latency
    sample = torch.from_numpy(Xn[te][:1])
    t0 = time.perf_counter()
    with torch.inference_mode():
        for _ in range(500):
            _ = model(sample)
    lat_ms = ((time.perf_counter() - t0) / 500.0) * 1000.0
    print(f"CPU single-sample inference latency: {lat_ms:.3f} ms")

    meta = {
        "feature_names": RESIDUAL_FEATURE_NAMES,
        "mean": mean.tolist(),
        "std": std.tolist(),
        "hidden_dims": hidden_dims,
        "clip_dv_xy_mps": float(rcfg["clip_dv_xy_mps"]),
        "clip_domega_radps": float(rcfg["clip_domega_radps"]),
        "ood_zscore_max": float(rcfg["ood_zscore_max"]),
        "test_rmse_nominal": rmse_nom.tolist(),
        "test_rmse_ai": rmse_ai.tolist(),
        "cpu_latency_ms": lat_ms,
        "seed": int(tcfg["seed"]),
    }

    for base in [REPO_ROOT / "weights", REPO_ROOT / "ros2_ws" / "src" / "robot_ai" / "weights"]:
        save_bundle(model, meta, base / "residual_mlp.pt", base / "residual_meta.json")

    fig_dir = REPO_ROOT / "results" / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)
    plt.figure(figsize=(6, 4))
    plt.plot(tr_hist, label="Train MSE")
    plt.plot(va_hist, label="Val MSE")
    plt.xlabel("Epoch")
    plt.ylabel("MSE")
    plt.title("AI 1 Residual MLP Learning Curve")
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(fig_dir / "residual_learning_curve.png", dpi=150)
    plt.close()


if __name__ == "__main__":
    main()
