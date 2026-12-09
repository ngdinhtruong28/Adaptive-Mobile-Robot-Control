"""Shared configuration, path resolution, seeding, and metrics for ai_pipeline."""

from pathlib import Path
import random
import sys
from typing import Any, Dict, Tuple
import numpy as np
import yaml

REPO_ROOT = Path(__file__).resolve().parent.parent
CONTRACT_PATH = REPO_ROOT / "ai_pipeline" / "configs" / "ai_contract.yaml"
ROBOT_AI_SRC = REPO_ROOT / "ros2_ws" / "src" / "robot_ai"
if str(ROBOT_AI_SRC) not in sys.path:
    sys.path.insert(0, str(ROBOT_AI_SRC))


def load_contract(path: Path = CONTRACT_PATH) -> Dict[str, Any]:
    """Load the shared AI & ROS 2 interface contract."""
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def set_seed(seed: int) -> None:
    """Fix random seeds across Python, NumPy, and PyTorch for reproducibility."""
    random.seed(seed)
    np.random.seed(seed)
    try:
        import torch
        torch.manual_seed(seed)
    except ImportError:
        pass


def fit_zscore(x: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Compute per-feature mean and std on training split only (shape [..., D])."""
    flat = x.reshape(-1, x.shape[-1])
    mean = flat.mean(axis=0).astype(np.float32)
    std = np.maximum(flat.std(axis=0), 1e-6).astype(np.float32)
    return mean, std


def binary_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> Dict[str, float]:
    """Compute precision, recall, F1, and accuracy for binary slip detection."""
    yt = y_true.astype(bool)
    yp = y_pred.astype(bool)
    tp = int(np.sum(yt & yp))
    fp = int(np.sum((~yt) & yp))
    fn = int(np.sum(yt & (~yp)))
    tn = int(np.sum((~yt) & (~yp)))
    precision = tp / max(tp + fp, 1)
    recall = tp / max(tp + fn, 1)
    f1 = (2.0 * precision * recall) / max(precision + recall, 1e-9)
    acc = (tp + tn) / max(len(yt), 1)
    return {
        "precision": float(precision),
        "recall": float(recall),
        "f1": float(f1),
        "accuracy": float(acc),
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "tn": tn,
    }


def detection_latency_ms(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    run_ids: np.ndarray,
    dt_ms: float = 20.0,
) -> float:
    """Compute average onset latency (ms) across true slip events that are detected."""
    latencies = []
    for rid in np.unique(run_ids):
        mask = run_ids == rid
        yt = y_true[mask]
        yp = y_pred[mask]
        n = len(yt)
        i = 0
        while i < n:
            if yt[i] == 1 and (i == 0 or yt[i - 1] == 0):
                j = i
                while j < n and yt[j] == 1:
                    if yp[j] == 1:
                        latencies.append((j - i) * dt_ms)
                        break
                    j += 1
                while i < n and yt[i] == 1:
                    i += 1
            else:
                i += 1
    return float(np.mean(latencies)) if latencies else float("inf")
