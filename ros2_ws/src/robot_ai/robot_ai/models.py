"""PyTorch model definitions and portable JSON+state_dict serialization."""

import json
from pathlib import Path
from typing import Any, Dict, Sequence, Tuple, Type

import torch
import torch.nn as nn


class ResidualMLP(nn.Module):
    """Lightweight MLP predicting body-velocity dynamics residual [dvx, dvy, domega]."""

    def __init__(
        self,
        in_dim: int,
        hidden_dims: Sequence[int] = (64, 64),
        out_dim: int = 3,
    ) -> None:
        super().__init__()
        layers = []
        prev = in_dim
        for h in hidden_dims:
            layers.append(nn.Linear(prev, h))
            layers.append(nn.Tanh())
            prev = h
        layers.append(nn.Linear(prev, out_dim))
        self.net = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class SlipDetectorNet(nn.Module):
    """1D-CNN over short sliding windows [B, W, C] returning slip logit [B]."""

    def __init__(
        self,
        in_channels: int,
        hidden_channels: int = 32,
        kernel_size: int = 3,
    ) -> None:
        super().__init__()
        pad = kernel_size // 2
        self.conv = nn.Sequential(
            nn.Conv1d(in_channels, hidden_channels, kernel_size=kernel_size, padding=pad),
            nn.ReLU(),
            nn.Conv1d(hidden_channels, hidden_channels, kernel_size=kernel_size, padding=pad),
            nn.ReLU(),
        )
        self.head = nn.Sequential(
            nn.Linear(hidden_channels * 2, 32),
            nn.ReLU(),
            nn.Linear(32, 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Input x: [B, W, C] -> Conv1d expects [B, C, W]
        h = self.conv(x.transpose(1, 2))
        avg_pool = h.mean(dim=-1)
        max_pool = h.amax(dim=-1)
        feat = torch.cat([avg_pool, max_pool], dim=-1)
        return self.head(feat).squeeze(-1)


def save_bundle(
    model: nn.Module,
    meta: Dict[str, Any],
    weights_path: Path,
    meta_path: Path,
) -> None:
    """Save pure state_dict and JSON metadata for version-safe ROS 2 loading."""
    weights_path.parent.mkdir(parents=True, exist_ok=True)
    meta_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(model.state_dict(), str(weights_path))
    with open(meta_path, "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2)


def load_bundle(
    model_cls: Type[nn.Module],
    weights_path: Path,
    meta_path: Path,
    **model_kwargs: Any,
) -> Tuple[nn.Module, Dict[str, Any]]:
    """Load model state_dict on CPU along with JSON metadata."""
    with open(meta_path, "r", encoding="utf-8") as f:
        meta = json.load(f)
    model = model_cls(**model_kwargs)
    state = torch.load(str(weights_path), map_location="cpu")
    model.load_state_dict(state)
    model.eval()
    return model, meta
