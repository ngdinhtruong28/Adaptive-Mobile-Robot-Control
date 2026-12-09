"""Normalization, out-of-distribution guard, and output clipping for safe AI compensation."""

from typing import Sequence, Tuple
import numpy as np


class SafetyGuard:
    """Applies Z-score scaling, OOD rejection, and symmetric output clipping."""

    def __init__(
        self,
        mean: Sequence[float],
        std: Sequence[float],
        clip_bounds: Sequence[float],
        ood_zscore_max: float = 4.5,
    ) -> None:
        self.mean = np.asarray(mean, dtype=np.float32)
        self.std = np.maximum(np.asarray(std, dtype=np.float32), 1e-6)
        self.clip_bounds = np.asarray(clip_bounds, dtype=np.float32)
        self.ood_zscore_max = float(ood_zscore_max)

    def normalize(self, x: np.ndarray) -> Tuple[np.ndarray, bool]:
        """Return (z_score, is_valid). Invalid if NaN/Inf or exceeds OOD bound."""
        x_arr = np.asarray(x, dtype=np.float32)
        if not np.isfinite(x_arr).all():
            return np.zeros_like(x_arr), False
        z = (x_arr - self.mean) / self.std
        if float(np.max(np.abs(z))) > self.ood_zscore_max:
            return z, False
        return z, True

    def clip_output(self, delta: np.ndarray) -> np.ndarray:
        """Clip predicted residual symmetrically to protect closed-loop stability."""
        arr = np.asarray(delta, dtype=np.float32)
        if not np.isfinite(arr).all():
            return np.zeros_like(self.clip_bounds)
        return np.clip(arr, -self.clip_bounds, self.clip_bounds)
