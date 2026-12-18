"""Layout-free path placeholder for Gaussian state construction."""
from __future__ import annotations
from typing import Any
import numpy as np


class _LogicalPathStub:
    """Minimal path metadata for layout-free covariance/QST workflows."""

    def __init__(self) -> None:
        self.points = np.zeros((1, 2), dtype=np.float64)

    def movex(self, value: float) -> None:
        self.points[:, 0] += float(value)

    def movey(self, value: float) -> None:
        self.points[:, 1] += float(value)

    def append(self, other: Any) -> None:
        points = np.asarray(other.points, dtype=np.float64)
        if points.ndim != 2 or points.shape[1] != 2:
            raise ValueError("Expected path points with shape [N, 2].")
        shifted = points - points[0] + self.points[-1]
        self.points = np.concatenate([self.points, shifted[1:]], axis=0)
