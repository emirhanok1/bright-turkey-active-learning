"""Building label from footprint summaries (ROADMAP section 5; candidates chosen in P1)."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

METHODS = ("mean", "majority", "weighted")


def inverse_frequency_weights(pixel_counts) -> tuple[float, float, float]:
    """Vote weights for 'weighted': inverse of each damage class's pixel frequency, normalised to sum 1."""
    counts = np.asarray(pixel_counts, dtype=float)
    if counts.shape != (3,) or np.any(counts <= 0):
        raise ValueError("need three positive pixel counts")
    inv = counts.sum() / counts
    return tuple(float(x) for x in inv / inv.sum())


@dataclass(frozen=True)
class Aggregator:
    """mean: argmax of mean probabilities (default). majority: most pixel votes. weighted: votes x class weight.

    Vote ties go to the class with the higher mean probability; exact ties to the lower class code.
    """
    method: str = "mean"
    class_weights: tuple[float, float, float] | None = None

    def __post_init__(self):
        if self.method not in METHODS:
            raise ValueError(f"method must be one of {METHODS}, got {self.method!r}")
        if (self.method == "weighted") != (self.class_weights is not None):
            raise ValueError("class_weights is required for 'weighted' and only allowed there")

    def labels(self, mean: np.ndarray, votes: np.ndarray) -> np.ndarray:
        """mean, votes: (N, 3). Returns damage labels 1..3."""
        mean, votes = np.atleast_2d(mean).astype(float), np.atleast_2d(votes).astype(float)
        if self.method == "mean":
            return mean.argmax(axis=1) + 1
        score = votes * np.asarray(self.class_weights) if self.method == "weighted" else votes
        tied = score == score.max(axis=1, keepdims=True)
        return np.where(tied, mean, -np.inf).argmax(axis=1) + 1
