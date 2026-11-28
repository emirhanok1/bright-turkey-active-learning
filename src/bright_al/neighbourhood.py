"""Neighbourhood strata (exploratory; EXPERIMENT_PROTOCOL section 7), adapted from Guo et al. (2026, Table 3).

A building's neighbours are the other labelled buildings whose centroids lie within a radius (inclusive).
"Damaged" means damage level 2 or 3. The strata are checked in the order of STRATA and exclude each other.
"""
from __future__ import annotations

import numpy as np
from scipy.spatial import cKDTree

INTACT = 1
HIGH, LOW = 0.75, 0.25
STRATA = ("no_neighbours", "concordant", "isolated_damaged", "isolated_intact", "level_discordant", "mixed")


def classify(label: int, neighbour_labels) -> str:
    """Stratum of one building from its own label and its neighbours' labels (1..3)."""
    nl = np.asarray(neighbour_labels)
    if nl.size == 0:
        return "no_neighbours"
    same, damaged = float((nl == label).mean()), float((nl != INTACT).mean())
    if same >= HIGH:
        return "concordant"
    if label != INTACT and damaged < LOW:
        return "isolated_damaged"
    if label == INTACT and damaged >= HIGH:
        return "isolated_intact"
    if label != INTACT and damaged >= LOW and same < LOW:
        return "level_discordant"
    return "mixed"


def strata(xy, labels, query, radius: float = 30.0) -> np.ndarray:
    """Stratum per query building. xy: (N, 2) centroids in metres; labels: (N,) in 1..3; query: indices into them."""
    xy, labels, query = np.asarray(xy, dtype=float), np.asarray(labels), np.asarray(query, dtype=np.int64)
    if xy.ndim != 2 or xy.shape[1] != 2 or labels.shape != (len(xy),):
        raise ValueError("xy must be (N, 2) and labels (N,)")
    if not np.isin(labels, (1, 2, 3)).all():
        raise ValueError("labels must be damage levels 1..3")
    if radius <= 0:
        raise ValueError("radius must be positive")
    found = cKDTree(xy).query_ball_point(xy[query], r=radius)
    return np.array([classify(labels[i], labels[[k for k in nb if k != i]]) for i, nb in zip(query, found)],
                    dtype=f"<U{max(map(len, STRATA))}")
