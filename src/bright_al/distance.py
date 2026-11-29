"""Distance bands of the spatial-dependence analysis (EXPERIMENT_PROTOCOL section 7).

A test building's distance is centroid to centroid, in metres, to the nearest candidate-pool building of the same
settlement. The bands were fixed before any result and use building positions only, never labels.
"""
from __future__ import annotations

import numpy as np
from scipy.spatial import cKDTree

EDGES = (100.0, 200.0, 400.0)
BANDS = ("100-200", "200-400", "400+")


def nearest_distance(query_xy, query_group, ref_xy, ref_group) -> np.ndarray:
    """(Q,) distance from each query point to the nearest reference point of the same group."""
    query_xy, ref_xy = np.asarray(query_xy, dtype=float), np.asarray(ref_xy, dtype=float)
    query_group, ref_group = np.asarray(query_group), np.asarray(ref_group)
    if query_xy.shape != (len(query_group), 2) or ref_xy.shape != (len(ref_group), 2):
        raise ValueError("xy must be (N, 2) with one group per point")
    out = np.full(len(query_xy), np.nan)
    for g in np.unique(query_group):
        q, r = query_group == g, ref_group == g
        if not r.any():
            raise ValueError(f"group {g!r} has no reference point")
        out[q] = cKDTree(ref_xy[r]).query(query_xy[q])[0]
    return out


def bands(distances, edges=EDGES) -> np.ndarray:
    """Band label per distance: [e0, e1) -> BANDS[0], [e1, e2) -> BANDS[1], >= e2 -> BANDS[2]."""
    d = np.asarray(distances, dtype=float)
    if np.isnan(d).any() or (d < edges[0]).any():
        raise ValueError(f"distances must be at least {edges[0]} m (the buffer guarantees it)")
    return np.array(BANDS, dtype=f"<U{max(map(len, BANDS))}")[np.searchsorted(edges[1:], d, side="right")]
