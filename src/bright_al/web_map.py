"""Web damage map (ROADMAP P5): building footprints from tile pixels to map coordinates.

A tile's geo_reference gives the map position of its top-left corner (origin_lon, origin_lat, in the tile's
EPSG) and the pixel size; COCO pixel coordinates (u, v) map to x = origin_lon + u * size_lon and
y = origin_lat - v * size_lat, as in the F1 building table.
"""
from __future__ import annotations

import numpy as np


def to_map(polygon, georef: dict, decimals: int = 2) -> list[list[float]]:
    """Closed ring of a pixel polygon in the tile's map coordinates (metres), rounded."""
    if georef.get("tie_point_pixel_x", 0) or georef.get("tie_point_pixel_y", 0):
        raise ValueError("tie point is not the top-left pixel")
    p = np.asarray(polygon, dtype=np.float64).reshape(-1, 2)
    if len(p) < 3:
        raise ValueError("a polygon needs at least three points")
    x = georef["origin_lon"] + p[:, 0] * georef["pixel_size_lon"]
    y = georef["origin_lat"] - p[:, 1] * georef["pixel_size_lat"]
    ring = np.round(np.column_stack([x, y]), decimals)
    if not np.array_equal(ring[0], ring[-1]):
        ring = np.vstack([ring, ring[:1]])
    return ring.tolist()


def tile_bounds(georef: dict, width: int, height: int) -> tuple[float, float, float, float]:
    """(x_min, y_min, x_max, y_max) of a whole tile in its map coordinates."""
    x0, y1 = georef["origin_lon"], georef["origin_lat"]
    return x0, y1 - height * georef["pixel_size_lat"], x0 + width * georef["pixel_size_lon"], y1


POOL_ROLE, BUFFER_ROLE, PIXELLESS_ROLE = 0, 1, 2   # context buildings on the map's split view


def context_role(tile_split, ann_id: int) -> int:
    """Role of a building outside the test predictions: usable pool, buffered out, or pixel-less."""
    if ann_id in tile_split.zero_pixel_ids:
        return PIXELLESS_ROLE
    return BUFFER_ROLE if ann_id in tile_split.buffer_ids else POOL_ROLE


DESTROYED = 3
OUTCOMES = ("hit", "miss", "false_alarm")      # destroyed found / destroyed missed / "destroyed" said wrongly


def outcomes(truth, pred) -> dict[str, int]:
    """Counts of the map's error view for one arm: hits, misses and false alarms on the destroyed class."""
    truth, pred = np.asarray(truth), np.asarray(pred)
    t, p = truth == DESTROYED, pred == DESTROYED
    return {"hit": int((t & p).sum()), "miss": int((t & ~p).sum()), "false_alarm": int((~t & p).sum())}


P_BINS = (0.05, 0.15, 0.30, 0.50)             # destroyed-probability classes of the map's probability view
TOP_K = (50, 100, 200)


def probability_summary(truth, p_destroyed) -> dict:
    """Buildings per probability class, and destroyed buildings among the k most probable (ties: first listed)."""
    truth, p = np.asarray(truth), np.asarray(p_destroyed, dtype=float)
    order = np.argsort(-p, kind="stable")
    return {"bins": np.bincount(np.digitize(p, P_BINS), minlength=len(P_BINS) + 1).tolist(),
            "top": {str(k): int((truth[order[:k]] == DESTROYED).sum()) for k in TOP_K}}


def audit_list(feats: list[dict], arm: str, k: int = 100) -> list[dict]:
    """The k most probable destroyed buildings of one arm, most probable first: the map's audit list.

    feats: {"props": {...}, "ring": [[lon, lat], ...]} with the ring already in WGS84; the position is the mean of
    the ring's distinct vertices, close enough to fly to a footprint.
    """
    order = sorted(range(len(feats)), key=lambda i: -feats[i]["props"][f"{arm}_p"])[:k]
    out = []
    for rank, i in enumerate(order, 1):
        q, ring = feats[i]["props"], feats[i]["ring"][:-1]
        out.append({"rank": rank, "id": q["id"], "p": q[f"{arm}_p"], "truth": q["truth"], "area": q["area"],
                    "lon": round(sum(x for x, _ in ring) / len(ring), 6), "lat": round(sum(y for _, y in ring) / len(ring), 6)})
    return out
