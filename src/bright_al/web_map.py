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
