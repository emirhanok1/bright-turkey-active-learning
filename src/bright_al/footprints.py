"""Building footprints from BRIGHT instance labels (one COCO JSON per tile)."""
from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np

DAMAGE_CLASSES = {1: "intact", 2: "damaged", 3: "destroyed"}  # instance category_id == pixel label


@dataclass(frozen=True)
class Building:
    ann_id: int
    label: int
    polygon: np.ndarray  # (N, 2) COCO pixel coords; pixel (row r, col c) is centred at (c + 0.5, r + 0.5)


@dataclass(frozen=True)
class TileLabels:
    tile_id: str
    width: int
    height: int
    georef: dict
    buildings: tuple[Building, ...]


def load_tile_labels(source: str | Path | bytes) -> TileLabels:
    """Parse one `*_instance_damage.json` given as a path or raw bytes."""
    doc = json.loads(source if isinstance(source, bytes) else Path(source).read_bytes())
    image = doc["images"][0]
    buildings = []
    for ann in doc["annotations"]:
        if len(ann["segmentation"]) != 1:
            raise ValueError(f"{image['sample_id']}: annotation {ann['id']} is not a single polygon")
        polygon = np.asarray(ann["segmentation"][0], dtype=np.float64).reshape(-1, 2)
        buildings.append(Building(ann["id"], ann["category_id"], polygon))
    return TileLabels(image["sample_id"], image["width"], image["height"],
                      image.get("geo_reference", {}), tuple(buildings))


def rasterize(polygon, width: int, height: int) -> tuple[int, int, np.ndarray]:
    """Pixels whose centre lies inside the polygon (even-odd rule, like rasterio's all_touched=False).

    Returns (y0, x0, mask) with mask covering the polygon's bounding box clipped to the tile.
    Unlike boundary-inclusive fills, two buildings sharing a wall do not share pixels.
    """
    p = np.asarray(polygon, dtype=np.float64).reshape(-1, 2)
    x0, y0 = max(int(np.floor(p[:, 0].min())), 0), max(int(np.floor(p[:, 1].min())), 0)
    x1, y1 = min(int(np.ceil(p[:, 0].max())), width), min(int(np.ceil(p[:, 1].max())), height)
    if x1 <= x0 or y1 <= y0:
        return y0, x0, np.zeros((0, 0), dtype=bool)
    xa, ya = p[:, 0], p[:, 1]
    xb, yb = np.roll(xa, -1), np.roll(ya, -1)
    yc, xc = np.arange(y0, y1) + 0.5, np.arange(x0, x1) + 0.5
    crosses = (ya <= yc[:, None]) != (yb <= yc[:, None])  # (rows, edges)
    with np.errstate(divide="ignore", invalid="ignore"):
        xi = xa + (yc[:, None] - ya) * (xb - xa) / (yb - ya)
    left = crosses[:, :, None] & (xi[:, :, None] < xc)  # (rows, edges, cols)
    return y0, x0, left.sum(axis=1) % 2 == 1


def area_centroid(polygon) -> tuple[float, float, float]:
    """Shoelace area (px²) and area centroid (px); vertex mean for degenerate polygons."""
    p = np.asarray(polygon, dtype=np.float64).reshape(-1, 2)
    x, y = p[:, 0], p[:, 1]
    xn, yn = np.roll(x, -1), np.roll(y, -1)
    cross = x * yn - xn * y
    a = cross.sum() / 2
    if abs(a) < 1e-9:
        return 0.0, x.mean(), y.mean()
    return abs(a), ((x + xn) * cross).sum() / (6 * a), ((y + yn) * cross).sum() / (6 * a)
