"""Experiment buildings: one row per usable building of the frozen split, in a fixed order."""
from __future__ import annotations

from collections.abc import Iterable

import numpy as np
import pandas as pd

from .footprints import TileLabels, area_centroid, rasterize
from .splits import SplitManifest

COLUMNS = ("tile", "ann_id", "label", "split", "city", "block", "cx", "cy", "n_px")


class BuildingIndex:
    """Usable buildings (not buffered out, at least one pixel) sorted by (tile, ann_id).

    The row position is the building id used by selection, sampling and statistics.
    cx, cy: polygon area centroid in tile pixel coordinates (x right, y down).
    """

    def __init__(self, frame: pd.DataFrame):
        missing = set(COLUMNS) - set(frame.columns)
        if missing:
            raise ValueError(f"missing columns: {sorted(missing)}")
        self.frame = frame.sort_values(["tile", "ann_id"], kind="stable").reset_index(drop=True)

    @classmethod
    def build(cls, manifest: SplitManifest, labels: Iterable[TileLabels]) -> "BuildingIndex":
        rows = []
        for tl in labels:
            if tl.tile_id not in manifest:
                continue
            split = manifest[tl.tile_id]
            for b in tl.buildings:
                if not split.usable(b.ann_id):
                    continue
                n_px = int(rasterize(b.polygon, tl.width, tl.height)[2].sum())
                if n_px == 0:  # the manifest lists pixel-less buildings; a mismatch means a different rasteriser
                    raise ValueError(f"{tl.tile_id}/{b.ann_id}: usable building without pixels")
                _, cx, cy = area_centroid(b.polygon)
                rows.append((tl.tile_id, b.ann_id, b.label, split.split, split.city, split.block, cx, cy, n_px))
        return cls(pd.DataFrame(rows, columns=COLUMNS))

    def __len__(self) -> int:
        return len(self.frame)

    def ids(self, split: str) -> np.ndarray:
        """Building ids (row positions) of one split."""
        return np.flatnonzero(self.frame["split"].to_numpy() == split)

    def class_counts(self, split: str) -> dict[int, int]:
        labels = self.frame.loc[self.ids(split), "label"]
        return {c: int((labels == c).sum()) for c in (1, 2, 3)}
