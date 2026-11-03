"""Per-round training targets from building footprints (ROADMAP section 5, data_summary section 4)."""
from __future__ import annotations

from collections.abc import Collection
from dataclasses import dataclass

import numpy as np

from .footprints import TileLabels, rasterize

BACKGROUND, IGNORE = 0, 255
BACKGROUND_MODES = ("include", "ignore")  # background pixels in the loss: class 0, or ignored (P1 decision)


@dataclass(frozen=True)
class Footprint:
    ann_id: int
    label: int
    y0: int
    x0: int
    mask: np.ndarray  # bool, covers the clipped bounding box from (y0, x0)

    @property
    def window(self) -> tuple[slice, slice]:
        return slice(self.y0, self.y0 + self.mask.shape[0]), slice(self.x0, self.x0 + self.mask.shape[1])


class TileFootprints:
    """Rasterised footprints of one tile, computed once and reused every round."""

    def __init__(self, labels: TileLabels):
        self.tile_id, self.height, self.width = labels.tile_id, labels.height, labels.width
        self.footprints = tuple(Footprint(b.ann_id, b.label, *rasterize(b.polygon, labels.width, labels.height))
                                for b in labels.buildings)
        self.by_id = {f.ann_id: f for f in self.footprints}


def training_target(tile: TileFootprints, opened: Collection[int], background: str = "include") -> np.ndarray:
    """(H, W) uint8 loss target for one tile.

    Opened building -> its class. Pixels claimed by opened buildings of different classes -> IGNORE.
    Any other footprint pixel (unopened, buffered, never usable) -> IGNORE; an unopened footprint never
    overrides an opened class. Remaining pixels -> BACKGROUND, or IGNORE when background == "ignore".
    """
    if background not in BACKGROUND_MODES:
        raise ValueError(f"background must be one of {BACKGROUND_MODES}, got {background!r}")
    opened = set(opened)
    shape = (tile.height, tile.width)
    covered = np.zeros(shape, dtype=bool)
    open_class = np.zeros(shape, dtype=np.uint8)   # 0 = no opened building here
    conflict = np.zeros(shape, dtype=bool)
    for f in tile.footprints:
        if not f.mask.size:
            continue
        win = f.window
        covered[win] |= f.mask
        if f.ann_id in opened:
            current = open_class[win]
            conflict[win] |= f.mask & (current != 0) & (current != f.label)
            current[f.mask & (current == 0)] = f.label
    target = np.full(shape, BACKGROUND if background == "include" else IGNORE, dtype=np.uint8)
    target[covered] = IGNORE
    has_open = open_class > 0
    target[has_open] = open_class[has_open]
    target[conflict] = IGNORE
    return target
