import numpy as np
import pytest

from bright_al.buildings import BuildingIndex
from bright_al.footprints import Building, TileLabels
from bright_al.splits import SplitManifest, TileSplit


def square(x0, y0, x1, y1):
    return np.array([[x0, y0], [x1, y0], [x1, y1], [x0, y1]], dtype=float)


def manifest():
    return SplitManifest({
        "t1": TileSplit("t1", "antakya", "antakya_0000", "pool", frozenset({3}), frozenset({4})),
        "t0": TileSplit("t0", "osmaniye", "osmaniye_0101", "test", frozenset(), frozenset()),
    }, "sha")


LABELS = [
    TileLabels("t1", 10, 10, {}, (Building(2, 3, square(0, 0, 4, 2)), Building(1, 1, square(5, 5, 7, 7)),
                                 Building(3, 2, square(8, 8, 9, 9)),       # buffered out
                                 Building(4, 1, square(9.6, 0, 9.9, 0.3)))),  # pixel-less, listed in the manifest
    TileLabels("t0", 10, 10, {}, (Building(5, 2, square(1, 1, 3, 3)),)),
    TileLabels("t9", 10, 10, {}, (Building(1, 1, square(1, 1, 3, 3)),)),     # not in the manifest
]


def test_index_keeps_usable_buildings_in_fixed_order_with_centroids():
    idx = BuildingIndex.build(manifest(), LABELS)
    f = idx.frame
    assert list(zip(f.tile, f.ann_id)) == [("t0", 5), ("t1", 1), ("t1", 2)]
    assert list(idx.ids("pool")) == [1, 2] and list(idx.ids("test")) == [0]
    row = f.iloc[2]  # t1 / building 2: a 4 x 2 rectangle
    assert (row.cx, row.cy, row.n_px, row.block, row.label) == (2.0, 1.0, 8, "antakya_0000", 3)
    assert idx.class_counts("pool") == {1: 1, 2: 0, 3: 1}


def test_usable_building_without_pixels_is_an_error():
    bad = TileLabels("t0", 10, 10, {}, (Building(5, 2, square(1.6, 1.6, 1.9, 1.9)),))
    with pytest.raises(ValueError):
        BuildingIndex.build(manifest(), [bad])
