import json

import numpy as np
import pytest

from bright_al.footprints import area_centroid, load_tile_labels, rasterize


def full_mask(polygon, size=64):
    y0, x0, m = rasterize(polygon, size, size)
    out = np.zeros((size, size), dtype=bool)
    out[y0:y0 + m.shape[0], x0:x0 + m.shape[1]] = m
    return out


def test_axis_aligned_rectangle_covers_exact_pixels():
    y0, x0, m = rasterize([10, 20, 40, 20, 40, 37, 10, 37], 64, 64)
    assert (y0, x0, m.shape, int(m.sum())) == (20, 10, (17, 30), 30 * 17)


def test_triangles_sharing_a_diagonal_partition_the_square():
    # Ten pixel centres lie exactly on the shared diagonal; the half-open rule gives each to one triangle only.
    a = full_mask([0, 0, 10, 0, 0, 10])
    b = full_mask([10, 0, 10, 10, 0, 10])
    assert not (a & b).any() and (a | b).sum() == 100


def test_buildings_sharing_a_wall_share_no_pixels():
    a = full_mask([10, 10, 30, 10, 30, 20, 10, 20])
    b = full_mask([30, 10, 50, 10, 50, 20, 30, 20])
    assert not (a & b).any() and (a | b).sum() == 40 * 10


def test_polygon_outside_tile_is_empty():
    assert rasterize([100, 100, 120, 100, 120, 120], 64, 64)[2].size == 0


def test_area_centroid_of_rectangle():
    area, cx, cy = area_centroid([10, 20, 40, 20, 40, 37, 10, 37])
    assert (area, cx, cy) == pytest.approx((510.0, 25.0, 28.5))


def tile_json(segmentations):
    return json.dumps({
        "images": [{"sample_id": "t_00000001", "width": 64, "height": 64, "geo_reference": {"epsg": 32637}}],
        "annotations": [{"id": i + 1, "category_id": 3, "segmentation": s} for i, s in enumerate(segmentations)],
    }).encode()


def test_load_tile_labels_parses_polygons():
    labels = load_tile_labels(tile_json([[[0, 0, 4, 0, 4, 4]]]))
    assert labels.tile_id == "t_00000001" and labels.georef["epsg"] == 32637
    assert labels.buildings[0].label == 3 and labels.buildings[0].polygon.shape == (3, 2)


def test_load_tile_labels_rejects_multipolygons():
    with pytest.raises(ValueError):
        load_tile_labels(tile_json([[[0, 0, 4, 0, 4, 4], [5, 5, 6, 5, 6, 6]]]))
