import importlib.util
import json
import zipfile
from pathlib import Path

import pandas as pd
import pytest

spec = importlib.util.spec_from_file_location("make_noto_split",
                                              Path(__file__).parents[1] / "scripts" / "make_noto_split.py")
mn = importlib.util.module_from_spec(spec)
spec.loader.exec_module(mn)
import make_split as ms  # noqa: E402  (on sys.path via make_noto_split)

PLON, PLAT = 5.364256e-06, 4.260492e-06  # the Noto tiles' pixel size


def write_zip(path, epsg=4326):
    poly = [100, 200, 140, 200, 140, 260, 100, 260]  # 40 x 60 px rectangle, centroid (120, 230)
    doc = {"images": [{"sample_id": "noto-earthquake_00000000", "width": 1024, "height": 1024,
                       "geo_reference": {"epsg": epsg, "origin_lon": mn.LON0, "origin_lat": mn.LAT0,
                                         "pixel_size_lon": PLON, "pixel_size_lat": PLAT}}],
           "annotations": [{"id": 7, "category_id": 3, "segmentation": [poly]}]}
    with zipfile.ZipFile(path, "w") as z:
        z.writestr("noto-earthquake_00000000_instance_damage.json", json.dumps(doc))


def test_tables_use_square_metre_pixels(tmp_path):
    write_zip(tmp_path / "labels.zip")
    tiles, blds = mn.read_tables(tmp_path / "labels.zip")
    t, b = tiles.iloc[0], blds.iloc[0]
    side = 1024 * PLAT * mn.METRES_PER_DEGREE                      # 485 m
    assert t.x_max - t.x_min == pytest.approx(side) and t.y_max - t.y_min == pytest.approx(side)
    assert (t.x_min, t.y_max) == pytest.approx((0, 0), abs=1e-9)  # the origin is (LON0, LAT0)
    px = side / 1024
    assert (b.x, b.y) == pytest.approx((120 * px, -230 * px)) and b.raster_px == 40 * 60 and b.label == 3


def test_tables_reject_projected_tiles(tmp_path):
    write_zip(tmp_path / "labels.zip", epsg=32653)
    with pytest.raises(ValueError, match="EPSG:4326"):
        mn.read_tables(tmp_path / "labels.zip")


def test_assign_blocks_with_two_by_two_blocks():
    tiles = pd.DataFrame([{"tile": f"t{x}{y}", "x_min": 100 * x, "x_max": 100 * x + 100,
                           "y_min": -100 * y - 100, "y_max": -100 * y} for x in range(4) for y in range(4)])
    out = ms.assign_blocks(tiles.copy(), {"c": ("C", 200, -200)}, 2).set_index("tile")
    assert out.loc["t11", "block"] == "c_0000" and out.loc["t21", "block"] == "c_0100" and out.loc["t33", "block"] == "c_0101"
    assert ms.assign_blocks(tiles.copy(), {"c": ("C", 200, -200)}).set_index("tile").loc["t21", "block"] == "c_0000"


def test_exhaustive_search_lists_every_acceptable_set():
    # totals: 100 buildings, 10 destroyed; E (10 buildings) passes with A or B but is below min_block=11.
    blocks = pd.DataFrame({"city": "c", "n": [20, 12, 58, 10], "des": [2, 1, 6, 1]}, index=["A", "B", "C", "E"])
    rules = ms.SplitRules(min_test_destroyed=0, min_test_blocks=1, min_test_cities=1, share_range=(0.2, 0.32))
    assert mn.acceptable_sets(blocks, rules, min_block=11) == [("A",), ("A", "B")]
    assert mn.acceptable_sets(blocks, rules, min_block=10) == [("A",), ("A", "B"), ("A", "E"), ("B", "E")]
