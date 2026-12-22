import numpy as np
import pandas as pd
import pytest

from bright_al.error_analysis import (crop_window, cut, display_order, draw_sample, groups, reference_pairs,
                                      stretch)


def test_groups_need_every_seed_to_agree():
    truth = np.array([3, 3, 3, 1, 2, 1, 2])
    preds = np.array([[1, 3, 3, 3, 3, 1, 3],
                      [2, 3, 1, 3, 3, 2, 1],
                      [1, 3, 3, 3, 3, 1, 2]])
    assert list(groups(truth, preds)) == ["KY", "BY", "", "YA", "YA", "DY", ""]


def frame(n_tiles=6, per_tile=30, seed=0):
    rng = np.random.default_rng(seed)
    rows = []
    for t in range(n_tiles):
        for j in range(per_tile):
            label = int(rng.choice([1, 2, 3], p=[0.6, 0.2, 0.2]))
            g = rng.choice(["KY", "BY"]) if label == 3 else rng.choice(["YA", "DY"], p=[0.3, 0.7])
            rows.append({"tile": f"t{t}", "label": label, "city": f"c{t % 2}", "group": g})
    return pd.DataFrame(rows)


def test_draw_sample_sizes_partners_and_determinism():
    f = frame()
    s = draw_sample(f, np.random.default_rng(0), k=8)
    assert s.group.value_counts().to_dict() == {"KY": 8, "BY": 8, "YA": 8, "DY": 8}
    assert s.index.is_unique
    assert (f.loc[s.index, "group"].to_numpy() == s.group.to_numpy()).all()
    dy = s[s.group == "DY"]
    assert sorted(dy.partner) == sorted(s.index[s.group == "YA"])
    for i, row in dy.iterrows():
        ya = f.loc[row.partner]
        if row.match == "tile_class":
            assert (row.tile, row.label) == (ya.tile, ya.label)
        elif row.match == "tile":
            assert row.tile == ya.tile
        else:
            assert (row.match, row.city, row.label) == ("city_class", ya.city, ya.label)
    assert s.equals(draw_sample(f, np.random.default_rng(0), k=8))


def test_draw_sample_falls_back_to_tile_then_city():
    f = pd.DataFrame({"tile": ["a", "a", "b", "c", "d", "d", "d", "d"], "label": [2, 1, 2, 2, 3, 3, 3, 3],
                      "city": ["x"] * 8, "group": ["YA", "DY", "YA", "DY", "KY", "KY", "BY", "BY"]})
    s = draw_sample(f, np.random.default_rng(0), k=2)
    dy = s[s.group == "DY"].set_index("partner")
    assert dy.loc[0, "match"] == "tile" and dy.loc[2, "match"] == "city_class"
    with pytest.raises(ValueError, match="KY"):
        draw_sample(f.assign(group="DY"), np.random.default_rng(0), k=1)


def test_draw_sample_refuses_missing_partner():
    f = pd.DataFrame({"tile": ["a", "b", "c", "d"], "label": [2, 1, 3, 3], "city": ["x", "y", "x", "x"],
                      "group": ["YA", "DY", "KY", "BY"]})
    with pytest.raises(ValueError, match="no DY partner"):
        draw_sample(f, np.random.default_rng(0), k=1)


def test_display_order_repeats_first_half_in_second_half():
    o = display_order(160, np.random.default_rng(0))
    assert len(o) == 170 and set(o) == set(range(160))
    first, second = o[:80], o[80:]
    assert len(set(first)) == 80
    again = [i for i in set(o) if (o == i).sum() == 2]
    assert len(again) == 10 and set(again) <= set(first)
    assert all((second == i).sum() == 1 for i in again)


def test_crop_window_is_centred_has_a_minimum_side_and_stays_in_the_tile():
    square = [[100, 100], [110, 100], [110, 120], [100, 120]]
    assert crop_window(square, 1024, 1024) == (5, 10, 200)
    big = [[0, 0], [150, 0], [150, 90], [0, 90]]
    assert crop_window(big, 1024, 1024) == (0, 0, 450)                  # centred it would start at (-150, -180)
    corner = [[1000, 1010], [1024, 1010], [1024, 1024], [1000, 1024]]
    assert crop_window(corner, 1024, 1024) == (824, 824, 200)
    assert crop_window(big, 300, 1024) == (0, 0, 450)                    # larger than the tile: starts at 0


def test_cut_pads_outside_the_tile():
    img = np.arange(16, dtype=np.uint8).reshape(4, 4)
    out = cut(img, -1, 2, 3)
    assert out.tolist() == [[0, 8, 9], [0, 12, 13], [0, 0, 0]]
    rgb = np.ones((4, 4, 3), dtype=np.uint8)
    assert cut(rgb, 3, 3, 2).sum(axis=2).tolist() == [[3, 0], [0, 0]]
    assert cut(img, 10, 10, 2).sum() == 0


def test_stretch():
    sar = np.array([0, 10, 20, 30], dtype=np.uint8)
    assert stretch(sar, 10, 20).tolist() == [0, 0, 255, 255]
    assert stretch(np.array([15]), 10, 20).tolist() == [128]
    assert stretch(sar, 5, 5).sum() == 0


def test_reference_pairs_one_of_each_class_per_tile_and_distinct_cities():
    rows = []
    for t, city in enumerate(["a", "a", "b", "c", "d", "e"]):
        for label in (1, 1, 2, 3, 3):
            rows.append({"tile": f"t{t}", "city": city, "label": label, "area_m2": 400.0, "tile_edge": False})
    rows += [{"tile": "t6", "city": "f", "label": 1, "area_m2": 400.0, "tile_edge": False},
             {"tile": "t6", "city": "f", "label": 3, "area_m2": 50.0, "tile_edge": False},   # too small
             {"tile": "t7", "city": "g", "label": 1, "area_m2": 400.0, "tile_edge": False},
             {"tile": "t7", "city": "g", "label": 3, "area_m2": 400.0, "tile_edge": True}]   # on the edge
    f = pd.DataFrame(rows)
    out = reference_pairs(f, np.random.default_rng(0), min_area=300, n=4)
    assert len(out) == 8 and sorted(out.pair) == [1, 1, 2, 2, 3, 3, 4, 4]
    for _, p in out.groupby("pair"):
        assert sorted(p.label) == [1, 3] and p.tile.nunique() == 1
    assert out.groupby("pair").city.first().is_unique and not set(out.tile) & {"t6", "t7"}
    assert out.equals(reference_pairs(f, np.random.default_rng(0), min_area=300, n=4))
    with pytest.raises(ValueError, match="settlements"):
        reference_pairs(f, np.random.default_rng(0), min_area=300, n=6)
