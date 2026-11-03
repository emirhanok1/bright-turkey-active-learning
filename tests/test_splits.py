from pathlib import Path

import pytest

from bright_al.splits import POOL, TEST, SplitManifest

MANIFEST = Path(__file__).resolve().parents[1] / "splits" / "split_manifest.csv"


def test_manifest_loads_and_matches_f1_counts():
    m = SplitManifest.load(MANIFEST)
    assert len(m.tiles()) == 1001 and len(m.tiles(POOL)) == 781 and len(m.tiles(TEST)) == 220
    assert sum(len(m[t].buffer_ids) for t in m.tiles()) == 8404
    assert sum(len(m[t].zero_pixel_ids) for t in m.tiles()) == 316
    assert all(not m[t].buffer_ids for t in m.tiles(TEST))  # the buffer lives on the pool side only


def test_noto_manifest_loads_and_matches_its_counts():
    m = SplitManifest.load(MANIFEST.with_name("noto_split_manifest.csv"))
    assert len(m.tiles()) == 70 and len(m.tiles(POOL)) == 56 and len(m.tiles(TEST)) == 14
    assert sum(len(m[t].buffer_ids) for t in m.tiles()) == 766
    assert sum(len(m[t].zero_pixel_ids) for t in m.tiles()) == 11
    assert all(not m[t].buffer_ids for t in m.tiles(TEST))


def test_usable_excludes_buffer_and_zero_pixel_buildings():
    m = SplitManifest.load(MANIFEST)
    tile = next(t for t in m.tiles(POOL) if m[t].buffer_ids)
    assert not m[tile].usable(min(m[tile].buffer_ids))


def test_tampered_manifest_is_rejected(tmp_path):
    copy = tmp_path / "split_manifest.csv"
    copy.write_bytes(MANIFEST.read_bytes().replace(b",pool,", b",test,", 1))
    (tmp_path / "split_manifest.sha256").write_bytes(MANIFEST.with_suffix(".sha256").read_bytes())
    with pytest.raises(ValueError):
        SplitManifest.load(copy)
