import numpy as np
import pytest
from PIL import Image

from bright_al.tiles import MEAN, STD, TileStore, model_inputs


def test_model_inputs_follow_bright_normalisation():
    pre = np.full((2, 2, 3), MEAN, dtype=np.float32).astype(np.uint8)  # truncated means
    post = np.array([[0, 255], [100, 50]], dtype=np.uint8)
    p, s = model_inputs(pre, post)
    assert p.shape == s.shape == (3, 2, 2) and p.dtype == s.dtype == np.float32
    assert p[:, 0, 0] == pytest.approx((pre[0, 0] - MEAN) / STD)
    assert s[:, 0, 1] == pytest.approx((255 - MEAN) / STD)  # SAR value repeated over the 3 channels


def test_tile_store_reads_bright_layout(tmp_path):
    tile = "turkey-earthquake_00000007"
    for folder, suffix, arr in [("pre-event", "_pre_disaster.tif", np.zeros((4, 4, 3), np.uint8)),
                                ("post-event", "_post_disaster.tif", np.ones((4, 4), np.uint8)),
                                ("target", "_building_damage.tif", np.full((4, 4), 3, np.uint8))]:
        (tmp_path / folder).mkdir()
        Image.fromarray(arr).save(tmp_path / folder / f"{tile}{suffix}")
    store = TileStore(tmp_path)
    assert store.tile_ids("turkey-earthquake") == [tile]
    assert store.pre(tile).shape == (4, 4, 3) and store.post(tile).max() == 1 and store.target(tile).min() == 3
    assert not store.has_labels(tile)
    # torch.from_numpy warns on read-only arrays
    assert all(a.flags.writeable for a in (store.pre(tile), store.post(tile), store.target(tile)))
