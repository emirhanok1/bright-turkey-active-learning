"""Torch-side tests on CPU; tests that need BRIGHT's source run only when BRIGHT_ROOT is set."""
import numpy as np
import pytest
import torch
from torch import nn

from bright_al.bench import random_crops, train_steps
from bright_al.checkpoint import load_state, save_state
from bright_al.evaluate import evaluate
from bright_al.splits import SplitManifest, TileSplit
from bright_al.tiles import TileStore
from conftest import BRIGHT_ROOT, FixedModel, make_tile, needs_bright


def test_evaluate_pixel_and_building_metrics(tmp_path):
    tile = "turkey-earthquake_00000001"
    make_tile(tmp_path, tile)
    manifest = SplitManifest({tile: TileSplit(tile, "x", "x_0000", "test", frozenset({3}), frozenset())}, "sha")
    res = evaluate(FixedModel(), TileStore(tmp_path), [tile], manifest, torch.device("cpu"), workers=0, log_every=0)
    assert len(res.buildings) == 2  # building 3 is buffered out
    m = res.building_metrics("test")
    assert m["recall_destroyed"] == 1.0 and m["recall_intact"] == 1.0 and m["n_buildings"] == 2
    assert res.pixel.matrix.sum() == 16 * 16 and "test" in res.pixel_by_split
    assert res.pixel.matrix[3, 3] == 16 and res.pixel.matrix[1, 1] == 16  # both 4x4 buildings right at pixel level
    row = next(r for r in res.buildings if r[1] == 1)  # destroyed 4x4 building: 16 votes for "destroyed"
    assert row[7:10] == (0, 0, 16) and 0 <= row[10] < 0.01
    from bright_al.aggregation import Aggregator
    assert res.building_metrics("test", Aggregator("majority"))["recall_destroyed"] == 1.0


def test_checkpoint_roundtrip_restores_state(tmp_path):
    model = nn.Linear(3, 2)
    opt = torch.optim.AdamW(model.parameters())
    model(torch.randn(4, 3)).sum().backward()
    opt.step()
    scaler = torch.amp.GradScaler("cpu", enabled=False)
    rng = np.random.default_rng(7)
    save_state(tmp_path / "s.pt", model, opt, scaler, 5, rng, extra={"arm": "random"})
    expected = (torch.rand(1).item(), rng.random())
    model2, rng2 = nn.Linear(3, 2), np.random.default_rng(0)
    opt2 = torch.optim.AdamW(model2.parameters())
    step, extra = load_state(tmp_path / "s.pt", model2, opt2, torch.amp.GradScaler("cpu", enabled=False), rng2)
    assert (step, extra) == (5, {"arm": "random"})
    assert torch.equal(model.weight, model2.weight)
    assert (torch.rand(1).item(), rng2.random()) == pytest.approx(expected)
    assert not (tmp_path / "s.pt.tmp").exists()


def test_random_crops_shapes():
    src = (torch.zeros(2, 3, 32, 32), torch.zeros(2, 3, 32, 32), torch.zeros(2, 32, 32, dtype=torch.long))
    pre, post, target = random_crops(src, 3, 16, torch.Generator().manual_seed(0))
    assert pre.shape == (3, 3, 16, 16) and target.shape == (3, 16, 16)


@needs_bright
def test_unet_builds_and_bright_loss_ignores_255():
    from bright_al.models import BrightLoss, build
    model = build("unet", BRIGHT_ROOT)
    out = model(torch.zeros(1, 3, 32, 32), torch.zeros(1, 3, 32, 32))
    assert out["dam"].shape == (1, 4, 32, 32)
    target = torch.full((1, 32, 32), 255, dtype=torch.long)
    target[0, :8, :8] = 3
    stats = train_steps(model, BrightLoss(BRIGHT_ROOT), (torch.randn(2, 3, 64, 64), torch.randn(2, 3, 64, 64),
                        target.repeat(2, 2, 2)[:, :64, :64]), batch=1, crop=32, steps=2, warmup=0,
                        amp=False, device=torch.device("cpu"))[0]
    assert stats["loss_finite"]


@needs_bright
def test_bright_loss_with_localisation_head():
    from bright_al.models import BrightLoss
    target = torch.tensor([[[0, 1], [3, 255]]])
    out = {"dam": torch.randn(1, 4, 2, 2, requires_grad=True), "loc": torch.randn(1, 2, 2, 2, requires_grad=True)}
    loss = BrightLoss(BRIGHT_ROOT)(out, target)
    loss.backward()
    assert torch.isfinite(loss) and out["loc"].grad is not None
