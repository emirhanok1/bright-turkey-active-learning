import json

import numpy as np
import pytest
import torch

from bright_al.pilot import EXPECTED_TILES, PilotContext, best_setting, find_data_root, resume_report, zero_shot_report
from bright_al.splits import SplitManifest, TileSplit
from conftest import BRIGHT_ROOT, FixedModel, make_tile, needs_bright

TEST_TILE, POOL_TILE = "turkey-earthquake_00000001", "turkey-earthquake_00000002"


def context(tmp_path, bright_root="unused") -> PilotContext:
    data = tmp_path / "data"
    for tile in (TEST_TILE, POOL_TILE):
        make_tile(data, tile)
    manifest = SplitManifest({TEST_TILE: TileSplit(TEST_TILE, "c", "c_0000", "test", frozenset(), frozenset()),
                              POOL_TILE: TileSplit(POOL_TILE, "c", "c_0100", "pool", frozenset({3}), frozenset())}, "sha")
    out = tmp_path / "out"
    out.mkdir()
    return PilotContext(data, tmp_path / "BRIGHT" if bright_root == "unused" else bright_root, manifest, out,
                        torch.device("cpu"))


def test_find_data_root(tmp_path):
    root = tmp_path / "input" / "ds" / "bright"
    for d in ("pre-event", "target"):
        (root / d).mkdir(parents=True)
    (root / "provenance.json").write_text(json.dumps({"tiles": EXPECTED_TILES}))
    assert find_data_root(tmp_path / "input") == root
    (root / "provenance.json").write_text(json.dumps({"tiles": {"turkey-earthquake": 2}}))
    with pytest.raises(FileNotFoundError, match="turkey-earthquake': 2"):   # wrong counts never pass
        find_data_root(tmp_path / "input")
    with pytest.raises(FileNotFoundError):
        find_data_root(tmp_path / "empty")


def test_best_setting_picks_fastest_per_sample():
    runs = [{"arch": "damageformer", "status": "oom", "batch": 16},
            {"arch": "damageformer", "status": "ok", "batch": 8, "amp": False, "crop": 640, "s_per_iter": 2.0,
             "samples_per_s": 4.0, "peak_mem_gb": 12.0},
            {"arch": "damageformer", "status": "ok", "batch": 4, "amp": True, "crop": 640, "s_per_iter": 0.8,
             "samples_per_s": 5.0, "peak_mem_gb": 6.0}]
    assert best_setting(runs)["batch"] == 4
    with pytest.raises(RuntimeError):
        best_setting(runs[:1])


def test_zero_shot_report_on_synthetic_tiles(tmp_path):
    ctx = context(tmp_path)
    report = zero_shot_report(ctx, FixedModel(), "fixed", [TEST_TILE, POOL_TILE], workers=0)
    assert report["n_tiles"] == 2 and report["building_test"]["n_buildings"] == 3
    assert report["building_test"]["recall_destroyed"] == 1.0
    assert report["amp_inference"]["tiles"] == 1  # only the pool tile is sampled
    assert (ctx.out / "zeroshot_buildings_fixed.csv").exists()


@needs_bright
def test_resume_report_continues_a_saved_state(tmp_path):
    from bright_al.checkpoint import save_state
    from bright_al.models import build
    ctx = context(tmp_path, BRIGHT_ROOT)
    model = build("unet", BRIGHT_ROOT)
    optimizer = torch.optim.AdamW(model.parameters())
    model(torch.zeros(2, 3, 16, 16), torch.zeros(2, 3, 16, 16))["dam"].mean().backward()
    optimizer.step()  # optimizer step count is now 1
    state = tmp_path / "resume_unet.pt"
    save_state(state, model, optimizer, torch.amp.GradScaler("cpu", enabled=False), 1, np.random.default_rng(0),
               extra={"arch": "unet", "batch": 2, "amp": False, "crop": 16, "loss_last": 0.0})  # batch 2: BatchNorm at 1x1
    report = resume_report(ctx, state, extra_steps=2)
    assert report["ok"] and report["optimizer_step_after"] == [3]
