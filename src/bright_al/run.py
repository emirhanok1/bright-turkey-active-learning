"""One command for one seed: python -m bright_al.run --config run.yaml [--arms random,entropy] [--round0-only] [--upper-bound]

Re-running the same command resumes an interrupted run.
"""
from __future__ import annotations

import argparse
import os
from pathlib import Path

import pandas as pd
import torch

from .al_loop import ActiveLearningRun
from .buildings import BuildingIndex
from .config import RunConfig
from .models import BrightLoss, build, load_checkpoint
from .runlog import environment
from .splits import SplitManifest
from .tiles import TileStore
from .upper_bound import UpperBoundRun


def load_index(manifest: SplitManifest, store: TileStore, cache_dir: Path) -> BuildingIndex:
    """Building index, cached per manifest hash (building it rasterises every footprint once)."""
    cache = cache_dir / f"building_index_{manifest.sha256[:12]}.csv"
    if cache.exists():
        return BuildingIndex(pd.read_csv(cache, dtype={"tile": str, "split": str, "city": str, "block": str}))
    index = BuildingIndex.build(manifest, (store.labels(t) for t in manifest.tiles() if store.has_labels(t)))
    cache_dir.mkdir(parents=True, exist_ok=True)
    tmp = cache.with_name(f"{cache.name}.{os.getpid()}.tmp")   # a concurrent run never reads half a file
    index.frame.to_csv(tmp, index=False)
    os.replace(tmp, cache)
    return index


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description="Run (or resume) the active-learning loop of one seed.")
    ap.add_argument("--config", required=True)
    ap.add_argument("--arms", help="comma-separated subset of the configured arms")
    ap.add_argument("--round0-only", action="store_true", help="train and evaluate the shared round 0 only")
    ap.add_argument("--cleanup", action="store_true", help="delete the model states once every round is done")
    ap.add_argument("--upper-bound", action="store_true", help="whole-pool fine-tuning, one round per epoch (protocol section 7)")
    ap.add_argument("--repo", default=str(Path(__file__).resolve().parents[2]), help="git checkout for provenance")
    args = ap.parse_args(argv)

    cfg = RunConfig.load(args.config)
    arms = args.arms.split(",") if args.arms else None
    if arms and not set(arms) <= set(cfg.arms):
        raise SystemExit(f"--arms {arms} is not a subset of the configured arms {list(cfg.arms)}")
    if args.upper_bound and (arms or args.round0_only):
        raise SystemExit("--upper-bound takes neither --arms nor --round0-only")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    store, manifest = TileStore(Path(cfg.paths.data)), SplitManifest.load(cfg.paths.manifest)
    index = load_index(manifest, store, Path(cfg.paths.out))

    def model_factory():
        model = build(cfg.arch, cfg.paths.bright_root)
        load_checkpoint(model, cfg.paths.init_checkpoint)
        return model

    loss = BrightLoss(cfg.paths.bright_root, cfg.loss_class_weights)
    run_class = UpperBoundRun if args.upper_bound else ActiveLearningRun
    run = run_class(cfg, store, manifest, index, model_factory, loss, device, environment(args.repo, manifest.sha256))
    frame = run.run(arms, args.round0_only)
    if args.cleanup and not args.round0_only and run.complete(arms):
        print(f"cleanup: {run.cleanup() / 1e9:.2f} GB of model states deleted")
    print(frame[frame.run_id == cfg.run_id].to_string(index=False))


if __name__ == "__main__":
    main()
