"""Upper bound (protocol section 7): fine-tuning on the whole candidate pool for 3 epochs, tested after each epoch.

Every pool building is opened. An epoch is N_P training samples drawn like an AL round's (same crop rule and source
share), so the run reuses the AL round machinery: epoch e is round e of the arm FULL, warm-started from epoch e - 1.
The model after the last epoch is the upper bound; the earlier epochs' results are records only. A stopped run
resumes from its last checkpoint, also in a later Kaggle session once the previous outputs are copied back.
"""
from __future__ import annotations

import json
import os
from pathlib import Path

import numpy as np
import torch

from .al_loop import ActiveLearningRun
from .checkpoint import load_state, save_state
from .config import RunConfig
from .noto import FROZEN
from .runlog import rebuild_experiments, write_json

EXPERIMENT, EPOCHS, SEEDS = "p1_upper_bound", 3, (0, 1, 2)
FULL = "full"
FINAL_WEIGHTS = "model_final.pth"   # BRIGHT state_dict (models.load_checkpoint reads it); not *.pt, so cleanup() keeps it


def upper_bound_config(seed: int, paths: dict, class_weights, workers: int = 2) -> dict:
    """One seed's run as a YAML-ready dict: the frozen P1 settings, 3 epochs over the whole pool."""
    settings = {k: v for k, v in FROZEN.items() if k != "epochs"}
    cfg = {"experiment": EXPERIMENT, "seed": seed, "arms": ["random"],   # arms is unused here; RunConfig requires one
           "epochs": EPOCHS, **settings, "class_weights": list(class_weights), "workers": workers, "paths": dict(paths)}
    RunConfig.from_dict(cfg)
    return cfg


def remaining_samples(run_dir: str | Path, epochs: int, per_epoch: int, batch: int) -> int:
    """Training samples a run still needs (+1 per epoch awaiting its test), read from its files; 0 when finished.

    The session runner balances the GPUs with it; a resumed epoch counts only the batches after its checkpoint.
    """
    d, left = Path(run_dir) / FULL, 0
    for e in range(1, epochs + 1):
        if (d / f"result_r{e}.json").exists():
            continue
        left += 1
        if (d / f"state_r{e}.pt").exists():
            continue
        partial = d / f"partial_r{e}.pt"
        done = torch.load(partial, map_location="cpu", weights_only=True)["step"] * batch if partial.exists() else 0
        left += per_epoch - done
    return left


class UpperBoundRun(ActiveLearningRun):
    def run(self, arms: list[str] | None = None, round0_only: bool = False):
        """Every epoch in order; a run started with other settings or other code is refused, not mixed."""
        info = self.dir / "config.json"
        if info.exists():
            old = json.loads(info.read_text(encoding="utf-8"))
            if (old["config_hash"], old.get("git_commit")) != (self.cfg.config_hash(), self.env.get("git_commit")):
                raise RuntimeError(f"{self.dir} was started with config {old['config_hash'][:12]} at commit "
                                   f"{old.get('git_commit')}; resume it with the same ones")
        write_json(info, {"config_hash": self.cfg.config_hash(), "n_pool": int(len(self.pool_ids)), **self.env})
        for e in range(1, self.cfg.epochs + 1):
            self._round(FULL, e)
        return rebuild_experiments(self.dir.parent)

    def complete(self, arms: list[str] | None = None) -> bool:
        return all(self._file(FULL, "result", e, "json").exists() for e in range(1, self.cfg.epochs + 1))

    def _n_samples(self, n_labelled: int) -> int:
        return n_labelled // self.cfg.batch * self.cfg.batch        # one epoch per round, no cap

    def _labelled(self, arm: str, r: int, model, labelled_prev) -> np.ndarray:
        path = self._file(arm, "labelled", r, "npy")
        if not path.exists():
            path.parent.mkdir(parents=True, exist_ok=True)
            np.save(path, np.sort(self.pool_ids).astype(np.int64))
        return np.load(path)

    def _round(self, arm: str, r: int) -> None:
        if self._file(arm, "result", r, "json").exists():
            return
        model, opt, scaler = self._fresh()
        state, partial = self._file(arm, "state", r, "pt"), self._file(arm, "partial", r, "pt")
        labelled = self._labelled(arm, r, model, None)
        train_seconds = 0.0
        if state.exists():                                         # trained; evaluation was interrupted
            load_state(state, model, opt, scaler, self._np_rng)
        else:
            if r > 1 and not partial.exists():                     # warm start from the previous epoch
                load_state(self._file(arm, "state", r - 1, "pt"), model, opt, scaler, self._np_rng)
            stats = self._train(arm, r, labelled, model, opt, scaler, partial)
            save_state(state, model, opt, scaler, stats["total_batches"], self._np_rng, {"arm": arm, "round": r})
            partial.unlink(missing_ok=True)
            train_seconds = stats["seconds"]
        if r == self.cfg.epochs:                                   # before the result, so a stop cannot skip it
            tmp = self.dir / f"{FINAL_WEIGHTS}.tmp"
            torch.save(model.net.state_dict(), tmp)
            os.replace(tmp, self.dir / FINAL_WEIGHTS)
        self._evaluate(arm, r, model, labelled, train_seconds, 0.0)  # labelled_prev = labelled: no query
        self._file(arm, "state", r - 1, "pt").unlink(missing_ok=True)
