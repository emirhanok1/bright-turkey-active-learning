"""Active-learning run of one seed: a shared round 0, then every arm round by round (protocol section 5).

Every step is idempotent, so a killed run restarts where it stopped:
  result file present -> round done;  round state present -> only evaluation left;
  labelled set present -> selection done;  partial state present -> training resumes mid-round.
"""
from __future__ import annotations

import json
import time
from collections.abc import Callable
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from .aggregation import Aggregator
from .buildings import BuildingIndex
from .checkpoint import load_state, save_state
from .config import RunConfig
from .evaluate import BUILDING_COLUMNS, evaluate
from .pool_pass import pool_pass
from .runlog import rebuild_experiments, write_json
from .sampling import make_plan, plan_rng
from .selection import (MATCHED, STRATIFIED, initial_set, matched_counts, matched_rng, query_rng, reference_arm, select,
                        select_matched, select_stratified)
from .splits import POOL, TEST, SplitManifest
from .tiles import TileStore
from .training import WEIGHT_DECAY, PlannedCrops, round_samples, train_on_plan

SHARED = "shared"   # round 0 belongs to every arm of the seed
FIT_KEYS = ("recall_intact", "recall_damaged", "recall_destroyed", "macro_f1", "n_buildings")


class ActiveLearningRun:
    def __init__(self, cfg: RunConfig, store: TileStore, manifest: SplitManifest, index: BuildingIndex,
                 model_factory: Callable[[], torch.nn.Module], loss_fn, device: torch.device, env: dict,
                 after_batch: Callable[[str, int, int], None] | None = None):
        self.cfg, self.store, self.manifest, self.index = cfg, store, manifest, index
        self.model_factory, self.loss_fn, self.device, self.env = model_factory, loss_fn, device, env
        self.after_batch = after_batch            # test hook: (arm, round, batches done)
        self.dir = Path(cfg.paths.out) / cfg.run_id
        self.pool_ids = index.ids(POOL)
        self.budgets = cfg.budgets(len(self.pool_ids))
        self.aggregator = Aggregator(cfg.aggregation, cfg.class_weights)
        self.source_tiles = (Path(cfg.paths.source_tiles).read_text(encoding="utf-8").split()
                             if cfg.rho > 0 else [])
        self._np_rng = np.random.default_rng(0)   # unused by the loop; kept in checkpoints for completeness

    # ---- files -------------------------------------------------------------------------------------------
    def _file(self, arm: str, kind: str, r: int, ext: str) -> Path:
        return self.dir / arm / f"{kind}_r{r}.{ext}"

    def run(self, arms: list[str] | None = None, round0_only: bool = False) -> pd.DataFrame:
        self._record_config()
        self._round(SHARED, 0)
        if not round0_only:
            for arm in arms or list(self.cfg.arms):
                for r in range(1, len(self.budgets)):
                    self._round(arm, r)
        return rebuild_experiments(self.dir.parent)

    def _record_config(self) -> None:
        """Write config.json once. A later process of the same run (another arm, a resumed session) only checks it,
        so arms started together never write the same file, and other settings or code are refused, not mixed."""
        path = self.dir / "config.json"
        info = {"config_hash": self.cfg.config_hash(), "budgets": self.budgets, "n_pool": int(len(self.pool_ids)),
                **self.env}
        if not path.exists():
            write_json(path, info)
            return
        old = json.loads(path.read_text(encoding="utf-8"))
        if (old["config_hash"], old.get("git_commit")) != (info["config_hash"], info.get("git_commit")):
            raise RuntimeError(f"{self.dir} was started with config {old['config_hash'][:12]} at commit "
                               f"{old.get('git_commit')}; resume it with the same ones")

    def complete(self, arms: list[str] | None = None) -> bool:
        """True when round 0 and every round of every arm has its result file."""
        need = [(SHARED, 0)] + [(a, r) for a in arms or self.cfg.arms for r in range(1, len(self.budgets))]
        return all(self._file(a, "result", r, "json").exists() for a, r in need)

    def cleanup(self) -> int:
        """Delete the model states of a finished run (results and predictions stay); returns bytes freed."""
        freed = 0
        for p in self.dir.rglob("*.pt"):
            freed += p.stat().st_size
            p.unlink()
        return freed

    # ---- one round ---------------------------------------------------------------------------------------
    def _round(self, arm: str, r: int) -> None:
        if self._file(arm, "result", r, "json").exists():
            return
        model, opt, scaler = self._fresh()
        state, partial = self._file(arm, "state", r, "pt"), self._file(arm, "partial", r, "pt")
        prev_arm = SHARED if r == 1 else arm
        labelled_prev = np.load(self._file(prev_arm, "labelled", r - 1, "npy")) if r else np.empty(0, np.int64)
        train_stats, select_seconds = {"seconds": 0.0}, 0.0
        if state.exists():                                         # trained; evaluation was interrupted
            load_state(state, model, opt, scaler, self._np_rng)
        else:
            if r and not partial.exists():                         # weights for selection and the warm start
                load_state(self._file(prev_arm, "state", r - 1, "pt"), model, opt, scaler, self._np_rng)
            t0 = time.perf_counter()
            labelled = self._labelled(arm, r, model, labelled_prev)
            select_seconds = time.perf_counter() - t0
            train_stats = self._train(arm, r, labelled, model, opt, scaler, partial)
            save_state(state, model, opt, scaler, train_stats["total_batches"], self._np_rng, {"arm": arm, "round": r})
            partial.unlink(missing_ok=True)
        self._evaluate(arm, r, model, labelled_prev, train_stats["seconds"], select_seconds)
        if arm != SHARED and r >= 2:                               # keep only the latest round state per arm
            self._file(arm, "state", r - 1, "pt").unlink(missing_ok=True)

    def _fresh(self):
        model = self.model_factory().to(self.device)
        opt = torch.optim.AdamW(model.parameters(), lr=self.cfg.lr, weight_decay=WEIGHT_DECAY)
        return model, opt, torch.amp.GradScaler(self.device.type, enabled=self.cfg.amp_train)

    def _labelled(self, arm: str, r: int, model, labelled_prev: np.ndarray) -> np.ndarray:
        path = self._file(arm, "labelled", r, "npy")
        if not path.exists():
            if r == 0:
                labelled = initial_set(self.pool_ids, self.budgets[0], self.cfg.seed)
            else:
                q = self.budgets[r] - self.budgets[r - 1]
                if arm in MATCHED:
                    query = self._matched_query(arm, r, labelled_prev, q)
                elif arm == STRATIFIED:
                    query = self._stratified_query(model, r, labelled_prev, q)
                else:
                    scores = None if arm == "random" else pool_pass(
                        model, self.store, self.index, self.device, features=arm == "kcenter",
                        amp=self.cfg.amp_pool, workers=self.cfg.workers)
                    query = select(arm, scores, self.pool_ids, labelled_prev, q, self.cfg.seed, r, self.device)
                labelled = np.concatenate([labelled_prev, query])
            path.parent.mkdir(parents=True, exist_ok=True)
            np.save(path, labelled.astype(np.int64))
        return np.load(path)

    def _matched_query(self, arm: str, r: int, labelled_prev: np.ndarray, q: int) -> np.ndarray:
        """Class-matched random control (protocol section 7): the reference strategy's class counts of round r,
        drawn at random within each class. The reference is the finished core run of the same seed."""
        ref, ref_arm = Path(self.cfg.paths.reference_run), reference_arm(arm)
        info = json.loads((ref / ref_arm / f"result_r{r}.json").read_text(encoding="utf-8"))
        reference = np.load(ref / ref_arm / f"labelled_r{r}.npy")
        labels = self.index.frame["label"].to_numpy()
        if (info["seed"], info["n_labelled"], len(reference)) != (self.cfg.seed, self.budgets[r], self.budgets[r]):
            raise RuntimeError(f"{ref / ref_arm} round {r} is not seed {self.cfg.seed} with {self.budgets[r]} buildings")
        if info["destroyed_in_labelled"] != int((labels[reference] == 3).sum()):
            raise RuntimeError(f"building ids of {ref} do not match this building index")
        if r == 1 and not np.array_equal(np.load(ref / SHARED / "labelled_r0.npy"), labelled_prev):
            raise RuntimeError(f"round 0 differs from the one of {ref}")
        need = matched_counts(labels, reference, labelled_prev)
        if need.sum() != q:
            raise RuntimeError(f"round {r}: the reference added {need.sum()} buildings, the budget says {q}")
        return select_matched(self.pool_ids, labels, labelled_prev, need, matched_rng(self.cfg.seed, r, arm))

    def _stratified_query(self, model, r: int, labelled_prev: np.ndarray, q: int) -> np.ndarray:
        """Random within the strata of the current model's building prediction (protocol section 7). The stratum
        sizes are written before the labelled set, so a resumed round that skips selection still has them."""
        scores = pool_pass(model, self.store, self.index, self.device, features=False, amp=self.cfg.amp_pool,
                           workers=self.cfg.workers)
        unl = ~np.isin(scores.ids, labelled_prev)
        predicted = self.aggregator.labels(scores.mean[unl], scores.votes[unl])
        query = select_stratified(scores.ids[unl], predicted, q, query_rng(self.cfg.seed, r))
        high = int((predicted >= 2).sum())
        write_json(self._file(STRATIFIED, "strata", r, "json"),
                   {"round": r, "unlabelled": int(unl.sum()), "predicted_damage": high,
                    "query_size": q, "query_from_damage": min(-(-q // 2), high)})   # those picks come first
        return query

    def _n_samples(self, n_labelled: int) -> int:
        """Training samples of a round: S = min(cap, E * N_L) in whole batches (protocol section 3)."""
        return round_samples(n_labelled, self.cfg.epochs, self.cfg.cap, self.cfg.batch)

    def _train(self, arm: str, r: int, labelled: np.ndarray, model, opt, scaler, partial: Path) -> dict:
        cfg = self.cfg
        rows = self.index.frame.loc[labelled]
        n_samples = self._n_samples(len(labelled))
        plan = make_plan(rows, n_samples, plan_rng(cfg.train_seed, r), source_tiles=self.source_tiles,
                         rho=cfg.rho, crop=cfg.crop, tile_size=cfg.tile_size)
        opened = rows.groupby("tile").ann_id.apply(frozenset).to_dict()
        source_store = TileStore(Path(cfg.paths.source_data)) if cfg.rho > 0 else None
        dataset = PlannedCrops(self.store, plan, opened, cfg.background, cfg.crop, source_store)
        total = n_samples // cfg.batch
        start = 0
        if partial.exists():
            start, extra = load_state(partial, model, opt, scaler, self._np_rng)
            if extra != {"arm": arm, "round": r}:
                raise RuntimeError(f"{partial} belongs to {extra}")
        else:
            torch.manual_seed(int(np.random.SeedSequence([cfg.train_seed, r]).generate_state(1)[0]))

        def on_batch(done: int, _loss: float) -> None:
            if done % cfg.checkpoint_every == 0 and done < total:
                save_state(partial, model, opt, scaler, done, self._np_rng, {"arm": arm, "round": r})
            if self.after_batch is not None:
                self.after_batch(arm, r, done)

        stats = train_on_plan(model, self.loss_fn, opt, scaler, dataset, self.device, amp=cfg.amp_train,
                              batch=cfg.batch, start_batch=start, workers=cfg.workers, on_batch=on_batch)
        # a resumed round logs only the batches after start_batch
        write_json(self._file(arm, "train_log", r, "json"),
                   {"start_batch": start, **{k: stats[k] for k in ("batches", "loss_mean", "loss_last", "finite", "loss_curve")}})
        return {**stats, "total_batches": total, "n_samples": n_samples}

    def _labelled_fit(self, arm: str, r: int, model, labelled: np.ndarray) -> dict:
        """Generalisation check: test metrics on the labelled tiles' opened and never-opened buildings (no augmentation). Decides nothing."""
        t0 = time.perf_counter()
        rows = self.index.frame.loc[labelled]
        opened = set(zip(rows.tile.tolist(), rows.ann_id.tolist()))
        res = evaluate(model, self.store, sorted(set(rows.tile)), self.manifest, self.device,
                       amp=self.cfg.amp_eval, workers=self.cfg.workers, log_every=0)
        tile_rows, fit = res.buildings, {}
        for kind, is_opened in (("labelled", True), ("unopened", False)):
            res.buildings = [b for b in tile_rows if ((b[0], b[1]) in opened) is is_opened]
            pd.DataFrame(res.buildings, columns=BUILDING_COLUMNS).to_csv(self._file(arm, f"{kind}_buildings", r, "csv"), index=False)
            metrics = res.building_metrics(POOL, self.aggregator)
            fit.update({f"{kind}_{k}": metrics[k] for k in FIT_KEYS})
        return {**fit, "labelled_eval_seconds": round(time.perf_counter() - t0, 1)}

    def _evaluate(self, arm: str, r: int, model, labelled_prev: np.ndarray, train_seconds: float,
                  select_seconds: float) -> None:
        cfg = self.cfg
        labelled = np.load(self._file(arm, "labelled", r, "npy"))
        t0 = time.perf_counter()
        res = evaluate(model, self.store, self.manifest.tiles(TEST), self.manifest, self.device,
                       amp=cfg.amp_eval, workers=cfg.workers, log_every=0)
        pd.DataFrame([b for b in res.buildings if b[3] == TEST], columns=BUILDING_COLUMNS).to_csv(
            self._file(arm, "test_buildings", r, "csv"), index=False)
        metrics = res.building_metrics(TEST, self.aggregator)
        labels = self.index.frame["label"].to_numpy()
        query = labelled[len(labelled_prev):] if r else np.empty(0, np.int64)
        eval_seconds = round(time.perf_counter() - t0, 1)
        fit = self._labelled_fit(arm, r, model, labelled)
        write_json(self._file(arm, "result", r, "json"), {
            "run_id": cfg.run_id, "experiment": cfg.experiment, "arm": arm, "seed": cfg.seed, "round": r,
            "n_labelled": int(len(labelled)), "train_samples": self._n_samples(len(labelled)),
            "epochs": cfg.epochs, "rho": cfg.rho, "background": cfg.background, "aggregation": cfg.aggregation,
            "loss_weighted": cfg.loss_class_weights is not None, "lr": cfg.lr,
            "config_hash": cfg.config_hash(), **{k: self.env.get(k) for k in
                                                ("git_commit", "git_dirty", "manifest_sha256", "bright_commit", "torch", "gpu")},
            "status": "done", **metrics,
            "miou_test": float(res.pixel_by_split[TEST].miou()) if TEST in res.pixel_by_split else None,
            "destroyed_in_labelled": int((labels[labelled] == 3).sum()), "query_size": int(len(query)),
            "query_destroyed": int((labels[query] == 3).sum()), "select_seconds": round(float(select_seconds), 1),
            "train_seconds": round(float(train_seconds), 1),
            "eval_seconds": eval_seconds, **fit})
