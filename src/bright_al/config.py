"""Run configuration (one YAML file per run). P1 decisions have no defaults, so they must be written explicitly."""
from __future__ import annotations

import hashlib
import json
import math
from dataclasses import asdict, dataclass, field, fields
from pathlib import Path

import yaml

from .aggregation import METHODS, Aggregator
from .masks import BACKGROUND_MODES
from .selection import ARMS, MATCHED

DEFAULT_LR = 1e-4   # BRIGHT's AdamW learning rate, constant (no scheduler)


@dataclass(frozen=True)
class Paths:
    data: str                      # BRIGHT layout: pre-event/, post-event/, target/, target_instance_level/
    bright_root: str               # BRIGHT checkout at models.BRIGHT_COMMIT
    manifest: str                  # splits/split_manifest.csv (its .sha256 next to it)
    init_checkpoint: str           # zero-shot model of the target event
    out: str                       # runs are written to out/<run_id>/
    source_tiles: str | None = None  # text file, one source-event tile id per line (rho > 0)
    source_data: str | None = None   # dataset holding those tiles (rho > 0), e.g. the sources dataset
    reference_run: str | None = None  # finished core run of the same seed whose selections matched arms copy


@dataclass(frozen=True)
class RunConfig:
    experiment: str
    seed: int                      # query seed s; training seed = 100 + s
    arms: tuple[str, ...]
    epochs: int                    # E (P1)
    rho: float                     # share of source-event samples (P1)
    background: str                # "include" | "ignore" (P1)
    aggregation: str               # "mean" | "majority" | "weighted" (P1)
    loss_class_weights: tuple[float, float, float, float] | None  # damage CE weights, classes 0-3, or null (P1)
    paths: Paths
    arch: str = "damageformer"
    class_weights: tuple[float, float, float] | None = None
    budgets_pct: tuple[float, ...] = (1, 2, 3, 4, 5)
    budgets_abs: tuple[int, ...] | None = None  # labelled buildings per round; replaces budgets_pct (Noto proxy)
    cap: int = 20_000
    batch: int = 4
    crop: int = 640
    tile_size: int = 1024
    amp_train: bool = True
    amp_pool: bool = True
    amp_eval: bool = False
    workers: int = 2
    checkpoint_every: int = 500    # batches between mid-round checkpoints
    lr: float = DEFAULT_LR         # AdamW learning rate; P1 chose 1e-5 (9 Nov), so Türkiye runs pass lr=1e-5 explicitly
    run_id: str = field(default="")

    def __post_init__(self):
        bad = [a for a in self.arms if a not in ARMS]
        if bad or not self.arms:
            raise ValueError(f"arms must be a non-empty subset of {ARMS}, got {self.arms}")
        if set(self.arms) & set(MATCHED) and not self.paths.reference_run:
            raise ValueError("matched arms need paths.reference_run")
        if self.background not in BACKGROUND_MODES or self.aggregation not in METHODS:
            raise ValueError("unknown background or aggregation")
        Aggregator(self.aggregation, self.class_weights)  # validates the weights / method pairing
        w = self.loss_class_weights
        if w is not None and (len(w) != 4 or not all(math.isfinite(x) and x > 0 for x in w)):
            raise ValueError("loss_class_weights must be null or four positive numbers")
        for name in ("budgets_pct", "budgets_abs"):
            b = getattr(self, name)
            if b is not None and (list(b) != sorted(set(b)) or len(b) < 2 or b[0] <= 0):
                raise ValueError(f"{name} must be positive and strictly increasing, at least two values")
        if not 0 <= self.rho <= 1 or (self.rho > 0 and not (self.paths.source_tiles and self.paths.source_data)):
            raise ValueError("rho must be in [0, 1]; rho > 0 needs paths.source_tiles and paths.source_data")
        if self.epochs < 1 or self.batch < 1 or self.crop > self.tile_size:
            raise ValueError("invalid epochs, batch or crop")
        if not (math.isfinite(self.lr) and self.lr > 0):
            raise ValueError("lr must be a positive number")
        if not self.run_id:
            object.__setattr__(self, "run_id", f"{self.experiment}_s{self.seed}")

    @property
    def train_seed(self) -> int:
        return 100 + self.seed

    def budgets(self, n_pool: int) -> list[int]:
        """Labelled buildings after each round: budgets_abs if given, else round(k / 100 * N_P)."""
        budgets = list(self.budgets_abs) if self.budgets_abs else [round(k / 100 * n_pool) for k in self.budgets_pct]
        if budgets[-1] > n_pool:
            raise ValueError(f"budget {budgets[-1]} exceeds the pool of {n_pool} buildings")
        return budgets

    def config_hash(self) -> str:
        """SHA-256 over the settings that change results (not paths, workers or the run id)."""
        d = {k: v for k, v in asdict(self).items() if k not in ("paths", "workers", "run_id", "checkpoint_every")}
        if d["lr"] == DEFAULT_LR:
            del d["lr"]                # runs from before the lr setting keep their hash
        return hashlib.sha256(json.dumps(d, sort_keys=True, default=list).encode()).hexdigest()

    @classmethod
    def from_dict(cls, d: dict) -> "RunConfig":
        known = {f.name for f in fields(cls)}
        unknown = set(d) - known
        if unknown:
            raise ValueError(f"unknown config keys: {sorted(unknown)}")
        d = dict(d)
        d["paths"] = Paths(**d["paths"])
        for key in ("arms", "budgets_pct", "budgets_abs", "class_weights", "loss_class_weights"):
            if d.get(key) is not None:
                d[key] = tuple(d[key])
        return cls(**d)

    @classmethod
    def load(cls, path: str | Path) -> "RunConfig":
        return cls.from_dict(yaml.safe_load(Path(path).read_text(encoding="utf-8")))
