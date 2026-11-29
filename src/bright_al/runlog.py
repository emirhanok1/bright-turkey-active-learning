"""Run records: environment, per-round result files and experiments.csv (ROADMAP section 8, protocol section 10)."""
from __future__ import annotations

import json
import os
import subprocess
import sys
import time
from pathlib import Path

import pandas as pd
import torch

from .models import BRIGHT_COMMIT

EXPERIMENT_COLUMNS = (
    "run_id", "experiment", "arm", "seed", "round", "n_labelled", "train_samples", "epochs", "rho", "background",
    "aggregation", "loss_weighted", "lr", "config_hash", "git_commit", "git_dirty", "manifest_sha256", "bright_commit", "torch", "gpu",
    "status", "recall_destroyed", "precision_destroyed", "f1_destroyed", "recall_damaged", "recall_intact",
    "macro_f1", "miou_test", "destroyed_in_labelled", "query_size", "query_destroyed", "select_seconds",
    "train_seconds", "eval_seconds", "labelled_recall_destroyed", "labelled_recall_damaged", "labelled_macro_f1",
    "unopened_recall_destroyed", "unopened_recall_damaged", "unopened_macro_f1", "labelled_eval_seconds")


def git_state(repo: str | Path) -> tuple[str, bool]:
    """(commit, has uncommitted changes); ("unknown", False) outside a git checkout."""
    try:
        commit = subprocess.run(["git", "-C", str(repo), "rev-parse", "HEAD"], capture_output=True, text=True,
                                check=True).stdout.strip()
        dirty = bool(subprocess.run(["git", "-C", str(repo), "status", "--porcelain"], capture_output=True,
                                    text=True, check=True).stdout.strip())
        return commit, dirty
    except (OSError, subprocess.CalledProcessError):
        return "unknown", False


def environment(repo: str | Path, manifest_sha256: str) -> dict:
    commit, dirty = git_state(repo)
    gpu = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu"
    return {"git_commit": commit, "git_dirty": dirty, "manifest_sha256": manifest_sha256,
            "bright_commit": BRIGHT_COMMIT, "torch": torch.__version__, "gpu": gpu,
            "python": sys.version.split()[0]}


def write_json(path: Path, obj: dict) -> None:
    """Atomic write: a reader never sees half a result file. The temporary name is per process, so two arms of one
    run starting together (both write config.json) cannot replace each other's temporary file."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f"{path.name}.{os.getpid()}.tmp")
    tmp.write_text(json.dumps(obj, indent=2), encoding="utf-8")
    os.replace(tmp, path)


def rebuild_experiments(out: Path) -> pd.DataFrame:
    """experiments.csv regenerated from every result file under out/, so resumed runs never duplicate rows.

    Result files are the source of truth. Concurrent runs can overwrite each other's summary with an older one, so a
    session rebuilds it once after its runs end; a summary that cannot be written never stops a run.
    """
    rows = [json.loads(p.read_text(encoding="utf-8")) for p in sorted(Path(out).glob("*/*/result_r*.json"))]
    frame = pd.DataFrame(rows).reindex(columns=EXPERIMENT_COLUMNS)
    if len(frame):
        frame = frame.sort_values(["run_id", "arm", "round"], kind="stable")
    tmp = Path(out) / f"experiments.csv.{os.getpid()}.tmp"
    frame.to_csv(tmp, index=False)
    for attempt in range(5):
        try:
            os.replace(tmp, Path(out) / "experiments.csv")
            return frame
        except PermissionError:                              # Windows: another run is replacing the same file
            time.sleep(0.2 * (attempt + 1))
    tmp.unlink(missing_ok=True)
    return frame
