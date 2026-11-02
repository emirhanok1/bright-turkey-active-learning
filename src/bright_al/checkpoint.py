"""Resumable training state: atomic writes and a payload that loads with torch.load(weights_only=True)."""
from __future__ import annotations

import os
import random
from pathlib import Path

import numpy as np
import torch


def rng_state(np_rng: np.random.Generator) -> dict:
    # numpy keeps its state as plain ints via the Generator API; np.random.get_state() would need unsafe globals
    state = {"torch": torch.get_rng_state(), "python": random.getstate(), "numpy": np_rng.bit_generator.state}
    if torch.cuda.is_available():
        state["cuda"] = torch.cuda.get_rng_state_all()
    return state


def restore_rng(state: dict, np_rng: np.random.Generator) -> None:
    torch.set_rng_state(state["torch"])
    random.setstate(state["python"])
    np_rng.bit_generator.state = state["numpy"]
    if "cuda" in state and torch.cuda.is_available():
        torch.cuda.set_rng_state_all(state["cuda"])


def save_state(path: str | Path, model, optimizer, scaler, step: int, np_rng: np.random.Generator,
               extra: dict | None = None) -> None:
    """Write to a temporary file, then rename, so an interrupted save never leaves a half file."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {"model": model.state_dict(), "optimizer": optimizer.state_dict(), "scaler": scaler.state_dict(),
               "step": int(step), "rng": rng_state(np_rng), "extra": extra or {}}
    tmp = path.with_name(path.name + ".tmp")
    torch.save(payload, tmp)
    os.replace(tmp, path)


def load_state(path: str | Path, model, optimizer, scaler, np_rng: np.random.Generator) -> tuple[int, dict]:
    payload = torch.load(path, map_location="cpu", weights_only=True)
    model.load_state_dict(payload["model"])
    optimizer.load_state_dict(payload["optimizer"])
    scaler.load_state_dict(payload["scaler"])
    restore_rng(payload["rng"], np_rng)
    return payload["step"], payload["extra"]
