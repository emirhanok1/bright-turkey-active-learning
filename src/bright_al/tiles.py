"""BRIGHT tile files: directory layout, reading and model input preprocessing."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
from PIL import Image

from .footprints import TileLabels, load_tile_labels

# ImageNet statistics on the 0-255 scale, as in BRIGHT dataset/imutils.py normalize_img
MEAN = np.array([123.675, 116.28, 103.53], dtype=np.float32)
STD = np.array([58.395, 57.12, 57.375], dtype=np.float32)

_LAYOUT = {
    "pre": ("pre-event", "_pre_disaster.tif"),
    "post": ("post-event", "_post_disaster.tif"),
    "target": ("target", "_building_damage.tif"),
    "labels": ("target_instance_level", "_instance_damage.json"),
}


@dataclass(frozen=True)
class TileStore:
    """Tiles laid out as BRIGHT expects: pre-event/, post-event/, target/, target_instance_level/."""
    root: Path

    def path(self, kind: str, tile_id: str) -> Path:
        folder, suffix = _LAYOUT[kind]
        return Path(self.root) / folder / f"{tile_id}{suffix}"

    # np.array (not np.asarray): PIL buffers are read-only, and torch.from_numpy warns on read-only arrays
    def pre(self, tile_id: str) -> np.ndarray:
        """Optical image, (H, W, 3) uint8."""
        return np.array(Image.open(self.path("pre", tile_id)))[..., :3]

    def post(self, tile_id: str) -> np.ndarray:
        """SAR amplitude, (H, W) uint8."""
        return np.array(Image.open(self.path("post", tile_id)))

    def target(self, tile_id: str) -> np.ndarray:
        """Pixel labels 0-3, (H, W) uint8."""
        return np.array(Image.open(self.path("target", tile_id)))

    def labels(self, tile_id: str) -> TileLabels:
        return load_tile_labels(self.path("labels", tile_id))

    def has_labels(self, tile_id: str) -> bool:
        return self.path("labels", tile_id).exists()

    def tile_ids(self, event: str) -> list[str]:
        """Tiles of an event that have pixel labels."""
        folder, suffix = _LAYOUT["target"]
        return sorted(p.name[:-len(suffix)] for p in (Path(self.root) / folder).glob(f"{event}_*{suffix}"))


def model_inputs(pre: np.ndarray, post: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """BRIGHT preprocessing: float32, SAR repeated to 3 channels, ImageNet normalisation, channels first."""
    pre = (pre.astype(np.float32) - MEAN) / STD
    post = (np.repeat(post[..., None], 3, axis=-1).astype(np.float32) - MEAN) / STD
    return np.ascontiguousarray(pre.transpose(2, 0, 1)), np.ascontiguousarray(post.transpose(2, 0, 1))
