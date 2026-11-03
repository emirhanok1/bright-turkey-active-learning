"""Damage models from the pinned BRIGHT code base behind one interface, plus BRIGHT's training loss."""
from __future__ import annotations

import importlib.util
from pathlib import Path
from types import ModuleType

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

BRIGHT_REPO = "https://github.com/ChenHongruixuan/BRIGHT.git"
BRIGHT_COMMIT = "59269142f3a3550320513e362692732f46486985"
N_CLASSES = 4
IGNORE = 255
FEATURE_LAYER = "fusion_layer_3"   # DamageFormer: last block before the damage classifier clf_2
FEATURE_CHANNELS, FEATURE_STRIDE = 256, 4


def _load_module(path: Path, name: str) -> ModuleType:
    """Import a BRIGHT source file by path, without touching sys.path."""
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class DamageNet(nn.Module):
    """forward(pre, post) -> {"dam": (B, 4, H, W) logits[, "loc": (B, 2, H, W) logits]}."""

    def __init__(self, net: nn.Module):
        super().__init__()
        self.net = net


class DamageFormerNet(DamageNet):
    def forward(self, pre: torch.Tensor, post: torch.Tensor) -> dict:
        loc, dam = self.net(pre, post)
        return {"loc": loc, "dam": dam}


class UNetNet(DamageNet):
    def forward(self, pre: torch.Tensor, post: torch.Tensor) -> dict:
        return {"dam": self.net(torch.cat([pre, post], dim=1))}


def _damageformer(model_dir: Path) -> DamageNet:
    import torchvision

    module = _load_module(model_dir / "DamageFormer.py", "bright_damageformer")
    # BRIGHT passes the weights enum class, which torchvision treats as legacy pretrained=True and downloads
    # ImageNet weights. A strict checkpoint load overwrites every weight anyway, so build without them.
    module.swin_t = lambda *args, **kwargs: torchvision.models.swin_t(weights=None)
    return DamageFormerNet(module.DamageFormer())


def _unet(model_dir: Path) -> DamageNet:
    module = _load_module(model_dir / "UNet.py", "bright_unet")
    return UNetNet(module.UNet(in_channels=6, num_classes=N_CLASSES))


BUILDERS = {"damageformer": _damageformer, "unet": _unet}


def build(arch: str, bright_root: str | Path) -> DamageNet:
    return BUILDERS[arch](Path(bright_root) / "bda_benchmark" / "model")


class FeatureTap:
    """Context manager that keeps the output of one named submodule of model.net during forward passes."""

    def __init__(self, model: DamageNet, layer: str = FEATURE_LAYER):
        self.module = getattr(model.net, layer)
        self.output: torch.Tensor | None = None

    def __enter__(self) -> "FeatureTap":
        self._handle = self.module.register_forward_hook(lambda _m, _i, out: setattr(self, "output", out))
        return self

    def __exit__(self, *exc) -> None:
        self._handle.remove()


def load_checkpoint(model: DamageNet, path: str | Path) -> None:
    """Load a BRIGHT state_dict strictly: every key and shape must match."""
    model.net.load_state_dict(torch.load(path, map_location="cpu", weights_only=True), strict=True)


def inverse_sqrt_frequency_weights(pixel_counts) -> tuple[float, ...]:
    """Damage CE weights w_c ~ 1 / sqrt(f_c), scaled so the pixel-weighted mean weight is 1.

    CE with reduction 'mean' divides by the summed target weights, so only the ratios change the loss.
    """
    counts = np.asarray(pixel_counts, dtype=float)
    if counts.shape != (4,) or np.any(counts <= 0):
        raise ValueError("need four positive pixel counts (classes 0-3)")
    f = counts / counts.sum()
    return tuple(float(x) for x in 1 / (np.sqrt(f) * np.sqrt(f).sum()))


class BrightLoss:
    """BRIGHT recipe: CE + 0.75 Lovasz on damage, CE + 0.5 Lovasz on localisation; 255 ignored everywhere.

    BRIGHT omits ignore_index on the damage CE because its labels never contain 255; our masked labels do.
    class_weights (P1 option) weight the damage CE only; BRIGHT itself uses none.
    """

    def __init__(self, bright_root: str | Path, class_weights=None):
        self.lovasz = _load_module(Path(bright_root) / "bda_benchmark" / "util_func" / "lovasz_loss.py",
                                   "bright_lovasz").lovasz_softmax
        self.weight = None if class_weights is None else torch.tensor(class_weights, dtype=torch.float32)

    def __call__(self, out: dict, dam_target: torch.Tensor) -> torch.Tensor:
        dam = out["dam"].float()  # losses in fp32 even under autocast
        weight = None if self.weight is None else self.weight.to(dam.device)
        loss = F.cross_entropy(dam, dam_target, weight=weight, ignore_index=IGNORE) \
            + 0.75 * self.lovasz(F.softmax(dam, dim=1), dam_target, ignore=IGNORE)
        if "loc" in out:
            loc_target = torch.where(dam_target == IGNORE, dam_target, (dam_target > 0).long())
            loc = out["loc"].float()
            loss = loss + F.cross_entropy(loc, loc_target, ignore_index=IGNORE) \
                + 0.5 * self.lovasz(F.softmax(loc, dim=1), loc_target, ignore=IGNORE)
        return loss
