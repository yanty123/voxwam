"""Grid conventions, strict19 physical semantic taxonomy, and latent statistics helpers."""
from __future__ import annotations

from dataclasses import dataclass
import json
from pathlib import Path
from typing import Any

import torch

STRICT19_NAMES: tuple[str, ...] = (
    "unknown",
    "support",
    "room_structure",
    "robot",
    "bottle_can",
    "open_vessel",
    "flat_support",
    "storage_container",
    "food",
    "packaged_goods",
    "tool",
    "electronics",
    "appliance",
    "furniture",
    "toy_block",
    "footwear",
    "publication",
    "signage",
    "hygiene",
)

STRICT19_RGB: tuple[tuple[float, float, float], ...] = (
    (0.64, 0.70, 0.78),
    (0.27, 0.33, 0.42),
    (0.19, 0.24, 0.31),
    (0.22, 0.62, 0.98),
    (0.97, 0.44, 0.32),
    (0.98, 0.73, 0.18),
    (0.16, 0.82, 0.68),
    (0.62, 0.47, 0.96),
    (0.95, 0.56, 0.22),
    (0.94, 0.36, 0.64),
    (0.20, 0.80, 0.42),
    (0.24, 0.78, 0.94),
    (0.85, 0.45, 0.88),
    (0.76, 0.58, 0.38),
    (0.96, 0.28, 0.34),
    (0.46, 0.84, 0.30),
    (0.38, 0.55, 0.98),
    (0.98, 0.85, 0.32),
    (0.36, 0.90, 0.80),
)

ROBOT_CHANNEL_INDEX = 3
OBJECT_CHANNEL_SLICE = slice(4, 19)


@dataclass(frozen=True)
class WorkspaceGrid:
    shape_zyx: tuple[int, int, int] = (88, 72, 64)
    minimum_xyz: tuple[float, float, float] = (-0.32, -0.72, -0.84)
    maximum_xyz: tuple[float, float, float] = (0.96, 0.72, 0.92)
    voxel_size_m: float = 0.02
    latent_stride_m: float = 0.16
    spatial_downsample_factor: int = 8
    semantic_channels: int = 19

    @property
    def latent_shape_zyx(self) -> tuple[int, int, int]:
        r = self.spatial_downsample_factor
        return (self.shape_zyx[0] // r, self.shape_zyx[1] // r, self.shape_zyx[2] // r)

    def to_dict(self) -> dict[str, Any]:
        return {
            "shape_zyx": list(self.shape_zyx),
            "minimum_xyz": list(self.minimum_xyz),
            "maximum_xyz": list(self.maximum_xyz),
            "voxel_size_m": self.voxel_size_m,
            "latent_stride_m": self.latent_stride_m,
            "grid_frame": "robot_reference_t0",
        }


def load_latent_stats(path: str | Path, device: torch.device | str = "cpu") -> tuple[torch.Tensor, torch.Tensor, dict[str, Any]]:
    """Load 16-channel train-only scene normalization statistics for the causal 3D VAE."""
    payload = json.loads(Path(path).read_text(encoding="utf-8"))
    mean = torch.tensor(payload["mean"], dtype=torch.float32, device=device)
    std = torch.tensor(payload["std"], dtype=torch.float32, device=device)
    if mean.shape != (16,) or std.shape != (16,):
        raise ValueError(f"Expected 16-channel latent mean/std, got {tuple(mean.shape)} / {tuple(std.shape)}")
    if not bool(torch.isfinite(mean).all()) or not bool(torch.isfinite(std).all()) or not bool((std > 0).all()):
        raise ValueError("Latent mean must be finite and std must be strictly positive")
    return mean.view(1, 16, 1, 1, 1, 1), std.view(1, 16, 1, 1, 1, 1), payload
