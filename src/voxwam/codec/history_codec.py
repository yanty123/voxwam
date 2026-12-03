"""Frozen continuous-time point-history codec (FlowChunkCodec) and online history buffer."""
from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
from safetensors.torch import load_file
import torch
from torch import nn


class SiLUMLP(nn.Module):
    def __init__(self, in_channels: int, out_channels: int, mlp_ratio: int = 4) -> None:
        super().__init__()
        hidden = int(in_channels * mlp_ratio)
        self.mlp = nn.Sequential(
            nn.Linear(in_channels, hidden),
            nn.SiLU(),
            nn.LayerNorm(hidden),
            nn.Linear(hidden, out_channels),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.mlp(x)


class FlowChunkCodec(nn.Module):
    """Continuous-time encoder/decoder for point-wise trajectory chunks."""

    def __init__(self, hidden_size: int = 256, coord_dim: int = 3, mlp_ratio: int = 4) -> None:
        super().__init__()
        self.hidden_size = int(hidden_size)
        self.coord_dim = int(coord_dim)
        self.input_proj = SiLUMLP(coord_dim, hidden_size, mlp_ratio)
        self.encoded_time_mlp = SiLUMLP(hidden_size, hidden_size * 2, mlp_ratio)
        self.decoded_time_mlp = SiLUMLP(hidden_size, hidden_size * 2, mlp_ratio)
        self.output_proj = SiLUMLP(hidden_size, coord_dim, mlp_ratio)


class FrozenUnitasHistory(nn.Module):
    """Frozen point-history encoder preserving exact latent_mean/std normalization in FP32."""

    def __init__(
        self,
        codec_state: dict[str, torch.Tensor] | None = None,
        latent_mean: torch.Tensor | None = None,
        latent_std: torch.Tensor | None = None,
        *,
        max_time: float = 3.0,
    ) -> None:
        super().__init__()
        self.codec = FlowChunkCodec(256)
        if codec_state is not None:
            self.codec.load_state_dict(codec_state, strict=True)
        self.codec.eval().requires_grad_(False)
        mean_t = torch.zeros(256) if latent_mean is None else torch.as_tensor(latent_mean).float()
        std_t = torch.ones(256) if latent_std is None else torch.as_tensor(latent_std).float()
        self.register_buffer("latent_mean", mean_t)
        self.register_buffer("latent_std", std_t)
        self.max_time = float(max_time)

    @classmethod
    def from_pretrained(cls, path: str | Path) -> "FrozenUnitasHistory":
        p = Path(path)
        if p.is_dir():
            cfg = json.loads((p / "config.json").read_text(encoding="utf-8"))
            state = load_file(str(p / "model.safetensors"), device="cpu")
            codec_state = {k.removeprefix("codec."): v for k, v in state.items() if k.startswith("codec.")}
            return cls(
                codec_state=codec_state,
                latent_mean=state["latent_mean"],
                latent_std=state["latent_std"],
                max_time=float(cfg.get("max_time", 3.0)),
            )
        obj = torch.load(p, map_location="cpu", weights_only=False)
        return cls(obj["codec"], obj["latent_mean"], obj["latent_std"], max_time=float(obj["max_time"]))

    def train(self, mode: bool = True):
        super().train(False)
        return self

    @torch.inference_mode()
    def forward(
        self,
        current_xyz: torch.Tensor,
        past_xyz: torch.Tensor,
        history_times: torch.Tensor,
        history_valid: torch.Tensor,
        point_valid: torch.Tensor | None = None,
    ) -> dict[str, torch.Tensor]:
        """Encode measured past trajectories: [B,N,3], [B,N,H,3], [B,H] (<0 s), [B,H]."""
        b, n, _ = current_xyz.shape
        valid = history_valid.bool()
        if point_valid is None:
            point_valid = torch.ones((b, n), device=current_xyz.device, dtype=torch.bool)
        times = history_times.float()
        active = point_valid.bool() & valid.any(1, keepdim=True)
        with torch.autocast(device_type=current_xyz.device.type, enabled=False):
            powers = torch.arange(256, device=times.device, dtype=torch.float32) / 256.0
            basis = -torch.sin((times.abs() / self.max_time).clamp_min(1e-6)[..., None].pow(powers) * (math.pi / 2.0))
            scale, shift = self.codec.encoded_time_mlp(basis).chunk(2, -1)
            delta = torch.nan_to_num(current_xyz.float()[:, :, None, :] - past_xyz.float()).transpose(1, 2)
            value = self.codec.input_proj(delta)
            value = value * (1.0 + scale[:, :, None, :]) + shift[:, :, None, :]
            value = value * valid[:, :, None, None]
            encoded = value.sum(1) / valid.sum(1).clamp_min(1).float().sqrt()[:, None, None]
            latent = (encoded - self.latent_mean[None, None, :]) / self.latent_std.clamp_min(1e-5)[None, None, :]
            latent = torch.where(active[..., None], latent, torch.zeros_like(latent))
        return {
            "history_latents": latent,
            "history_xyz": torch.where(point_valid[..., None], current_xyz, torch.zeros_like(current_xyz)),
            "history_valid": active,
        }


class MeasuredHistory:
    """Sliding buffer for online executed gripper/keypoint 3D trajectories."""

    def __init__(self, max_steps: int = 20) -> None:
        self.max_steps = int(max_steps)
        self.records: list[tuple[float, np.ndarray]] = []

    def reset(self) -> None:
        self.records.clear()

    def observe(self, timestamp: float, current_xyz: np.ndarray) -> None:
        t = float(timestamp)
        points = np.asarray(current_xyz, dtype=np.float32)
        if self.records and t <= self.records[-1][0]:
            raise ValueError("Observation timestamp must strictly increase")
        self.records.append((t, points.copy()))
        self.records = self.records[-(self.max_steps + 1) :]

    def to_tensors(self, device: torch.device | str = "cpu") -> dict[str, torch.Tensor]:
        if not self.records:
            raise ValueError("At least one observation is required before querying history")
        now, current = self.records[-1]
        past = self.records[:-1]
        h = self.max_steps
        n = len(current)
        xyz = np.broadcast_to(current[:, None, :], (n, h, 3)).copy()
        valid = np.zeros(h, dtype=bool)
        times = np.arange(-h, 0, dtype=np.float32) * 0.05
        for i, (t, p) in enumerate(past, start=h - len(past)):
            xyz[:, i] = p
            times[i] = t - now
            valid[i] = True
        return {
            "current_xyz": torch.from_numpy(current)[None].to(device),
            "past_xyz": torch.from_numpy(xyz)[None].to(device),
            "history_times": torch.from_numpy(times)[None].to(device),
            "history_valid": torch.from_numpy(valid)[None].to(device),
            "point_valid": torch.ones((1, n), dtype=torch.bool, device=device),
        }
