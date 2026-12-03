"""4D Spatiotemporal Occupancy DiT (VoxWAM-WM core) with physical 4-axis TZYX RoPE.

Inference-only implementation preserving exact checkpoint state_dict keys.
"""
from __future__ import annotations

from contextlib import nullcontext
import math
from typing import NamedTuple

import torch
from torch import nn
from torch.nn import functional as F


def _fp32(device: torch.device):
    return torch.autocast(device.type, enabled=False) if device.type in ("cpu", "cuda") else nullcontext()


class FP32RMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-6, affine: bool = True) -> None:
        super().__init__()
        self.dim = int(dim)
        self.eps = float(eps)
        self.weight = nn.Parameter(torch.ones(dim)) if affine else None

    def forward(self, value: torch.Tensor) -> torch.Tensor:
        with _fp32(value.device):
            out = value.float() * torch.rsqrt(value.float().square().mean(-1, keepdim=True) + self.eps)
            if self.weight is not None:
                out = out * self.weight.float()
        return out.to(value.dtype)


class FP32LayerNorm(nn.LayerNorm):
    def __init__(self, dim: int, *, affine: bool = False, eps: float = 1e-6) -> None:
        super().__init__(dim, eps=eps, elementwise_affine=affine)

    def forward(self, value: torch.Tensor) -> torch.Tensor:
        with _fp32(value.device):
            out = F.layer_norm(
                value.float(),
                self.normalized_shape,
                None if self.weight is None else self.weight.float(),
                None if self.bias is None else self.bias.float(),
                self.eps,
            )
        return out.to(value.dtype)


class FourAxisRoPE(nn.Module):
    """Independent rotary frequency banks for physical time (s) and latent Z, Y, X."""

    def __init__(self, head_dim: int, *, theta: float = 10000.0, time_unit_s: float = 0.1) -> None:
        super().__init__()
        if head_dim <= 0 or head_dim % 8:
            raise ValueError("Four-axis RoPE requires head_dim divisible by 8")
        self.head_dim = int(head_dim)
        self.time_unit_s = float(time_unit_s)
        pairs = head_dim // 8
        self.register_buffer("inverse_frequency", theta ** (-torch.arange(pairs, dtype=torch.float32) / pairs), persistent=False)

    def coordinates(self, frame_times: torch.Tensor, shape_zyx: tuple[int, int, int]) -> torch.Tensor:
        elapsed = (frame_times - frame_times[:, :1]).float()
        z, y, x = map(int, shape_zyx)
        zz, yy, xx = torch.meshgrid(*(torch.arange(n, device=frame_times.device, dtype=torch.float32) for n in (z, y, x)), indexing="ij")
        spatial = torch.stack((zz, yy, xx), -1).reshape(1, 1, z * y * x, 3).expand(frame_times.shape[0], frame_times.shape[1], -1, -1)
        temporal = (elapsed / self.time_unit_s)[:, :, None, None].expand(-1, -1, z * y * x, 1)
        return torch.cat((temporal, spatial), -1).reshape(frame_times.shape[0], -1, 4)

    def phases(self, frame_times: torch.Tensor, shape_zyx: tuple[int, int, int]) -> tuple[torch.Tensor, torch.Tensor]:
        with _fp32(frame_times.device):
            phase = (self.coordinates(frame_times, shape_zyx)[..., None] * self.inverse_frequency.float()[None, None, None, :]).flatten(-2)
            return phase.cos(), phase.sin()

    @staticmethod
    def apply(value: torch.Tensor, phases: tuple[torch.Tensor, torch.Tensor]) -> torch.Tensor:
        cosine, sine = phases
        with _fp32(value.device):
            a, b = value.float().reshape(*value.shape[:-1], -1, 2).unbind(-1)
            c, s = cosine[:, None], sine[:, None]
            rotated = torch.stack((a * c - b * s, a * s + b * c), -1).flatten(-2)
        return rotated.to(value.dtype)


class QKNormAttention(nn.Module):
    def __init__(self, dim: int, heads: int) -> None:
        super().__init__()
        self.dim = int(dim)
        self.heads = int(heads)
        self.head_dim = self.dim // self.heads
        self.q = nn.Linear(dim, dim)
        self.k = nn.Linear(dim, dim)
        self.v = nn.Linear(dim, dim)
        self.o = nn.Linear(dim, dim)
        self.norm_q = FP32RMSNorm(dim)
        self.norm_k = FP32RMSNorm(dim)

    def _heads(self, value: torch.Tensor) -> torch.Tensor:
        return value.reshape(value.shape[0], value.shape[1], self.heads, self.head_dim).transpose(1, 2)

    def forward(
        self,
        query: torch.Tensor,
        *,
        context: torch.Tensor | None = None,
        key_mask: torch.Tensor | None = None,
        phases: tuple[torch.Tensor, torch.Tensor] | None = None,
    ) -> torch.Tensor:
        src = query if context is None else context
        q = self._heads(self.norm_q(self.q(query)))
        k = self._heads(self.norm_k(self.k(src)))
        v = self._heads(self.v(src))
        if phases is not None:
            q = FourAxisRoPE.apply(q, phases)
            k = FourAxisRoPE.apply(k, phases)
        mask = None if key_mask is None else key_mask[:, None, None, :]
        out = F.scaled_dot_product_attention(q, k, v, attn_mask=mask, dropout_p=0.0, is_causal=False)
        return self.o(out.transpose(1, 2).reshape(query.shape[0], query.shape[1], self.dim))


class WanSpacetimeBlock(nn.Module):
    def __init__(self, dim: int, heads: int, *, mlp_ratio: float = 4.0) -> None:
        super().__init__()
        self.self_norm = FP32LayerNorm(dim)
        self.cross_norm = FP32LayerNorm(dim, affine=True)
        self.ffn_norm = FP32LayerNorm(dim)
        self.self_attention = QKNormAttention(dim, heads)
        self.cross_attention = QKNormAttention(dim, heads)
        self.ffn = nn.Sequential(
            nn.Linear(dim, int(dim * mlp_ratio)),
            nn.GELU(approximate="tanh"),
            nn.Linear(int(dim * mlp_ratio), dim),
        )
        self.modulation = nn.Parameter(torch.randn(1, 6, dim) / math.sqrt(dim))

    def forward(
        self,
        value: torch.Tensor,
        modulation: torch.Tensor,
        condition_tokens: torch.Tensor,
        *,
        condition_mask: torch.Tensor,
        phases: tuple[torch.Tensor, torch.Tensor],
    ) -> torch.Tensor:
        with _fp32(value.device):
            self_shift, self_scale, self_gate, ffn_shift, ffn_scale, ffn_gate = (modulation.float() + self.modulation.float()).unbind(1)
            self_in = self.self_norm(value).float() * (1.0 + self_scale[:, None]) + self_shift[:, None]
        self_out = self.self_attention(self_in, phases=phases)
        with _fp32(value.device):
            after_self = value.float() + self_out.float() * self_gate[:, None]
        cross_out = self.cross_attention(self.cross_norm(after_self), context=condition_tokens, key_mask=condition_mask)
        with _fp32(value.device):
            after_cross = after_self + cross_out.float()
            ffn_in = self.ffn_norm(after_cross).float() * (1.0 + ffn_scale[:, None]) + ffn_shift[:, None]
        ffn_out = self.ffn(ffn_in)
        with _fp32(value.device):
            return after_cross + ffn_out.float() * ffn_gate[:, None]


class WorldPrediction(NamedTuple):
    velocity: torch.Tensor  # [B, 16, 8, 11, 9, 8]
    flow: torch.Tensor      # [B, 3, 8, 11, 9, 8] (16 cm physical 3D displacement in meters)
    hidden: torch.Tensor    # [B, 768, 8, 11, 9, 8]


class WanSpacetimeDiT(nn.Module):
    """16-layer width-768 4D Spatiotemporal DiT with swept robot-volume conditioning and 3D displacement head."""

    def __init__(
        self,
        latent_channels: int = 16,
        hidden_dim: int = 768,
        depth: int = 16,
        num_heads: int = 12,
        max_shape_zyx: tuple[int, int, int] = (11, 9, 8),
        mlp_ratio: float = 4.0,
        time_unit_s: float = 0.1,
        absolute_xyz_scale: float = 0.1,
        grid_min_xyz: tuple[float, float, float] = (-0.32, -0.72, -0.84),
        latent_stride_m: float = 0.16,
    ) -> None:
        super().__init__()
        self.latent_channels = int(latent_channels)
        self.hidden_dim = int(hidden_dim)
        self.depth = int(depth)
        self.num_heads = int(num_heads)
        self.max_shape_zyx = tuple(map(int, max_shape_zyx))
        self.absolute_xyz_scale = float(absolute_xyz_scale)
        self.grid_min_xyz = tuple(map(float, grid_min_xyz))
        self.latent_stride_m = float(latent_stride_m)
        self.mlp_ratio = float(mlp_ratio)

        self.input_projection = nn.Linear(latent_channels, hidden_dim)
        self.robot_condition_norm = FP32RMSNorm(latent_channels, affine=False)
        self.robot_condition_projection = nn.Linear(latent_channels, hidden_dim, bias=False)
        self.history_indicator = nn.Embedding(2, hidden_dim)
        self.timestep_embedding = nn.Sequential(nn.Linear(256, hidden_dim), nn.SiLU(), nn.Linear(hidden_dim, hidden_dim))
        self.time_projection = nn.Sequential(nn.SiLU(), nn.Linear(hidden_dim, 6 * hidden_dim))
        self.rope = FourAxisRoPE(hidden_dim // num_heads, time_unit_s=time_unit_s)
        self.blocks = nn.ModuleList(WanSpacetimeBlock(hidden_dim, num_heads, mlp_ratio=mlp_ratio) for _ in range(depth))
        self.final_norm = FP32LayerNorm(hidden_dim)
        self.head_modulation = nn.Parameter(torch.randn(1, 2, hidden_dim) / math.sqrt(hidden_dim))
        self.velocity_head = nn.Linear(hidden_dim, latent_channels)
        self.flow_head = nn.Sequential(nn.Linear(hidden_dim, hidden_dim), nn.SiLU(), nn.Linear(hidden_dim, 3))

        self.register_buffer("time_frequency", 10000.0 ** (-torch.arange(128, dtype=torch.float32) / 128.0), persistent=False)
        abs_freq = math.ceil(hidden_dim / 6)
        self.register_buffer("absolute_frequency", 10000.0 ** (-torch.arange(abs_freq, dtype=torch.float32) / abs_freq), persistent=False)

    def _absolute_xyz(self, shape_zyx: tuple[int, int, int], device: torch.device) -> torch.Tensor:
        with _fp32(device):
            zz, yy, xx = torch.meshgrid(*(torch.arange(n, device=device, dtype=torch.float32) for n in shape_zyx), indexing="ij")
            idx = torch.stack((xx, yy, zz), -1).reshape(-1, 3)
            metric = (idx + 0.5) * self.latent_stride_m + torch.tensor(self.grid_min_xyz, device=device)
            phase = metric[..., None] / self.latent_stride_m * self.absolute_frequency.float()[None, None, :]
            feats = torch.cat((phase.sin(), phase.cos()), -1).flatten(-2)[..., : self.hidden_dim]
            feats = feats * torch.rsqrt(feats.square().mean(-1, keepdim=True) + 1e-6)
            return feats * self.absolute_xyz_scale

    def forward(
        self,
        noisy_future: torch.Tensor,
        timestep: torch.Tensor,
        *,
        history: torch.Tensor,
        condition_tokens: torch.Tensor,
        condition_mask: torch.Tensor,
        frame_times: torch.Tensor,
        robot_condition: torch.Tensor,
    ) -> WorldPrediction:
        b, ch, frames, z, y, x = noisy_future.shape
        context = condition_tokens.masked_fill(~condition_mask[..., None], 0.0)
        value = torch.cat((history, noisy_future), dim=2).permute(0, 2, 3, 4, 5, 1).reshape(b, (1 + frames) * z * y * x, ch)
        value = self.input_projection(value).float()
        rob_tokens = robot_condition.permute(0, 2, 3, 4, 5, 1).reshape(b, (1 + frames) * z * y * x, ch)
        value = value + self.robot_condition_projection(self.robot_condition_norm(rob_tokens)).float()

        indicator = torch.ones(1 + frames, dtype=torch.long, device=value.device)
        indicator[0] = 0
        value = value + self._absolute_xyz((z, y, x), value.device).repeat(1 + frames, 1)[None]
        value = value + self.history_indicator(indicator).repeat_interleave(z * y * x, 0)[None]

        with _fp32(value.device):
            phases_t = timestep.float()[:, None] * self.time_frequency.float()[None]
            time_emb = self.timestep_embedding(torch.cat((phases_t.cos(), phases_t.sin()), -1).float())
            modulation = self.time_projection(time_emb).reshape(b, 6, self.hidden_dim)

        rotary_phases = self.rope.phases(frame_times, (z, y, x))
        for block in self.blocks:
            value = block(value, modulation, context, condition_mask=condition_mask, phases=rotary_phases)

        value = value.reshape(b, 1 + frames, z * y * x, self.hidden_dim)[:, 1:]
        with _fp32(value.device):
            shift, scale = (time_emb[:, None, :] + self.head_modulation.float()).unbind(1)
            hidden = self.final_norm(value).float() * (1.0 + scale[:, None, None]) + shift[:, None, None]
            velocity = self.velocity_head(hidden)
        flow_feat = self.flow_head[1](self.flow_head[0](hidden))
        with _fp32(value.device):
            flow = self.flow_head[-1](flow_feat.float())

        velocity = velocity.reshape(b, frames, z, y, x, ch).permute(0, 5, 1, 2, 3, 4).contiguous()
        flow = flow.reshape(b, frames, z, y, x, 3).permute(0, 5, 1, 2, 3, 4).contiguous()
        hidden = hidden.reshape(b, frames, z, y, x, self.hidden_dim).permute(0, 5, 1, 2, 3, 4).contiguous()
        return WorldPrediction(velocity=velocity, flow=flow, hidden=hidden)
