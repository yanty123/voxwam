"""16-layer width-384 embodiment-masked flow-matching action expert."""
from __future__ import annotations

import math

import torch
from torch import nn
from torch.nn import functional as F


def timestep_embedding(t: torch.Tensor, dim: int) -> torch.Tensor:
    half = dim // 2
    freq = torch.exp(-math.log(10000.0) * torch.arange(half, device=t.device).float() / half)
    args = t.float()[:, None] * freq[None]
    return torch.cat((args.cos(), args.sin()), -1)


class PhysicalTimeEmbedding(nn.Module):
    def __init__(self, dim: int, maximum_seconds: float = 3.0) -> None:
        super().__init__()
        self.maximum_seconds = float(maximum_seconds)
        self.register_buffer("powers", torch.arange(dim).float() / dim, persistent=False)
        self.mlp = nn.Sequential(nn.Linear(dim, 2 * dim), nn.SiLU(), nn.LayerNorm(2 * dim), nn.Linear(2 * dim, 2 * dim))

    def forward(self, times: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        basis = torch.sin((times.float() / self.maximum_seconds).clamp_min(1e-6)[..., None].pow(self.powers) * (math.pi / 2.0))
        return self.mlp(basis).chunk(2, -1)


class ActionBlock(nn.Module):
    def __init__(self, dim: int, world_dim: int, heads: int, mlp_ratio: float = 4.0, dropout: float = 0.1) -> None:
        super().__init__()
        self.dim = int(dim)
        self.heads = int(heads)
        self.head_dim = self.dim // self.heads
        self.norm1 = nn.LayerNorm(dim, elementwise_affine=False)
        self.norm2 = nn.LayerNorm(dim, elementwise_affine=False)
        self.qkv = nn.Linear(dim, 3 * dim)
        self.out_proj = nn.Linear(dim, dim)
        self.main_k_proj = nn.Linear(world_dim, dim)
        self.main_v_proj = nn.Linear(world_dim, dim)
        self.dropout = float(dropout)
        self.mlp = nn.Sequential(
            nn.Linear(dim, int(dim * mlp_ratio)),
            nn.GELU(approximate="tanh"),
            nn.Dropout(dropout),
            nn.Linear(int(dim * mlp_ratio), dim),
            nn.Dropout(dropout),
        )
        self.adaLN_modulation = nn.Sequential(nn.SiLU(), nn.Linear(dim, 6 * dim))

    def _heads(self, value: torch.Tensor) -> torch.Tensor:
        return value.reshape(value.shape[0], value.shape[1], self.heads, self.head_dim).transpose(1, 2)

    def forward(self, state, action, condition, key, value, main_mask, state_mask, action_mask):
        x = torch.cat((state, action), 1)
        mod = self.adaLN_modulation(condition)
        mod = torch.cat((mod[:, :1], mod[:, 1:2].expand(-1, action.shape[1], -1)), 1)
        shift, scale, gate, fshift, fscale, fgate = mod.chunk(6, -1)
        a = self.norm1(x) * (1.0 + scale) + shift
        q, k, v = self.qkv(a).reshape(a.shape[0], a.shape[1], 3, self.heads, self.head_dim).permute(2, 0, 3, 1, 4).unbind(0)
        mk, mv = self._heads(self.main_k_proj(key)), self._heads(self.main_v_proj(value))
        sk, sv = torch.cat((mk, k[:, :, :1]), 2), torch.cat((mv, v[:, :, :1]), 2)
        sm = torch.cat((main_mask, state_mask), 1)
        am = torch.cat((sm, action_mask), 1)
        state_attn = F.scaled_dot_product_attention(q[:, :, :1], sk, sv, attn_mask=sm[:, None, None], dropout_p=0.0)
        act_attn = F.scaled_dot_product_attention(q[:, :, 1:], torch.cat((mk, k), 2), torch.cat((mv, v), 2), attn_mask=am[:, None, None], dropout_p=0.0)
        out = torch.cat((state_attn, act_attn), 2).transpose(1, 2).reshape_as(x)
        x = x + gate * self.out_proj(out)
        x = x + fgate * self.mlp(self.norm2(x) * (1.0 + fscale) + fshift)
        mask = torch.cat((state_mask, action_mask), 1)
        x = x.masked_fill(~mask[..., None], 0.0)
        return x[:, :1], x[:, 1:]


class UNITASActionHead(nn.Module):
    """16-layer width-384 action DiT reading pre-RoPE clean observation K/V memory."""

    def __init__(
        self,
        world_dim: int = 768,
        dim: int = 384,
        depth: int = 16,
        heads: int = 6,
        time_dim: int = 256,
        max_prediction_time: float = 3.0,
    ) -> None:
        super().__init__()
        self.time_dim = int(time_dim)
        self.input_proj = nn.Linear(20, dim)
        self.state_projector = nn.Sequential(nn.Linear(20, dim), nn.SiLU(), nn.LayerNorm(dim), nn.Linear(dim, dim))
        self.time_embedding = PhysicalTimeEmbedding(dim, max_prediction_time)
        self.timestep_mlp = nn.Sequential(nn.Linear(time_dim, dim), nn.SiLU(), nn.LayerNorm(dim), nn.Linear(dim, dim))
        self.blocks = nn.ModuleList(ActionBlock(dim, world_dim, heads) for _ in range(depth))
        self.output_head = nn.Sequential(nn.LayerNorm(dim), nn.Linear(dim, 20))

    def forward(self, noisy_actions, gamma, *, state, action_times, cache, action_valid):
        b, h, _ = noisy_actions.shape
        token_mask = action_valid.any(-1)
        arm_presence = action_valid.reshape(b, h, 2, 10).any(dim=(1, 3))
        arm_valid = arm_presence[..., None].expand(-1, -1, 10).reshape(b, 20)
        action = self.input_proj(noisy_actions.masked_fill(~action_valid, 0.0))
        scale, shift = self.time_embedding(action_times.masked_fill(~token_mask, 0.0))
        action = (action * (1.0 + scale) + shift).masked_fill(~token_mask[..., None], 0.0)
        state_hidden = self.state_projector(state.masked_fill(~arm_valid, 0.0))[:, None]
        state_mask = arm_valid.any(-1, keepdim=True)
        denoise = self.timestep_mlp(timestep_embedding(gamma * 1000.0, self.time_dim))
        condition = torch.stack((torch.zeros_like(denoise), denoise), 1)
        for block, layer in zip(self.blocks, cache.layers):
            state_hidden, action = block(
                state_hidden, action, condition, layer.action_key, layer.action_value, cache.observation_mask, state_mask, token_mask
            )
        return self.output_head(action).masked_fill(~action_valid, 0.0)
