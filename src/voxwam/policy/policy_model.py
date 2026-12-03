"""VoxWAM Occupancy-Native WAM Policy: Pre-RoPE observation memory + 384->768 volumetric bridge.

Single clean inference class preserving exact checkpoint state_dict keys for both
Route B (discrete 3D field) and Route C (discrete 3D field + pooled 2 cm perception features).
"""
from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass

import torch
from torch import nn
from torch.nn import functional as F

from voxwam.policy.action_head import UNITASActionHead
from voxwam.world_model.context_encoder import WanContextEncoder
from voxwam.world_model.dit_4d import WanSpacetimeDiT


@dataclass
class LayerCache:
    action_key: torch.Tensor   # [B, N_obs, 768] pre-RoPE K
    action_value: torch.Tensor # [B, N_obs, 768] raw V
    world_key: torch.Tensor    # [B, H, N_clean, head_dim] post-RoPE K
    world_value: torch.Tensor  # [B, H, N_clean, head_dim]


@dataclass
class CleanCache:
    layers: list[LayerCache]
    observation_mask: torch.Tensor
    clean_mask: torch.Tensor
    shape_zyx: tuple[int, int, int]
    clean_hidden: torch.Tensor
    context: torch.Tensor | None
    context_mask: torch.Tensor | None


class VoxWAMPolicyModel(nn.Module):
    """Single-prefill, future-decoding-free world-action manipulation policy."""

    def __init__(
        self,
        base_model: WanSpacetimeDiT,
        visual_encoder: nn.Module,
        *,
        context_encoder: WanContextEncoder | None = None,
        context_enabled: bool = True,
        clean_modulation: str = "zero_embedding",
        feature_route: str = "C",
        action_dim: int = 384,
        action_heads: int = 6,
        history_latent_dim: int = 256,
    ) -> None:
        super().__init__()
        if feature_route not in ("B", "C"):
            raise ValueError(f"feature_route must be 'B' or 'C', got {feature_route!r}")
        self.base_model = base_model
        self.visual_encoder = visual_encoder
        self.context_encoder = context_encoder
        self.context_enabled = bool(context_enabled)
        self.clean_modulation = clean_modulation
        self.feature_route = feature_route

        width = base_model.hidden_dim
        self.history_adapter = nn.Sequential(nn.LayerNorm(history_latent_dim), nn.Linear(history_latent_dim, width))
        self.history_type = nn.Parameter(torch.empty(width))
        self.action_head = UNITASActionHead(width, action_dim, base_model.depth, action_heads)
        if feature_route == "C":
            self.spatial_feature_adapter = nn.Sequential(nn.LayerNorm(384), nn.Linear(384, width))

    def _phase(self, coordinates: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        phase = (coordinates.float()[..., None] * self.base_model.rope.inverse_frequency[None, None, None]).flatten(-2)
        return phase.cos(), phase.sin()

    def _coordinates(self, batch: int, shape: tuple[int, int, int], device: torch.device, times: torch.Tensor) -> torch.Tensor:
        z, y, x = shape
        zz, yy, xx = torch.meshgrid(*(torch.arange(n, device=device, dtype=torch.float32) for n in shape), indexing="ij")
        spatial = torch.stack((zz, yy, xx), -1).reshape(1, 1, z * y * x, 3).expand(batch, times.shape[1], -1, -1)
        temporal = (times / self.base_model.rope.time_unit_s)[:, :, None, None].expand(-1, -1, z * y * x, 1)
        return torch.cat((temporal, spatial), -1).reshape(batch, -1, 4)

    @staticmethod
    def _apply_rope(value: torch.Tensor, phases: tuple[torch.Tensor, torch.Tensor]) -> torch.Tensor:
        cosine, sine = phases
        dtype = value.dtype
        with torch.autocast(value.device.type, enabled=False):
            a, b = value.float().reshape(*value.shape[:-1], -1, 2).unbind(-1)
            out = torch.stack((a * cosine[:, None] - b * sine[:, None], a * sine[:, None] + b * cosine[:, None]), -1).flatten(-2)
        return out.to(dtype)

    def _project(self, latent: torch.Tensor, robot: torch.Tensor, indicator: int = 0) -> torch.Tensor:
        base = self.base_model
        tokens = latent.permute(0, 2, 3, 4, 5, 1).flatten(1, 4)
        value = base.input_projection(tokens).float()
        rtokens = robot.permute(0, 2, 3, 4, 5, 1).flatten(1, 4)
        value = value + base.robot_condition_projection(base.robot_condition_norm(rtokens)).float()
        value = value + base._absolute_xyz(latent.shape[-3:], latent.device).repeat(latent.shape[2], 1)[None]
        return value + base.history_indicator.weight[indicator][None, None]

    def _visual_memory(self, visual_inputs, visual_observation, *, batch: int, device: torch.device):
        obs = self.visual_encoder(visual_inputs) if visual_observation is None else visual_observation
        tokens = obs["tokens"] if isinstance(obs, Mapping) else obs.tokens
        mask = obs["mask"] if isinstance(obs, Mapping) else obs.mask
        xyz = obs["xyz"] if isinstance(obs, Mapping) else obs.xyz
        spatial = obs["spatial_mask"] if isinstance(obs, Mapping) else obs.spatial_mask
        clean_xyz = xyz.masked_fill(~spatial[..., None], 0.0).float()
        metric_idx = (clean_xyz - torch.tensor(self.base_model.grid_min_xyz, device=device)) / self.base_model.latent_stride_m - 0.5
        coords = torch.cat((torch.zeros_like(clean_xyz[..., :1]), metric_idx.flip(-1)), -1).masked_fill(~spatial[..., None], 0.0)
        return tokens.masked_fill(~mask[..., None], 0.0).float(), mask, coords

    def _clean_block(self, block, value, modulation, cosine, sine, valid, context, context_mask):
        shift, scale, gate, fshift, fscale, fgate = (modulation.float() + block.modulation.float()).unbind(1)
        source = block.self_norm(value).float() * (1.0 + scale[:, None]) + shift[:, None]
        attn = block.self_attention
        q = attn._heads(attn.norm_q(attn.q(source)))
        action_k = attn._heads(attn.norm_k(attn.k(source)))  # Pre-RoPE K for action expert
        v = attn._heads(attn.v(source))
        q = self._apply_rope(q, (cosine, sine))
        world_k = self._apply_rope(action_k, (cosine, sine))
        attended = F.scaled_dot_product_attention(q, world_k, v, attn_mask=valid[:, None, None, :])
        out = attn.o(attended.transpose(1, 2).reshape_as(value))
        after_self = value.float() + out.float() * gate[:, None]
        if context is not None:
            after_self = after_self + block.cross_attention(block.cross_norm(after_self), context=context, key_mask=context_mask).float()
        feed = block.ffn(block.ffn_norm(after_self).float() * (1.0 + fscale[:, None]) + fshift[:, None])
        value = (after_self + feed.float() * fgate[:, None]).masked_fill(~valid[..., None], 0.0)
        return value, action_k, world_k, v

    @torch.inference_mode()
    def prefill(
        self,
        current_latent: torch.Tensor,
        *,
        current_robot_latent: torch.Tensor,
        spatial_features: torch.Tensor | None = None,
        history_latents: torch.Tensor | None = None,
        history_xyz: torch.Tensor | None = None,
        history_valid: torch.Tensor | None = None,
        visual_inputs: Mapping | None = None,
        visual_observation=None,
        condition_inputs: Mapping | None = None,
        condition_tokens: torch.Tensor | None = None,
        condition_mask: torch.Tensor | None = None,
    ) -> CleanCache:
        base = self.base_model
        b = current_latent.shape[0]
        shape = tuple(current_latent.shape[-3:])
        occ = self._project(current_latent, current_robot_latent, 0)
        if self.feature_route == "C" and spatial_features is not None:
            sp_tokens = spatial_features.permute(0, 2, 3, 4, 1).flatten(1, 3).float()
            occ = occ + self.spatial_feature_adapter(sp_tokens).float()

        context, context_mask = None, None
        if self.context_enabled:
            if condition_inputs is not None and self.context_encoder is not None:
                enc = self.context_encoder(condition_inputs)
                condition_tokens, condition_mask = enc.tokens, enc.mask
            if condition_tokens is not None and condition_mask is not None:
                context = condition_tokens.masked_fill(~condition_mask[..., None], 0.0)
                context_mask = condition_mask

        occ_coords = self._coordinates(b, shape, occ.device, occ.new_zeros(b, 1).float())
        visual, visual_mask, visual_coords = self._visual_memory(visual_inputs, visual_observation, batch=b, device=occ.device)
        occ_mask = torch.ones(occ.shape[:2], device=occ.device, dtype=torch.bool)
        value = torch.cat((visual, occ), 1)
        coords = torch.cat((visual_coords, occ_coords), 1)
        obs_mask = torch.cat((visual_mask, occ_mask), 1)
        obs_count = value.shape[1]
        valid = obs_mask

        if history_latents is not None and history_xyz is not None and history_valid is not None:
            hv = history_valid.bool()
            clean_h = history_latents.masked_fill(~hv[..., None], 0.0)
            hist = (self.history_adapter(clean_h).float() + self.history_type[None, None]).masked_fill(~hv[..., None], 0.0)
            xyz = history_xyz.masked_fill(~hv[..., None], 0.0).float()
            m_idx = (xyz - torch.tensor(base.grid_min_xyz, device=value.device)) / base.latent_stride_m - 0.5
            h_coords = torch.cat((torch.zeros_like(xyz[..., :1]), m_idx.flip(-1)), -1)
            value = torch.cat((value, hist), 1)
            coords = torch.cat((coords, h_coords), 1)
            valid = torch.cat((obs_mask, hv), 1)

        with torch.autocast(value.device.type, enabled=False):
            if self.clean_modulation == "zero_embedding":
                modulation = base.time_projection(value.new_zeros(b, base.hidden_dim).float()).reshape(b, 6, base.hidden_dim)
            else:
                modulation = value.new_zeros(b, 6, base.hidden_dim)

        cosine, sine = self._phase(coords)
        layers = []
        for block in base.blocks:
            value, action_k, world_k, v = self._clean_block(block, value, modulation, cosine, sine, valid, context, context_mask)
            layers.append(
                LayerCache(
                    action_k[:, :, :obs_count].transpose(1, 2).flatten(2),
                    v[:, :, :obs_count].transpose(1, 2).flatten(2),
                    world_k,
                    v,
                )
            )
        return CleanCache(layers, obs_mask, valid, shape, value, context, context_mask)

    @torch.inference_mode()
    def action_velocity(self, noisy_actions, gamma, *, state, action_times, cache: CleanCache, action_valid):
        return self.action_head(noisy_actions, gamma, state=state, action_times=action_times, cache=cache, action_valid=action_valid)

    @torch.inference_mode()
    def sample_actions(
        self,
        *,
        state: torch.Tensor,
        action_times: torch.Tensor,
        cache: CleanCache,
        action_valid: torch.Tensor,
        euler_steps: int = 10,
        seed: int = 42,
    ) -> torch.Tensor:
        gen = torch.Generator(device=state.device).manual_seed(int(seed))
        action = torch.randn(action_valid.shape, device=state.device, dtype=torch.float32, generator=gen) * action_valid
        for step in range(euler_steps):
            gamma = torch.full((state.shape[0],), step / euler_steps, device=state.device, dtype=torch.float32)
            vel = self.action_velocity(action, gamma, state=state, action_times=action_times, cache=cache, action_valid=action_valid)
            action = (action + vel.float() / euler_steps) * action_valid
        return action
