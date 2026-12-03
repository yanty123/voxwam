"""Multimodal geometric world-context encoder (UMT5 text + 2x16 3D-grounded RGB patches)."""
from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass

import torch
from torch import nn

POSITION_FEATURE_DIM = 27
PATCH_GRID = (4, 4)


@dataclass
class SemanticOccCondition:
    tokens: torch.Tensor
    mask: torch.Tensor


class ContextRMSNorm(nn.Module):
    """Non-affine unit-RMS normalization computed in FP32."""

    def __init__(self, eps: float = 1e-6) -> None:
        super().__init__()
        self.eps = float(eps)

    def forward(self, value: torch.Tensor) -> torch.Tensor:
        with torch.autocast(device_type=value.device.type, enabled=False):
            normed = value.float() * torch.rsqrt(value.float().square().mean(-1, keepdim=True) + self.eps)
        return normed.to(dtype=value.dtype)


class RGBPatchStem(nn.Module):
    """Convolutional stem pooling each RGB view into a 4x4 grid of patch embeddings."""

    def __init__(self, output_dim: int, width: int = 64) -> None:
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Conv2d(3, width, 5, stride=2, padding=2),
            nn.GroupNorm(8, width),
            nn.SiLU(),
            nn.Conv2d(width, width * 2, 3, stride=2, padding=1),
            nn.GroupNorm(8, width * 2),
            nn.SiLU(),
            nn.Conv2d(width * 2, width * 2, 3, stride=2, padding=1),
            nn.GroupNorm(8, width * 2),
            nn.SiLU(),
            nn.AdaptiveAvgPool2d(PATCH_GRID),
        )
        self.projection = nn.Linear(width * 2, output_dim)

    def forward(self, images: torch.Tensor) -> torch.Tensor:
        return self.projection(self.encoder(images).flatten(2).transpose(1, 2))


class WanContextEncoder(nn.Module):
    """Encodes current UMT5 text tokens and 2x16 3D-grounded RGB patch tokens for cross-attention."""

    def __init__(self, hidden_dim: int = 768, *, text_input_dim: int = 4096, rgb_width: int = 64) -> None:
        super().__init__()
        self.hidden_dim = int(hidden_dim)
        self.text_input_dim = int(text_input_dim)
        self.text_projection = nn.Sequential(
            nn.Linear(text_input_dim, hidden_dim),
            nn.GELU(approximate="tanh"),
            nn.Linear(hidden_dim, hidden_dim),
        )
        self.rgb_encoder = RGBPatchStem(hidden_dim, rgb_width)
        self.position_projection = nn.Linear(POSITION_FEATURE_DIM, hidden_dim)
        self.rgb_camera = nn.Embedding(2, hidden_dim)
        self.text_type = nn.Parameter(torch.empty(hidden_dim))
        self.rgb_current_type = nn.Parameter(torch.empty(hidden_dim))
        self.text_norm = ContextRMSNorm()
        self.rgb_norm = ContextRMSNorm()

    def forward(self, inputs: Mapping[str, torch.Tensor]) -> SemanticOccCondition:
        text = inputs["text_context"]
        text_mask = inputs["text_mask"].bool()
        text_val = self.text_projection(text.masked_fill(~text_mask[..., None], 0.0)) + self.text_type
        text_val = self.text_norm(text_val).masked_fill(~text_mask[..., None], 0.0)

        images = inputs["rgb_history"]          # [B, 2, 1, 3, H, W]
        geometry = inputs["rgb_patch_geometry"] # [B, 2, 1, 16, 27]
        valid = inputs["rgb_patch_valid"].bool() # [B, 2, 1, 16]
        b = text.shape[0]

        rgb_val = self.rgb_encoder(images.reshape(-1, *images.shape[3:])).reshape(b, 2, 1, 16, self.hidden_dim)
        rgb_val = rgb_val + self.position_projection(geometry.masked_fill(~valid[..., None], 0.0).to(dtype=rgb_val.dtype))
        rgb_val = rgb_val + self.rgb_camera.weight[None, :, None, None] + self.rgb_current_type
        rgb_val = self.rgb_norm(rgb_val).masked_fill(~valid[..., None], 0.0).reshape(b, 32, self.hidden_dim)
        rgb_mask = valid.reshape(b, 32)
        return SemanticOccCondition(tokens=torch.cat((text_val, rgb_val), 1), mask=torch.cat((text_mask, rgb_mask), 1))


class WanConditionedWorld(nn.Module):
    """Complete VoxWAM-WM wrapper pairing WanSpacetimeDiT with WanContextEncoder."""

    def __init__(self, base_model: nn.Module, *, rgb_width: int = 64, text_input_dim: int = 4096) -> None:
        super().__init__()
        self.base_model = base_model
        self.context_encoder = WanContextEncoder(base_model.hidden_dim, text_input_dim=text_input_dim, rgb_width=rgb_width)

    def forward(
        self,
        noisy_future: torch.Tensor,
        timestep: torch.Tensor,
        *,
        history: torch.Tensor,
        condition_inputs: Mapping[str, torch.Tensor] | None = None,
        condition: SemanticOccCondition | None = None,
        robot_condition: torch.Tensor,
        frame_times: torch.Tensor,
    ):
        cond = self.context_encoder(condition_inputs) if condition is None else condition
        return self.base_model(
            noisy_future,
            timestep,
            history=history,
            condition_tokens=cond.tokens,
            condition_mask=cond.mask,
            frame_times=frame_times,
            robot_condition=robot_condition,
        )
