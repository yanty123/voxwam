"""Causal 3D Occupancy VAE (spatial 8x, temporal 1x, 19-class strict19, 16-ch latent).

Inference-only clean implementation preserving exact checkpoint state_dict keys.
"""
from __future__ import annotations

from dataclasses import dataclass

import torch
from torch import nn
import torch.nn.functional as F

from voxwam.taxonomy import ROBOT_CHANNEL_INDEX

ARCHITECTURE = "wan_inspired_occ_spatial8_causal_residual_v2"


@dataclass
class VAEOutput:
    logits: torch.Tensor
    latent: torch.Tensor
    mean: torch.Tensor
    logvar: torch.Tensor
    padding_zyx: tuple[int, int, int]


class ChannelRMSNorm(nn.Module):
    def __init__(self, channels: int) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.ones(channels))

    def forward(self, value: torch.Tensor) -> torch.Tensor:
        return F.rms_norm(value.movedim(1, -1), (len(self.weight),), self.weight, eps=1e-6).movedim(-1, 1)


class ResBlock3D(nn.Module):
    def __init__(self, in_channels: int, out_channels: int) -> None:
        super().__init__()
        self.norm1 = ChannelRMSNorm(in_channels)
        self.conv1 = nn.Conv3d(in_channels, out_channels, 3, padding=1)
        self.norm2 = ChannelRMSNorm(out_channels)
        self.conv2 = nn.Conv3d(out_channels, out_channels, 3, padding=1)
        self.skip = nn.Identity() if in_channels == out_channels else nn.Conv3d(in_channels, out_channels, 1)

    def forward(self, value: torch.Tensor) -> torch.Tensor:
        result = self.conv1(F.silu(self.norm1(value)))
        return self.skip(value) + self.conv2(F.silu(self.norm2(result)))


class SpatialAttention(nn.Module):
    def __init__(self, channels: int) -> None:
        super().__init__()
        self.norm = ChannelRMSNorm(channels)
        self.qkv = nn.Conv3d(channels, 3 * channels, 1)
        self.projection = nn.Conv3d(channels, channels, 1)

    def forward(self, value: torch.Tensor) -> torch.Tensor:
        b, c, z, y, x = value.shape
        q, k, v = self.qkv(self.norm(value)).reshape(b, 3, c, -1).unbind(1)
        q, k, v = (item.transpose(1, 2)[:, None] for item in (q, k, v))
        attended = F.scaled_dot_product_attention(q, k, v, dropout_p=0.0)
        attended = attended[:, 0].transpose(1, 2).reshape(b, c, z, y, x)
        return value + self.projection(attended)


class AvgDownXYZ(nn.Module):
    def __init__(self, in_channels: int, out_channels: int, factor: int = 2) -> None:
        super().__init__()
        packed_channels = in_channels * (factor ** 3)
        if factor < 1 or packed_channels % out_channels:
            raise ValueError("Spatial offsets and input channels must group into output channels")
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.factor = factor
        self.group_size = packed_channels // out_channels

    def forward(self, value: torch.Tensor) -> torch.Tensor:
        b, c, z, y, x = value.shape
        f = self.factor
        value = value.reshape(b, c, z // f, f, y // f, f, x // f, f)
        value = value.permute(0, 1, 3, 5, 7, 2, 4, 6).contiguous()
        return value.reshape(b, self.out_channels, self.group_size, z // f, y // f, x // f).mean(2)


class DupUpXYZ(nn.Module):
    def __init__(self, in_channels: int, out_channels: int, factor: int = 2) -> None:
        super().__init__()
        expanded_channels = out_channels * (factor ** 3)
        if factor < 1 or expanded_channels % in_channels:
            raise ValueError("Input channels must divide expanded spatial/channel layout")
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.factor = factor
        self.repeats = expanded_channels // in_channels

    def forward(self, value: torch.Tensor) -> torch.Tensor:
        b, _, z, y, x = value.shape
        f = self.factor
        value = value.repeat_interleave(self.repeats, dim=1)
        value = value.reshape(b, self.out_channels, f, f, f, z, y, x)
        return value.permute(0, 1, 5, 2, 6, 3, 7, 4).contiguous().reshape(b, self.out_channels, z * f, y * f, x * f)


class DownResidualXYZ(nn.Module):
    def __init__(self, in_channels: int, out_channels: int, *, downsample: bool = True) -> None:
        super().__init__()
        self.residual = nn.Sequential(ResBlock3D(in_channels, out_channels), ResBlock3D(out_channels, out_channels))
        self.downsample = nn.Conv3d(out_channels, out_channels, 3, stride=2) if downsample else nn.Identity()
        self.shortcut = AvgDownXYZ(in_channels, out_channels, 2 if downsample else 1)
        self.resizes = downsample

    def forward(self, value: torch.Tensor) -> torch.Tensor:
        main = self.residual(value)
        if self.resizes:
            main = F.pad(main, (0, 1, 0, 1, 0, 1))
        return self.downsample(main) + self.shortcut(value)


class UpResidualXYZ(nn.Module):
    def __init__(self, in_channels: int, out_channels: int, *, upsample: bool = True) -> None:
        super().__init__()
        self.residual = nn.Sequential(
            ResBlock3D(in_channels, out_channels),
            ResBlock3D(out_channels, out_channels),
            ResBlock3D(out_channels, out_channels),
        )
        self.upsample = nn.Conv3d(out_channels, out_channels, 3, padding=1) if upsample else nn.Identity()
        self.shortcut = DupUpXYZ(in_channels, out_channels) if upsample else None

    def forward(self, value: torch.Tensor) -> torch.Tensor:
        main = self.residual(value)
        if self.shortcut is None:
            return main
        main = F.interpolate(main.float(), scale_factor=2, mode="nearest-exact").to(main.dtype)
        return self.upsample(main) + self.shortcut(value)


class CausalTemporalResidual(nn.Module):
    """Two causal 3-tap temporal convolutions at bottleneck resolution (receptive field = 5 frames)."""

    context_frames = 5

    def __init__(self, channels: int) -> None:
        super().__init__()
        self.norm1 = ChannelRMSNorm(channels)
        self.norm2 = ChannelRMSNorm(channels)
        self.conv1 = nn.Conv1d(channels, channels, 3)
        self.conv2 = nn.Conv1d(channels, channels, 3)

    @staticmethod
    def temporal(conv: nn.Conv1d, value: torch.Tensor) -> torch.Tensor:
        b, c, t, z, y, x = value.shape
        seq = value.permute(0, 3, 4, 5, 1, 2).reshape(b * z * y * x, c, t)
        seq = conv(F.pad(seq, (2, 0)))
        return seq.reshape(b, z, y, x, c, t).permute(0, 4, 5, 1, 2, 3)

    def forward(self, value: torch.Tensor) -> torch.Tensor:
        result = self.temporal(self.conv1, F.silu(self.norm1(value)))
        return value + self.temporal(self.conv2, F.silu(self.norm2(result)))


class UnifiedSemanticVAE(nn.Module):
    """Spatial-8x / Temporal-1x causal 3D semantic occupancy VAE."""

    def __init__(self, *, mode: str = "coarse19", base_channels: int = 96, latent_channels: int = 16) -> None:
        super().__init__()
        if mode != "coarse19":
            raise ValueError(f"Only strict19 ('coarse19') mode is supported, got {mode!r}")
        self.mode = mode
        self.input_channels = 19
        self.output_channels = 19
        self.base_channels = int(base_channels)
        self.latent_channels = int(latent_channels)
        self.downsample_factor = 8

        widths = [self.base_channels * m for m in (1, 2, 4, 4)]
        self.encoder_in = nn.Conv3d(19, widths[0], 3, padding=1)
        self.encoder = nn.ModuleList()
        current = widths[0]
        for level, width in enumerate(widths):
            self.encoder.append(DownResidualXYZ(current, width, downsample=level < 3))
            current = width
        self.encoder_mid = nn.ModuleList([ResBlock3D(current, current), SpatialAttention(current), ResBlock3D(current, current)])
        self.encoder_temporal = CausalTemporalResidual(current)
        self.encoder_norm = ChannelRMSNorm(current)
        self.to_moments = nn.Conv3d(current, 2 * self.latent_channels, 3, padding=1)
        self.quant_conv = nn.Conv3d(2 * self.latent_channels, 2 * self.latent_channels, 1)

        self.post_quant_conv = nn.Conv3d(self.latent_channels, self.latent_channels, 1)
        self.decoder_in = nn.Conv3d(self.latent_channels, widths[-1], 3, padding=1)
        self.decoder_mid = nn.ModuleList([ResBlock3D(current, current), SpatialAttention(current), ResBlock3D(current, current)])
        self.decoder_temporal = CausalTemporalResidual(current)
        self.decoder = nn.ModuleList()
        for level in range(3, -1, -1):
            self.decoder.append(UpResidualXYZ(current, widths[level], upsample=level > 0))
            current = widths[level]
        self.decoder_norm = ChannelRMSNorm(current)
        self.decoder_out = nn.Conv3d(current, 19, 3, padding=1)

    @staticmethod
    def _unfold(value: torch.Tensor, b: int, t: int) -> torch.Tensor:
        return value.reshape(b, t, value.shape[1], *value.shape[-3:]).permute(0, 2, 1, 3, 4, 5)

    @staticmethod
    def _fold(value: torch.Tensor) -> torch.Tensor:
        b, c, t, z, y, x = value.shape
        return value.permute(0, 2, 1, 3, 4, 5).reshape(b * t, c, z, y, x)

    def encode(self, occupancy: torch.Tensor, *, sample: bool = False) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, tuple[int, int, int]]:
        if occupancy.ndim != 6 or occupancy.shape[1] != 19:
            raise ValueError(f"Expected occupancy [B, 19, T, Z, Y, X], got {tuple(occupancy.shape)}")
        b, _, t, z, y, x = occupancy.shape
        frames = self._fold(occupancy)
        padding = tuple((-size) % 8 for size in (z, y, x))
        frames = F.pad(frames, (0, padding[2], 0, padding[1], 0, padding[0]))
        value = self.encoder_in(frames)
        for layer in (*self.encoder, *self.encoder_mid):
            value = layer(value)
        value = self.encoder_temporal(self._unfold(value, b, t))
        value = self._fold(value)
        moments = self.quant_conv(self.to_moments(F.silu(self.encoder_norm(value))))
        mean, logvar = moments.chunk(2, 1)
        logvar = logvar.clamp(-20.0, 10.0)
        latent = mean + torch.randn_like(mean) * torch.exp(0.5 * logvar) if sample else mean
        return (self._unfold(latent, b, t), self._unfold(mean, b, t), self._unfold(logvar, b, t), padding)

    def decode(self, latent: torch.Tensor, *, output_shape_zyx: tuple[int, int, int] = (88, 72, 64)) -> torch.Tensor:
        if latent.ndim != 6 or latent.shape[1] != self.latent_channels:
            raise ValueError(f"Expected latent [B, {self.latent_channels}, T, Z, Y, X], got {tuple(latent.shape)}")
        b, _, t, _, _, _ = latent.shape
        value = self.decoder_in(self.post_quant_conv(self._fold(latent)))
        for layer in self.decoder_mid:
            value = layer(value)
        value = self.decoder_temporal(self._unfold(value, b, t))
        value = self._fold(value)
        for layer in self.decoder:
            value = layer(value)
        value = self.decoder_out(F.silu(self.decoder_norm(value)))
        oz, oy, ox = output_shape_zyx
        return self._unfold(value[..., :oz, :oy, :ox], b, t)

    def forward(self, occupancy: torch.Tensor, *, sample: bool = False) -> VAEOutput:
        latent, mean, logvar, padding = self.encode(occupancy, sample=sample)
        logits = self.decode(latent, output_shape_zyx=tuple(occupancy.shape[-3:]))
        return VAEOutput(logits=logits, latent=latent, mean=mean, logvar=logvar, padding_zyx=padding)


@torch.inference_mode()
def encode_frames(vae: UnifiedSemanticVAE, occupancy: torch.Tensor) -> torch.Tensor:
    """Deterministic posterior-mean causal encoding of [B, 19, T, Z, Y, X] -> [B, 16, T, 11, 9, 8] FP32."""
    dtype = torch.get_autocast_dtype(occupancy.device.type) if torch.is_autocast_enabled(occupancy.device.type) else torch.float32
    return vae.encode(occupancy.to(dtype=dtype), sample=False)[1].float()


def extract_robot_volume(occupancy: torch.Tensor) -> torch.Tensor:
    """Keep only robot channel (index 3) zero-padded to strict19 for shared VAE encoding."""
    robot = torch.zeros_like(occupancy)
    robot[:, ROBOT_CHANNEL_INDEX : ROBOT_CHANNEL_INDEX + 1] = occupancy[:, ROBOT_CHANNEL_INDEX : ROBOT_CHANNEL_INDEX + 1]
    return robot


@torch.inference_mode()
def encode_scene_and_robot(
    vae: UnifiedSemanticVAE,
    occupancy: torch.Tensor,
    mean: torch.Tensor,
    std: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Encode current occupancy into normalized scene latent + raw-scale robot-only latent."""
    scene_raw = encode_frames(vae, occupancy)
    robot_raw = encode_frames(vae, extract_robot_volume(occupancy))
    return (scene_raw - mean) / std, robot_raw


@torch.inference_mode()
def decode_forecast(
    vae: UnifiedSemanticVAE,
    history_raw_latent: torch.Tensor,
    future_raw_latent: torch.Tensor,
    output_shape_zyx: tuple[int, int, int] = (88, 72, 64),
    threshold: float = 0.5,
) -> torch.Tensor:
    """Joint causal decode with H1 prefix, returning predicted boolean future occupancy [B, 19, F, Z, Y, X]."""
    seq = torch.cat((history_raw_latent, future_raw_latent), dim=2)
    logits = vae.decode(seq, output_shape_zyx=output_shape_zyx)
    return logits[:, :, 1:].float().sigmoid() >= threshold
