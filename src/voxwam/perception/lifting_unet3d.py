"""Calibrated RGB-to-3D semantic occupancy frontend with depth-guided lifting and 4-crop Target-Zoom.

Inference-only implementation preserving exact checkpoint state_dict keys (including
Target-Zoom 22.5k and prototype-specialized LIBERO 27k with training-only semantic_* heads dropped).
"""
from __future__ import annotations

from dataclasses import asdict, dataclass

import torch
from torch import nn
from torch.nn import functional as F

from voxwam.perception.geometry import predicted_patch_geometry, project_workspace_points, voxel_centres


@dataclass(frozen=True)
class PerceptionConfig:
    shape_zyx: tuple[int, int, int] = (88, 72, 64)
    minimum_xyz: tuple[float, float, float] = (-0.32, -0.72, -0.84)
    voxel_size_m: float = 0.02
    query_stride: int = 2
    semantic_channels: int = 19
    prior_feature_channels: int = 1024
    rgb_channels: int = 64
    prior_channels: int = 96
    volume_channels: int = 48
    middle_channels: int = 96
    coarse_channels: int = 96
    output_channels: int = 24
    projection_chunk: int = 8192
    use_target_zoom: bool = True

    def to_dict(self) -> dict:
        return asdict(self)


def _groups(channels: int) -> int:
    return next(g for g in (8, 4, 2, 1) if channels % g == 0)


def _block2d(in_ch: int, out_ch: int, *, stride: int = 1) -> nn.Sequential:
    return nn.Sequential(
        nn.Conv2d(in_ch, out_ch, 3, padding=1, stride=stride, bias=False),
        nn.GroupNorm(_groups(out_ch), out_ch),
        nn.SiLU(),
        nn.Conv2d(out_ch, out_ch, 3, padding=1, bias=False),
        nn.GroupNorm(_groups(out_ch), out_ch),
        nn.SiLU(),
    )


def _volume_block(in_ch: int, out_ch: int, *, stride: int = 1) -> nn.Sequential:
    groups = next(g for g in (8, 4, 2, 1) if out_ch % g == 0 and out_ch // g >= 2)
    return nn.Sequential(
        nn.Conv3d(in_ch, out_ch, 3, padding=1, stride=stride, bias=False),
        nn.GroupNorm(groups, out_ch),
        nn.SiLU(),
        nn.Conv3d(out_ch, out_ch, 3, padding=1, bias=False),
        nn.GroupNorm(groups, out_ch),
        nn.SiLU(),
    )


def crop_boxes(image_hw: tuple[int, int]) -> tuple[tuple[int, int, int, int], ...]:
    h, w = image_hw
    ch, cw = round(0.6 * h), round(0.6 * w)
    return tuple((left, top, left + cw, top + ch) for top in (0, h - ch) for left in (0, w - cw))


def crop_intrinsics(intrinsics: torch.Tensor, box: tuple[int, int, int, int], image_hw: tuple[int, int]) -> torch.Tensor:
    left, top, right, bottom = box
    h, w = image_hw
    out = intrinsics.float().clone()
    out[..., 0, :] = (intrinsics[..., 0, :].float() - left * intrinsics[..., 2, :].float()) * (w / (right - left))
    out[..., 1, :] = (intrinsics[..., 1, :].float() - top * intrinsics[..., 2, :].float()) * (h / (bottom - top))
    return out


def pack_spatial_features(decoder2_features: torch.Tensor) -> torch.Tensor:
    """Deterministically pack 2 cm 24-ch decoder2 features [B,24,88,72,64] -> [B,384,11,9,8]."""
    values = decoder2_features.detach().float()
    pooled = torch.cat((F.avg_pool3d(values, 4, stride=4), F.max_pool3d(values, 4, stride=4)), dim=1)
    b, c, z, y, x = pooled.shape
    packed = pooled.reshape(b, c, z // 2, 2, y // 2, 2, x // 2, 2).permute(0, 1, 3, 5, 7, 2, 4, 6).contiguous()
    return packed.reshape(b, c * 8, z // 2, y // 2, x // 2)


class MultiscaleRGB(nn.Module):
    def __init__(self, channels: int) -> None:
        super().__init__()
        self.fine = _block2d(3, channels // 2, stride=2)
        self.middle = _block2d(channels // 2, channels, stride=2)
        self.coarse = _block2d(channels, channels * 2, stride=2)
        self.middle_projection = nn.Conv2d(channels, channels // 4, 1)
        self.coarse_projection = nn.Conv2d(channels * 2, channels - channels // 2 - channels // 4, 1)

    def forward(self, rgb: torch.Tensor) -> torch.Tensor:
        fine = self.fine(rgb)
        middle = self.middle(fine)
        coarse = self.coarse(middle)
        return torch.cat(
            (
                fine,
                F.interpolate(self.middle_projection(middle), fine.shape[-2:], mode="bilinear", align_corners=False),
                F.interpolate(self.coarse_projection(coarse), fine.shape[-2:], mode="bilinear", align_corners=False),
            ),
            dim=1,
        )


class RGBToOccupancy(nn.Module):
    """Multi-view depth-guided 3D lifting + optional 4-crop Target-Zoom + 2 cm 3D U-Net."""

    def __init__(self, config: PerceptionConfig | None = None) -> None:
        super().__init__()
        self.config = config or PerceptionConfig()
        cfg = self.config
        self.rgb_encoder = MultiscaleRGB(cfg.rgb_channels)
        self.prior_adapter = nn.Sequential(
            nn.Conv2d(cfg.prior_feature_channels, cfg.prior_channels, 1),
            nn.GroupNorm(_groups(cfg.prior_channels), cfg.prior_channels),
            nn.SiLU(),
        )
        self.view_score = nn.Sequential(nn.Conv1d(9, 32, 1), nn.SiLU(), nn.Conv1d(32, 1, 1))
        fused_channels = cfg.rgb_channels * 2 + cfg.prior_channels + 9 + 1 + 3
        self.volume_projection = nn.Sequential(nn.Conv3d(fused_channels, cfg.volume_channels, 1), nn.SiLU())
        self.encoder4 = _volume_block(cfg.volume_channels, cfg.volume_channels)
        self.encoder8 = _volume_block(cfg.volume_channels, cfg.middle_channels, stride=2)
        self.encoder16 = _volume_block(cfg.middle_channels, cfg.coarse_channels, stride=2)
        self.decoder8 = _volume_block(cfg.coarse_channels + cfg.middle_channels, cfg.middle_channels)
        self.decoder4 = _volume_block(cfg.middle_channels + cfg.volume_channels, cfg.volume_channels)
        self.decoder2 = _volume_block(cfg.volume_channels, cfg.output_channels)
        self.occupancy_head = nn.Conv3d(cfg.output_channels, cfg.semantic_channels, 1)

        if cfg.use_target_zoom:
            combined = cfg.volume_channels + cfg.rgb_channels + 1
            self.zoom_projection = nn.Sequential(
                nn.Conv3d(combined, cfg.volume_channels, 1, bias=False),
                nn.GroupNorm(_groups(cfg.volume_channels), cfg.volume_channels),
                nn.SiLU(),
            )
            self.zoom_gate = nn.Conv3d(cfg.volume_channels, cfg.volume_channels, 1)
            self.zoom_residual = nn.Conv3d(cfg.volume_channels, cfg.volume_channels, 1)

        self.query_shape = tuple(n // cfg.query_stride for n in cfg.shape_zyx)
        points = voxel_centres(self.query_shape, cfg.minimum_xyz, cfg.voxel_size_m * cfg.query_stride)
        self.register_buffer("workspace_points", points, persistent=False)
        extent = points.new_tensor(tuple(reversed(cfg.shape_zyx))) * cfg.voxel_size_m
        self.register_buffer("query_coordinates", (2.0 * (points - points.new_tensor(cfg.minimum_xyz)) / extent - 1.0).T, persistent=False)

    def _fuse(self, rgb_feats, prior_feats, depth, confidence, intrinsics, transform, view_mask, image_hw):
        b, v, ch, _, _ = rgb_feats.shape
        all_feats = torch.cat((rgb_feats, prior_feats), 2)
        image_grid, z, visible, direction = project_workspace_points(self.workspace_points, intrinsics, transform, image_hw)
        visible = visible & view_mask[..., None]
        depth_ok = torch.isfinite(depth) & (depth > 0)
        clean_depth = torch.where(depth_ok, depth, torch.zeros_like(depth))
        if confidence is None:
            confidence = depth_ok.float()
        else:
            depth_ok = depth_ok & torch.isfinite(confidence) & (confidence > 0)
            confidence = torch.where(depth_ok, confidence.clamp(0, 1), torch.zeros_like(confidence))
        depth_in = torch.stack((clean_depth * depth_ok, depth_ok.float(), confidence), 2).flatten(0, 1)
        chunks = []
        for start in range(0, len(self.workspace_points), self.config.projection_chunk):
            end = start + self.config.projection_chunk
            grid = image_grid[:, :, start:end]
            cnt = grid.shape[2]
            sg = grid.reshape(b * v, cnt, 1, 2)
            sampled = F.grid_sample(all_feats.flatten(0, 1).float(), sg, align_corners=False).reshape(b, v, -1, cnt)
            sd = F.grid_sample(depth_in, sg, align_corners=False).reshape(b, v, 3, cnt)
            mass = sd[:, :, 1]
            avail = mass > 0.5
            meas = torch.where(avail, sd[:, :, 0] / mass.clamp_min(1e-6), torch.zeros_like(mass))
            qz = z[:, :, start:end]
            delta = torch.where(avail, qz - meas, torch.zeros_like(qz))
            cues = torch.cat(
                (
                    (delta / 0.25).clamp(-8, 8)[:, :, None],
                    (delta.abs() / 0.25).clamp(0, 8)[:, :, None],
                    torch.log1p(meas.clamp_min(0))[:, :, None],
                    avail[:, :, None].float(),
                    sd[:, :, 2:3],
                    (qz / 3.0).clamp(-8, 8)[:, :, None],
                    direction[:, :, start:end].permute(0, 1, 3, 2),
                ),
                2,
            )
            mask = visible[:, :, start:end, None].transpose(-2, -1)
            scores = self.view_score(cues.flatten(0, 1)).reshape(b, v, 1, cnt).masked_fill(~mask, -1e4)
            weights = torch.exp(scores - scores.amax(1, keepdim=True)) * mask
            weights = weights / weights.sum(1, keepdim=True).clamp_min(1e-12)
            plain_rgb = (sampled[:, :, :ch] * mask).sum(1) / mask.sum(1).clamp_min(1)
            informed = (sampled * weights).sum(1)
            evidence = (cues * weights).sum(1)
            coverage = mask.float().sum(1) / view_mask.sum(1).clamp_min(1)[:, None, None]
            coords = self.query_coordinates[:, start:end][None].expand(b, -1, -1)
            chunks.append(torch.cat((plain_rgb, informed, evidence, coverage, coords), 1))
        return torch.cat(chunks, -1).reshape(b, -1, *self.query_shape)

    def _zoom_view_weights(self, depth, confidence, intrinsics, transform, view_mask, image_hw):
        b, v = depth.shape[:2]
        grid, z, visible, direction = project_workspace_points(self.workspace_points, intrinsics, transform, image_hw)
        visible = visible & view_mask[..., None]
        depth_ok = torch.isfinite(depth) & (depth > 0)
        clean_depth = torch.where(depth_ok, depth, torch.zeros_like(depth))
        confidence = depth_ok.float() if confidence is None else torch.where(depth_ok, confidence.clamp(0, 1), torch.zeros_like(confidence))
        depth_in = torch.stack((clean_depth * depth_ok, depth_ok.float(), confidence), 2).flatten(0, 1)
        w_chunks = []
        for start in range(0, len(self.workspace_points), self.config.projection_chunk):
            end = start + self.config.projection_chunk
            cnt = grid[:, :, start:end].shape[2]
            sg = grid[:, :, start:end].reshape(b * v, cnt, 1, 2)
            sd = F.grid_sample(depth_in, sg, align_corners=False).reshape(b, v, 3, cnt)
            mass = sd[:, :, 1]
            avail = mass > 0.5
            meas = torch.where(avail, sd[:, :, 0] / mass.clamp_min(1e-6), torch.zeros_like(mass))
            qz = z[:, :, start:end]
            delta = torch.where(avail, qz - meas, torch.zeros_like(qz))
            cues = torch.cat(
                (
                    (delta / 0.25).clamp(-8, 8)[:, :, None],
                    (delta.abs() / 0.25).clamp(0, 8)[:, :, None],
                    torch.log1p(meas.clamp_min(0))[:, :, None],
                    avail[:, :, None].float(),
                    sd[:, :, 2:3],
                    (qz / 3.0).clamp(-8, 8)[:, :, None],
                    direction[:, :, start:end].permute(0, 1, 3, 2),
                ),
                2,
            )
            mask = visible[:, :, None, start:end]
            scores = self.view_score(cues.flatten(0, 1)).reshape(b, v, 1, cnt).masked_fill(~mask, -1e4)
            w = torch.exp(scores - scores.amax(1, keepdim=True)) * mask
            w_chunks.append(w / w.sum(1, keepdim=True).clamp_min(1e-12))
        coverage = visible.float().sum(1, keepdim=True) / view_mask.sum(1).clamp_min(1)[:, None, None]
        return torch.cat(w_chunks, -1), coverage

    def _zoom_volume(self, rgb, depth, confidence, intrinsics, transform, view_mask):
        b, v, _, h, w = rgb.shape
        per_cam = None
        per_cam_w = None
        for box in crop_boxes((h, w)):
            left, top, right, bottom = box
            zoomed = F.interpolate(rgb[..., top:bottom, left:right].flatten(0, 1), size=(h, w), mode="bilinear", align_corners=False)
            images = self.rgb_encoder(zoomed)
            k = crop_intrinsics(intrinsics, box, (h, w))
            grid, _, visible, _ = project_workspace_points(self.workspace_points, k, transform, (h, w))
            visible = visible & view_mask[..., None]
            vals, fws = [], []
            for start in range(0, len(self.workspace_points), self.config.projection_chunk):
                end = start + self.config.projection_chunk
                lg = grid[:, :, start:end]
                cnt = lg.shape[2]
                with torch.autocast(device_type=rgb.device.type, enabled=False):
                    samp = F.grid_sample(images.float(), lg.reshape(b * v, cnt, 1, 2), padding_mode="border", align_corners=False)
                    samp = samp.reshape(b, v, self.config.rgb_channels, cnt)
                    edge = torch.minimum(1.0 - lg[..., 0].abs(), 1.0 - lg[..., 1].abs()).clamp_min(1e-3) * visible[:, :, start:end]
                    vals.append(samp * edge[:, :, None])
                    fws.append(edge[:, :, None])
            c_val, c_w = torch.cat(vals, -1), torch.cat(fws, -1)
            per_cam = c_val if per_cam is None else per_cam + c_val
            per_cam_w = c_w if per_cam_w is None else per_cam_w + c_w
        per_cam = per_cam / per_cam_w.clamp_min(1e-12)
        with torch.autocast(device_type=rgb.device.type, enabled=False):
            weights, coverage = self._zoom_view_weights(depth, confidence, intrinsics, transform, view_mask, (h, w))
            vol = (per_cam * weights).sum(1)
        return vol.reshape(b, self.config.rgb_channels, *self.query_shape), coverage.reshape(b, 1, *self.query_shape)

    def forward(
        self,
        *,
        rgb: torch.Tensor,
        depth: torch.Tensor,
        features: torch.Tensor,
        intrinsics: torch.Tensor,
        T_workspace_camera: torch.Tensor,
        view_mask: torch.Tensor | None = None,
        confidence: torch.Tensor | None = None,
        return_packed_features: bool = False,
    ) -> dict[str, torch.Tensor]:
        b, v, _, h, w = rgb.shape
        if view_mask is None:
            view_mask = torch.ones((b, v), dtype=torch.bool, device=rgb.device)
        depth = depth.detach().float()
        confidence = confidence.detach().float() if confidence is not None else None
        images = self.rgb_encoder(rgb.flatten(0, 1))
        prior = F.interpolate(self.prior_adapter(features.detach().flatten(0, 1)), images.shape[-2:], mode="bilinear", align_corners=False)
        images_v = images.reshape(b, v, images.shape[1], *images.shape[-2:])
        prior_v = prior.reshape(b, v, prior.shape[1], *prior.shape[-2:])
        with torch.autocast(device_type=rgb.device.type, enabled=False):
            volume = self._fuse(images_v.float(), prior_v.float(), depth, confidence, intrinsics, T_workspace_camera, view_mask, (h, w))
        base = self.volume_projection(volume.to(images.dtype))
        if self.config.use_target_zoom:
            local, coverage = self._zoom_volume(rgb, depth, confidence, intrinsics, T_workspace_camera, view_mask)
            hidden = self.zoom_projection(torch.cat((base, local.to(base.dtype), coverage.to(base.dtype)), 1))
            residual = self.zoom_residual(hidden) * self.zoom_gate(hidden).sigmoid() * (coverage > 0).to(base.dtype)
            vol_in = base + residual
        else:
            vol_in = base

        fine = self.encoder4(vol_in)
        middle = self.encoder8(fine)
        coarse = self.encoder16(middle)
        mid_dec = self.decoder8(torch.cat((F.interpolate(coarse, size=middle.shape[-3:], mode="trilinear", align_corners=False), middle), 1))
        fine_dec = self.decoder4(torch.cat((F.interpolate(mid_dec, size=fine.shape[-3:], mode="trilinear", align_corners=False), fine), 1))
        full_feat = self.decoder2(F.interpolate(fine_dec, size=self.config.shape_zyx, mode="trilinear", align_corners=False))
        logits = self.occupancy_head(full_feat)
        patch_geom, patch_valid = predicted_patch_geometry(depth, intrinsics, T_workspace_camera, view_mask=view_mask, confidence=confidence)
        out = {
            "occupancy_logits": logits[:, :, None],
            "patch_geometry": patch_geom,
            "patch_valid": patch_valid,
        }
        if return_packed_features:
            out["spatial_features_packed"] = pack_spatial_features(full_feat)
        return out
