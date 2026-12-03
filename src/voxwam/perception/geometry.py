"""Camera projection, metric backprojection, and 27D Fourier patch geometry utilities."""
from __future__ import annotations

import math

import torch
from torch.nn import functional as F


def voxel_centres(shape_zyx: tuple[int, int, int], minimum_xyz: tuple[float, float, float], voxel_size_m: float) -> torch.Tensor:
    z, y, x = torch.meshgrid(*(torch.arange(n, dtype=torch.float32) for n in shape_zyx), indexing="ij")
    xyz = torch.stack((x, y, z), -1).reshape(-1, 3)
    return (xyz + 0.5) * voxel_size_m + torch.tensor(minimum_xyz, dtype=torch.float32)


def project_workspace_points(
    points: torch.Tensor,
    intrinsics: torch.Tensor,
    T_workspace_camera: torch.Tensor,
    image_hw: tuple[int, int],
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Project workspace XYZ points [N, 3] into calibrated views [B, V] -> (grid, z, valid, ray_dir)."""
    with torch.autocast(device_type=intrinsics.device.type, enabled=False):
        inverse = torch.linalg.inv(T_workspace_camera.float())
        camera = torch.einsum("bvij,nj->bvni", inverse[..., :3, :3], points.float())
        camera = camera + inverse[..., None, :3, 3]
        projected = torch.einsum("bvij,bvnj->bvni", intrinsics.float(), camera)
        z = camera[..., 2]
        uv = projected[..., :2] / z.clamp_min(1e-6)[..., None]
        height, width = image_hw
        valid = (
            (z > 0)
            & torch.isfinite(camera).all(-1)
            & torch.isfinite(uv).all(-1)
            & (uv[..., 0] >= 0)
            & (uv[..., 0] < width)
            & (uv[..., 1] >= 0)
            & (uv[..., 1] < height)
        )
        grid = 2.0 * uv / uv.new_tensor((width, height)) - 1.0
        grid = torch.where(valid[..., None], grid, torch.full_like(grid, 2.0))
        direction = F.normalize(points[None, None] - T_workspace_camera[..., None, :3, 3].float(), dim=-1)
        return grid, z, valid, direction


def predicted_patch_geometry(
    depth: torch.Tensor,
    intrinsics: torch.Tensor,
    T_workspace_camera: torch.Tensor,
    *,
    view_mask: torch.Tensor | None = None,
    confidence: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Backproject predicted camera-CV depth [B,V,H,W] -> 4x4 pooled 27D Fourier features [B,V,1,16,27]."""
    batch, views, height, width = depth.shape
    with torch.autocast(device_type=depth.device.type, enabled=False):
        depth = depth.detach().float()
        valid = torch.isfinite(depth) & (depth > 0)
        if confidence is not None:
            valid = valid & torch.isfinite(confidence) & (confidence > 0)
        if view_mask is not None:
            valid = valid & view_mask[..., None, None]
        clean = torch.where(valid, depth, torch.zeros_like(depth))
        yy, xx = torch.meshgrid(
            torch.arange(height, device=depth.device, dtype=torch.float32) + 0.5,
            torch.arange(width, device=depth.device, dtype=torch.float32) + 0.5,
            indexing="ij",
        )
        pixels = torch.stack((xx, yy, torch.ones_like(xx)), -1)
        rays = torch.einsum("bvij,hwj->bvhwi", torch.linalg.inv(intrinsics.float()), pixels)
        camera = rays * clean[..., None]
        xyz = torch.einsum("bvij,bvhwj->bvhwi", T_workspace_camera[..., :3, :3].float(), camera)
        xyz = xyz + T_workspace_camera[..., None, None, :3, 3].float()
        valid = valid & torch.isfinite(xyz).all(-1)
        xyz = torch.where(valid[..., None], xyz, torch.zeros_like(xyz))
        phase = 2.0 * math.pi * xyz[..., :, None] * xyz.new_tensor((1.0, 2.0, 4.0, 8.0))
        encoded = torch.cat((xyz, phase.sin().flatten(-2), phase.cos().flatten(-2)), -1) * valid[..., None]
        values = encoded.reshape(batch * views, height, width, 27).permute(0, 3, 1, 2)
        weight = F.adaptive_avg_pool2d(valid.float().reshape(batch * views, 1, height, width), 4)
        pooled = F.adaptive_avg_pool2d(values, 4) / weight.clamp_min(1e-12)
        pooled = pooled.permute(0, 2, 3, 1).reshape(batch, views, 1, 16, 27)
        return pooled, (weight > 0).reshape(batch, views, 1, 16)


def policy_geometry(
    depth: torch.Tensor,
    intrinsics: torch.Tensor,
    transforms: torch.Tensor,
    far_m: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Compute Florence metric depth + 4x4x27 Fourier patch geometry for policy context."""
    batch, views, height, width = depth.shape
    with torch.autocast(device_type=depth.device.type, enabled=False):
        source = depth.float()
        valid = torch.isfinite(source) & (source > 0) & (source < far_m.float()[..., None, None] * (1.0 - 1e-6))
        clean = torch.where(valid, source, torch.zeros_like(source))
        k, t = intrinsics.double(), transforms.double()
        yy, xx = torch.meshgrid(
            torch.arange(height, device=depth.device, dtype=torch.float64) + 0.5,
            torch.arange(width, device=depth.device, dtype=torch.float64) + 0.5,
            indexing="ij",
        )
        z = clean.double()
        xyz = torch.stack(
            (
                (xx - k[..., 0, 2, None, None]) / k[..., 0, 0, None, None] * z,
                (yy - k[..., 1, 2, None, None]) / k[..., 1, 1, None, None] * z,
                z,
            ),
            -1,
        )
        xyz = xyz.float().double()
        xyz = torch.einsum("bvhwj,bvij->bvhwi", xyz, t[..., :3, :3]) + t[..., None, None, :3, 3]
        features = source.new_zeros((batch, views, 16, 27))
        masks = torch.zeros((batch, views, 16), device=source.device, dtype=torch.bool)
        frequencies = source.new_tensor([1.0, 2.0, 4.0, 8.0], dtype=torch.float64)
        for row in range(4):
            for col in range(4):
                idx = 4 * row + col
                part = xyz[:, :, row * height // 4 : (row + 1) * height // 4, col * width // 4 : (col + 1) * width // 4]
                mask = valid[:, :, row * height // 4 : (row + 1) * height // 4, col * width // 4 : (col + 1) * width // 4]
                phase = 2.0 * torch.pi * part[..., :, None] * frequencies
                encoded = torch.cat((part, phase.sin().flatten(-2), phase.cos().flatten(-2)), -1)
                count = mask.sum((-1, -2))
                features[:, :, idx] = ((encoded * mask[..., None]).sum((-2, -3)) / count.clamp_min(1)[..., None]).float()
                masks[:, :, idx] = count > 0
        return clean, features[:, :, None], masks[:, :, None]


def da3_policy_geometry(
    depth512: torch.Tensor,
    intrinsics256: torch.Tensor,
    transforms: torch.Tensor,
    far_m: torch.Tensor,
    target_hw: tuple[int, int] = (256, 256),
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Nearest-downsample native DA3 depth to policy resolution and build 27D patch features."""
    b, v, h, w = depth512.shape
    depth_resized = F.interpolate(depth512.float().reshape(b * v, 1, h, w), target_hw, mode="nearest").reshape(
        b, v, target_hw[0], target_hw[1]
    )
    return policy_geometry(depth_resized, intrinsics256, transforms, far_m)


def backproject_current_depth(
    depth_m: torch.Tensor,
    K_cv: torch.Tensor,
    T_reference_from_camera: torch.Tensor,
    *,
    image_size: int | tuple[int, int],
    depth_valid: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Backproject current metric depth [B,V,H,W] into dense reference XYZ at VLM resolution."""
    b, v, h, w = depth_m.shape
    size = (int(image_size), int(image_size)) if isinstance(image_size, int) else tuple(image_size)
    with torch.autocast(device_type=depth_m.device.type, enabled=False):
        transform = T_reference_from_camera.float()
        intrinsic = K_cv.float().reshape(b * v, 3, 3).clone()
        source = depth_m.float().reshape(b * v, 1, h, w)
        source_valid = torch.isfinite(source) & (source > 1e-6)
        if depth_valid is not None:
            source_valid = source_valid & depth_valid.reshape(b * v, 1, h, w).bool()
        source = torch.where(source_valid, source, torch.zeros_like(source))
        depth = F.interpolate(source, size=size, mode="nearest")[:, 0]
        valid = F.interpolate(source_valid.float(), size=size, mode="nearest")[:, 0].bool()
        hp, wp = size
        intrinsic[:, 0, :] *= float(wp) / w
        intrinsic[:, 1, :] *= float(hp) / h
        yy, xx = torch.meshgrid(
            torch.arange(hp, device=depth.device, dtype=torch.float32) + 0.5,
            torch.arange(wp, device=depth.device, dtype=torch.float32) + 0.5,
            indexing="ij",
        )
        fx, fy = intrinsic[:, 0, 0, None, None], intrinsic[:, 1, 1, None, None]
        cx, cy = intrinsic[:, 0, 2, None, None], intrinsic[:, 1, 2, None, None]
        camera = torch.stack(((xx - cx) / fx * depth, (yy - cy) / fy * depth, depth), -1)
        reference = (
            camera.reshape(b * v, hp * wp, 3) @ transform.reshape(b * v, 4, 4)[:, :3, :3].transpose(-1, -2)
            + transform.reshape(b * v, 4, 4)[:, None, :3, 3]
        )
        reference = reference.reshape(b, v, hp, wp, 3)
        valid = valid.reshape(b, v, hp, wp)
        reference = torch.where(valid[..., None], reference, torch.zeros_like(reference))
        return reference, valid
