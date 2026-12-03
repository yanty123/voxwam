"""20-step residual rectified-flow Euler sampler and 16 cm physical 3D displacement readout."""
from __future__ import annotations

from collections.abc import Mapping

import torch

from voxwam.codec.vae3d import UnifiedSemanticVAE, decode_forecast, encode_frames, extract_robot_volume
from voxwam.world_model.context_encoder import WanConditionedWorld


@torch.inference_mode()
def sample_4d_rollout(
    world_model: WanConditionedWorld,
    vae: UnifiedSemanticVAE,
    *,
    current_occ: torch.Tensor,
    future_robot_occ: torch.Tensor,
    condition_inputs: Mapping[str, torch.Tensor],
    frame_times: torch.Tensor,
    latent_mean: torch.Tensor,
    latent_std: torch.Tensor,
    euler_steps: int = 20,
    seed: int = 42,
    decode_threshold: float = 0.5,
    predict_displacement: bool = True,
) -> dict[str, torch.Tensor]:
    """Generate 8 future 2 cm semantic occupancy frames + optional 16 cm 3D displacements.

    Args:
        current_occ: [B, 19, 1, 88, 72, 64] bool/float current 3D semantic occupancy.
        future_robot_occ: [B, 19, 8, 88, 72, 64] future swept robot occupancy (only channel 3 is read).
        condition_inputs: dict with text_context, text_mask, rgb_history, rgb_patch_geometry, rgb_patch_valid.
        frame_times: [B, 9] physical timestamps in seconds (t0, F1..F8).
    """
    device = current_occ.device
    b = current_occ.shape[0]
    output_shape = tuple(current_occ.shape[-3:])

    history_raw = encode_frames(vae, current_occ)
    history_norm = (history_raw - latent_mean) / latent_std

    robot_seq = extract_robot_volume(torch.cat((current_occ, future_robot_occ), dim=2))
    robot_latent = encode_frames(vae, robot_seq)

    # Encode multimodal cross-attention context once outside the Euler loop
    cond = world_model.context_encoder(condition_inputs)

    gen = torch.Generator(device=device).manual_seed(int(seed))
    residual = torch.randn((b, history_norm.shape[1], 8, *history_norm.shape[-3:]), device=device, dtype=torch.float32, generator=gen)

    for k in range(euler_steps):
        t = torch.full((b,), (1.0 - k / euler_steps) * 1000.0, device=device, dtype=torch.float32)
        pred = world_model(
            residual,
            t,
            history=history_norm,
            condition=cond,
            robot_condition=robot_latent,
            frame_times=frame_times,
        )
        residual = residual - pred.velocity.float() / euler_steps

    displacement_16cm = None
    if predict_displacement:
        t_zero = torch.zeros(b, device=device, dtype=torch.float32)
        displacement_16cm = world_model(
            residual,
            t_zero,
            history=history_norm,
            condition=cond,
            robot_condition=robot_latent,
            frame_times=frame_times,
        ).flow.float()

    future_norm = history_norm + residual
    future_raw = future_norm * latent_std + latent_mean
    future_occ = decode_forecast(vae, history_raw, future_raw, output_shape_zyx=output_shape, threshold=decode_threshold)

    result = {
        "future_occ": future_occ,            # [B, 19, 8, 88, 72, 64] bool
        "future_latent_raw": future_raw,     # [B, 16, 8, 11, 9, 8]
        "history_latent_raw": history_raw,   # [B, 16, 1, 11, 9, 8]
    }
    if displacement_16cm is not None:
        result["displacement_16cm"] = displacement_16cm  # [B, 3, 8, 11, 9, 8] meters
    return result
