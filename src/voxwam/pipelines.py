"""High-level HuggingFace-compatible inference pipelines for VoxWAM.

Exposes three clean entry points:
1. ``VoxWAMPerception``: Calibrated multi-view RGB -> 2 cm 19-class 3D semantic occupancy + 384-ch volumetric features.
2. ``VoxWAMWorldModel``: Action-conditioned 4D world simulation (t0 -> F1..F8 occupancy + 16 cm 3D displacements).
3. ``VoxWAMPolicyPipeline``: End-to-end Calibrated RGB -> 3D Field -> Single-Prefill Action Chunk control.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
from safetensors.torch import load_file
import torch
from torch.nn import functional as F

from voxwam.codec.history_codec import FrozenUnitasHistory
from voxwam.codec.vae3d import UnifiedSemanticVAE, encode_scene_and_robot
from voxwam.perception.da3_wrapper import FrozenMetricDepth
from voxwam.perception.geometry import da3_policy_geometry
from voxwam.perception.lifting_unet3d import PerceptionConfig, RGBToOccupancy
from voxwam.policy.accelerator import ActionAccelerator
from voxwam.policy.action_math import absolute_osc_commands
from voxwam.policy.florence_obs import FlorenceObservationEncoder
from voxwam.policy.policy_model import VoxWAMPolicyModel
from voxwam.taxonomy import WorkspaceGrid, load_latent_stats
from voxwam.world_model.context_encoder import WanConditionedWorld, WanContextEncoder
from voxwam.world_model.dit_4d import WanSpacetimeDiT
from voxwam.world_model.sampler import sample_4d_rollout


def _resolve_dir(repo_or_dir: str | Path) -> Path:
    path = Path(repo_or_dir)
    if path.exists():
        return path.resolve()
    from huggingface_hub import snapshot_download

    return Path(snapshot_download(repo_id=str(repo_or_dir)))


def _load_safetensors(directory: Path, filename: str = "model.safetensors") -> dict[str, torch.Tensor]:
    path = directory / filename
    if not path.is_file():
        raise FileNotFoundError(f"Expected safetensors weight file at {path}")
    return load_file(str(path), device="cpu")


def load_vae_from_pretrained(repo_or_dir: str | Path, device: torch.device | str = "cuda") -> UnifiedSemanticVAE:
    root = _resolve_dir(repo_or_dir)
    cfg = json.loads((root / "config.json").read_text(encoding="utf-8"))
    vae = UnifiedSemanticVAE(
        mode=cfg.get("mode", "coarse19"),
        base_channels=int(cfg.get("base_channels", 96)),
        latent_channels=int(cfg.get("latent_channels", 16)),
    )
    vae.load_state_dict(_load_safetensors(root), strict=True)
    return vae.to(device).eval().requires_grad_(False)


class UMT5TextEncoder:
    """Lazy UMT5-XXL text encoder (4096-dim) with optional local cache directory."""

    def __init__(self, model_name_or_dir: str | Path = "google/umt5-xxl", device: torch.device | str = "cuda") -> None:
        from transformers import AutoTokenizer, UMT5EncoderModel

        self.device = torch.device(device)
        self.tokenizer = AutoTokenizer.from_pretrained(str(model_name_or_dir))
        self.encoder = UMT5EncoderModel.from_pretrained(str(model_name_or_dir), torch_dtype=torch.bfloat16).to(self.device).eval()

    @torch.inference_mode()
    def encode(self, instructions: list[str], max_length: int = 128) -> tuple[torch.Tensor, torch.Tensor]:
        batch = self.tokenizer(instructions, padding=True, truncation=True, max_length=max_length, return_tensors="pt")
        ids = batch["input_ids"].to(self.device)
        mask = batch["attention_mask"].to(self.device).bool()
        hidden = self.encoder(input_ids=ids, attention_mask=mask.long()).last_hidden_state.float()
        return hidden, mask


class VoxWAMPerception:
    """Calibrated Multi-View RGB -> 2 cm 19-class 3D Semantic Occupancy Pipeline."""

    def __init__(
        self,
        frontend: RGBToOccupancy,
        da3: FrozenMetricDepth,
        *,
        device: torch.device | str = "cuda",
        threshold: float = 0.5,
    ) -> None:
        self.device = torch.device(device)
        self.frontend = frontend.to(self.device).eval().requires_grad_(False)
        self.da3 = da3.to(self.device).eval().requires_grad_(False)
        self.threshold = float(threshold)
        self.grid = WorkspaceGrid()

    @classmethod
    def from_pretrained(
        cls,
        repo_or_dir: str | Path,
        *,
        da3_checkpoint: str | Path,
        da3_source: str | Path | None = None,
        device: torch.device | str = "cuda",
    ) -> "VoxWAMPerception":
        root = _resolve_dir(repo_or_dir)
        cfg = json.loads((root / "config.json").read_text(encoding="utf-8"))
        m_cfg = PerceptionConfig(**cfg["model_config"])
        frontend = RGBToOccupancy(m_cfg)
        frontend.load_state_dict(_load_safetensors(root), strict=True)
        da3 = FrozenMetricDepth(da3_checkpoint, da3_source=da3_source, process_res=int(cfg.get("da3_process_res", 504)))
        return cls(frontend, da3, device=device, threshold=float(cfg.get("threshold", 0.5)))

    @torch.inference_mode()
    def predict(
        self,
        *,
        rgb_uint8: np.ndarray | torch.Tensor,
        intrinsics: np.ndarray | torch.Tensor,
        extrinsics: np.ndarray | torch.Tensor,
        return_packed_features: bool = False,
        da3_microbatch: int = 2,
    ) -> dict[str, torch.Tensor]:
        """Reconstruct 2 cm 3D semantic occupancy purely from calibrated RGB views.

        Args:
            rgb_uint8: [V, H, W, 3] or [B, V, H, W, 3] uint8 RGB views.
            intrinsics: [V, 3, 3] or [B, V, 3, 3] pinhole K at RGB resolution.
            extrinsics: [V, 4, 4] or [B, V, 4, 4] T_workspace_from_camera transforms.
        """
        rgb_t = torch.as_tensor(rgb_uint8)
        if rgb_t.ndim == 4:
            rgb_t = rgb_t.unsqueeze(0)
        k_t = torch.as_tensor(intrinsics, dtype=torch.float32)
        if k_t.ndim == 3:
            k_t = k_t.unsqueeze(0)
        ext_t = torch.as_tensor(extrinsics, dtype=torch.float32)
        if ext_t.ndim == 3:
            ext_t = ext_t.unsqueeze(0)

        b, v = rgb_t.shape[:2]
        rgb_norm = rgb_t.permute(0, 1, 4, 2, 3).float() / 127.5 - 1.0
        da3_out = self.da3(rgb_norm.flatten(0, 1), k_t.flatten(0, 1), microbatch=da3_microbatch)
        depth = da3_out["depth"].reshape(b, v, *rgb_norm.shape[-2:])
        feats = da3_out["features"].reshape(b, v, *da3_out["features"].shape[-3:])

        with torch.autocast(device_type=self.device.type, dtype=torch.bfloat16, enabled=self.device.type == "cuda"):
            out = self.frontend(
                rgb=rgb_norm.to(self.device),
                depth=depth.to(self.device),
                features=feats.to(self.device),
                intrinsics=k_t.to(self.device),
                T_workspace_camera=ext_t.to(self.device),
                return_packed_features=return_packed_features,
            )
        occ = out["occupancy_logits"].detach().float().sigmoid() >= self.threshold
        result = {
            "occupancy": occ,              # [B, 19, 1, 88, 72, 64] bool
            "depth_pred": depth,           # [B, V, H, W] meters
            "patch_geometry": out["patch_geometry"],
            "patch_valid": out["patch_valid"],
        }
        if return_packed_features:
            result["spatial_features_packed"] = out["spatial_features_packed"]  # [B, 384, 11, 9, 8]
        return result


class VoxWAMWorldModel:
    """Action-Conditioned 4D Occupancy World Model Pipeline (VoxWAM-WM)."""

    def __init__(
        self,
        world_model: WanConditionedWorld,
        vae: UnifiedSemanticVAE,
        latent_mean: torch.Tensor,
        latent_std: torch.Tensor,
        *,
        device: torch.device | str = "cuda",
        text_encoder: UMT5TextEncoder | None = None,
    ) -> None:
        self.device = torch.device(device)
        self.model = world_model.to(self.device).eval().requires_grad_(False)
        self.vae = vae.to(self.device).eval().requires_grad_(False)
        self.mean = latent_mean.to(self.device)
        self.std = latent_std.to(self.device)
        self.text_encoder = text_encoder

    @classmethod
    def from_pretrained(
        cls,
        repo_or_dir: str | Path,
        *,
        vae_repo_or_dir: str | Path,
        device: torch.device | str = "cuda",
        umt5_repo_or_dir: str | Path | None = None,
    ) -> "VoxWAMWorldModel":
        root = _resolve_dir(repo_or_dir)
        cfg = json.loads((root / "config.json").read_text(encoding="utf-8"))
        base = WanSpacetimeDiT(**cfg["base_spec"])
        wrapper = WanConditionedWorld(base, rgb_width=int(cfg.get("rgb_condition_width", 64)), text_input_dim=int(cfg.get("text_input_dim", 4096)))
        wrapper.load_state_dict(_load_safetensors(root), strict=True)
        vae = load_vae_from_pretrained(vae_repo_or_dir, device=device)
        mean, std, _ = load_latent_stats(root / "latent_stats.json", device=device)
        text_enc = UMT5TextEncoder(umt5_repo_or_dir, device=device) if umt5_repo_or_dir else None
        return cls(wrapper, vae, mean, std, device=device, text_encoder=text_enc)

    @torch.inference_mode()
    def simulate(
        self,
        *,
        current_occ: torch.Tensor,
        future_robot_occ: torch.Tensor,
        rgb_current: torch.Tensor,
        patch_geometry: torch.Tensor,
        patch_valid: torch.Tensor,
        frame_times: torch.Tensor,
        instruction: str | list[str] | None = None,
        text_context: torch.Tensor | None = None,
        text_mask: torch.Tensor | None = None,
        euler_steps: int = 20,
        seed: int = 42,
    ) -> dict[str, torch.Tensor]:
        """Roll out 8 future 2 cm semantic occupancy frames + 16 cm 3D displacements."""
        if text_context is None or text_mask is None:
            if self.text_encoder is None or instruction is None:
                raise ValueError("Provide either precomputed (text_context, text_mask) or configure umt5_repo_or_dir + instruction")
            captions = [instruction] if isinstance(instruction, str) else list(instruction)
            text_context, text_mask = self.text_encoder.encode(captions)

        cond_inputs = {
            "text_context": text_context.to(self.device),
            "text_mask": text_mask.to(self.device),
            "rgb_history": rgb_current.to(self.device),
            "rgb_patch_geometry": patch_geometry.to(self.device),
            "rgb_patch_valid": patch_valid.to(self.device),
        }
        with torch.autocast(device_type=self.device.type, dtype=torch.bfloat16, enabled=self.device.type == "cuda"):
            return sample_4d_rollout(
                self.model,
                self.vae,
                current_occ=current_occ.to(self.device),
                future_robot_occ=future_robot_occ.to(self.device),
                condition_inputs=cond_inputs,
                frame_times=frame_times.to(self.device),
                latent_mean=self.mean,
                latent_std=self.std,
                euler_steps=euler_steps,
                seed=seed,
            )


class VoxWAMPolicyPipeline:
    """End-to-end Calibrated RGB -> 3D Semantic Field -> Single-Prefill Action Chunk Policy."""

    def __init__(
        self,
        policy: VoxWAMPolicyModel,
        vae: UnifiedSemanticVAE,
        perception: VoxWAMPerception,
        history_codec: FrozenUnitasHistory,
        latent_mean: torch.Tensor,
        latent_std: torch.Tensor,
        *,
        device: torch.device | str = "cuda",
        text_encoder: UMT5TextEncoder | None = None,
        action_horizon: int = 20,
        execute_prefix: int = 10,
        action_euler_steps: int = 10,
        context_image_size: int = 128,
        acceleration_mode: str = "eager",
    ) -> None:
        self.device = torch.device(device)
        self.policy = policy.to(self.device).eval().requires_grad_(False)
        self.vae = vae.to(self.device).eval().requires_grad_(False)
        self.perception = perception
        self.history_codec = history_codec.to(self.device).eval().requires_grad_(False)
        self.mean = latent_mean.to(self.device)
        self.std = latent_std.to(self.device)
        self.text_encoder = text_encoder
        self.action_horizon = int(action_horizon)
        self.execute_prefix = int(execute_prefix)
        self.action_euler_steps = int(action_euler_steps)
        self.context_image_size = int(context_image_size)
        self.accelerator = ActionAccelerator(self.policy, mode=acceleration_mode, euler_steps=self.action_euler_steps)

    @classmethod
    def from_pretrained(
        cls,
        repo_or_dir: str | Path,
        *,
        vae_repo_or_dir: str | Path,
        perception_repo_or_dir: str | Path,
        history_codec_repo_or_dir: str | Path,
        da3_checkpoint: str | Path,
        da3_source: str | Path | None = None,
        florence_meta_dir: str | Path | None = None,
        umt5_repo_or_dir: str | Path | None = None,
        device: torch.device | str = "cuda",
        acceleration_mode: str = "eager",
    ) -> "VoxWAMPolicyPipeline":
        root = _resolve_dir(repo_or_dir)
        cfg = json.loads((root / "config.json").read_text(encoding="utf-8"))
        base = WanSpacetimeDiT(**cfg["base_spec"])
        ctx_enc = (
            WanContextEncoder(base.hidden_dim, text_input_dim=int(cfg.get("text_input_dim", 4096)), rgb_width=int(cfg.get("rgb_condition_width", 64)))
            if cfg.get("context_enabled", True)
            else None
        )
        florence_dir = florence_meta_dir or (root / "florence_metadata")
        visual = FlorenceObservationEncoder(
            florence_dir,
            hidden_dim=base.hidden_dim,
            image_size=int(cfg.get("florence_image_size", 224)),
            from_config_only=True,
            local_files_only=Path(florence_dir).exists(),
        )
        policy = VoxWAMPolicyModel(
            base,
            visual,
            context_encoder=ctx_enc,
            context_enabled=bool(cfg.get("context_enabled", True)),
            clean_modulation=cfg.get("clean_modulation", "zero_embedding"),
            feature_route=cfg.get("feature_route", "C"),
            action_dim=int(cfg.get("action_dim", 384)),
            action_heads=int(cfg.get("action_heads", 6)),
        )
        policy.load_state_dict(_load_safetensors(root), strict=True)
        vae = load_vae_from_pretrained(vae_repo_or_dir, device=device)
        perception = VoxWAMPerception.from_pretrained(perception_repo_or_dir, da3_checkpoint=da3_checkpoint, da3_source=da3_source, device=device)
        history_codec = FrozenUnitasHistory.from_pretrained(_resolve_dir(history_codec_repo_or_dir))
        mean, std, _ = load_latent_stats(root / "latent_stats.json", device=device)
        text_enc = UMT5TextEncoder(umt5_repo_or_dir, device=device) if umt5_repo_or_dir else None
        return cls(
            policy,
            vae,
            perception,
            history_codec,
            mean,
            std,
            device=device,
            text_encoder=text_enc,
            action_horizon=int(cfg.get("action_horizon", 20)),
            execute_prefix=int(cfg.get("execute_prefix", 10)),
            action_euler_steps=int(cfg.get("action_euler_steps", 10)),
            context_image_size=int(cfg.get("context_image_size", 128)),
            acceleration_mode=acceleration_mode,
        )

    @torch.inference_mode()
    def infer(
        self,
        *,
        rgb_uint8: np.ndarray,
        intrinsics: np.ndarray,
        extrinsics: np.ndarray,
        instruction: str,
        state20: np.ndarray,
        action_times: np.ndarray,
        raw_history: dict[str, torch.Tensor],
        camera_far_m: tuple[float, float] = (50.0, 50.0),
        active_arms: str = "right",
        text_context: torch.Tensor | None = None,
        text_mask: torch.Tensor | None = None,
        anchor_position: np.ndarray | None = None,
        anchor_rotation: np.ndarray | None = None,
        T_world_from_robot: np.ndarray | None = None,
        seed: int = 42,
    ) -> dict[str, Any]:
        """Run full RGB -> 3D Semantic Field -> Action Chunk inference."""
        use_c = self.policy.feature_route == "C"
        perc = self.perception.predict(
            rgb_uint8=rgb_uint8,
            intrinsics=intrinsics,
            extrinsics=extrinsics,
            return_packed_features=use_c,
        )
        occ = perc["occupancy"]
        depth_native = perc["depth_pred"]

        # Prepare policy 256x256 RGB + matching scaled intrinsics
        rgb_t = torch.as_tensor(rgb_uint8, device=self.device)
        if rgb_t.ndim == 4:
            rgb_t = rgb_t.unsqueeze(0)
        rgb_512 = rgb_t.permute(0, 1, 4, 2, 3).float() / 127.5 - 1.0
        b, v, _, h0, w0 = rgb_512.shape
        rgb_256 = F.interpolate(rgb_512.flatten(0, 1), size=(256, 256), mode="area").reshape(b, v, 3, 256, 256)
        k_256 = torch.as_tensor(intrinsics, device=self.device, dtype=torch.float32)
        if k_256.ndim == 3:
            k_256 = k_256.unsqueeze(0)
        k_256 = k_256.clone()
        k_256[..., 0, :] *= 256.0 / w0
        k_256[..., 1, :] *= 256.0 / h0
        ext = torch.as_tensor(extrinsics, device=self.device, dtype=torch.float32)
        if ext.ndim == 3:
            ext = ext.unsqueeze(0)
        far_t = torch.tensor(camera_far_m, device=self.device, dtype=torch.float32).reshape(1, v).expand(b, v)

        depth_256, patch_geom, patch_valid = da3_policy_geometry(depth_native.to(self.device), k_256, ext, far_t)
        visual_inputs = {
            "rgb": rgb_256,
            "depth_m": depth_256,
            "K_cv": k_256,
            "T_reference_from_camera": ext,
            "captions": [instruction] * b,
        }

        condition_inputs = None
        if self.policy.context_enabled:
            if text_context is None or text_mask is None:
                if self.text_encoder is None:
                    raise ValueError("Provide precomputed (text_context, text_mask) or umt5_repo_or_dir for full-context policy")
                text_context, text_mask = self.text_encoder.encode([instruction] * b)
            s = self.context_image_size
            rgb_ctx = F.interpolate(rgb_256.flatten(0, 1), size=(s, s), mode="area").reshape(b, v, 3, s, s)
            condition_inputs = {
                "text_context": text_context.to(self.device),
                "text_mask": text_mask.to(self.device),
                "rgb_history": rgb_ctx[:, :, None],
                "rgb_patch_geometry": patch_geom,
                "rgb_patch_valid": patch_valid,
            }

        history_encoded = self.history_codec(**{k: v.to(self.device) for k, v in raw_history.items()})
        state_t = torch.as_tensor(state20, device=self.device, dtype=torch.float32).reshape(b, 20)
        times_t = torch.as_tensor(action_times, device=self.device, dtype=torch.float32).reshape(b, self.action_horizon)
        valid = torch.zeros((b, self.action_horizon, 20), dtype=torch.bool, device=self.device)
        if active_arms in ("right", "both"):
            valid[:, :, 10:] = True
        if active_arms in ("left", "both"):
            valid[:, :, :10] = True

        gen = torch.Generator(device=self.device).manual_seed(int(seed))
        noise = torch.randn((b, self.action_horizon, 20), device=self.device, dtype=torch.float32, generator=gen)

        with torch.autocast(device_type=self.device.type, dtype=torch.bfloat16, enabled=self.device.type == "cuda"):
            current_latent, robot_latent = encode_scene_and_robot(self.vae, occ, self.mean, self.std)
            cache = self.policy.prefill(
                current_latent,
                current_robot_latent=robot_latent,
                spatial_features=perc.get("spatial_features_packed") if use_c else None,
                visual_inputs=visual_inputs,
                condition_inputs=condition_inputs,
                **history_encoded,
            )
            actions20 = self.accelerator(noise, state_t, times_t, cache, valid)

        actions_np = actions20.float().cpu().numpy()
        result: dict[str, Any] = {
            "actions20": actions_np[0],
            "execute_prefix": self.execute_prefix,
            "occupancy": occ[0].cpu().numpy(),
            "depth_pred": depth_native[0].cpu().numpy(),
        }
        if anchor_position is not None and anchor_rotation is not None and T_world_from_robot is not None:
            result["osc_commands"] = absolute_osc_commands(actions_np[0], anchor_position, anchor_rotation, T_world_from_robot)
        return result
