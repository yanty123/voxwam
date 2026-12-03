"""3D-grounded Florence-2-large observation encoder (decoder-pruned encoder-only inference)."""
from __future__ import annotations

from dataclasses import dataclass
import json
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F

from voxwam.perception.geometry import backproject_current_depth


@dataclass
class VisualObservation:
    tokens: torch.Tensor        # [B, N, 768]
    mask: torch.Tensor          # [B, N] bool
    xyz: torch.Tensor           # [B, N, 3] canonical metric meters
    spatial_mask: torch.Tensor  # [B, N] bool


class HighResPatch3DPositionEmbedding(nn.Module):
    """Dense pixel XYZ Fourier -> 16x16 subpatch MLP -> 4-subpatch average -> 32x32 patch PE."""

    def __init__(self, hidden_dim: int = 768, *, n_freqs: int = 11, merge_size: int = 32, scale: float = 1.0) -> None:
        super().__init__()
        self.hidden_dim = int(hidden_dim)
        self.merge_size = int(merge_size)
        self.sub_merge_size = self.merge_size // 2
        self.scale = float(scale)
        self.freq_channels = 3 * (2 * int(n_freqs) + 1)
        self.register_buffer("freq_bands", 2.0 ** torch.arange(n_freqs, dtype=torch.float32), persistent=False)
        self.patch_merge = nn.Sequential(
            nn.Linear((self.sub_merge_size ** 2) * self.freq_channels, self.hidden_dim),
            nn.SiLU(),
            nn.LayerNorm(self.hidden_dim),
        )
        self.position_embedding_head = nn.Sequential(
            nn.Linear(self.hidden_dim, self.hidden_dim),
            nn.LayerNorm(self.hidden_dim),
            nn.ReLU(),
            nn.Linear(self.hidden_dim, self.hidden_dim),
        )

    def forward(self, xyz_hw: torch.Tensor, valid_hw: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        b, h, w, _ = xyz_hw.shape
        m, s = self.merge_size, self.sub_merge_size
        xyz = torch.nan_to_num(xyz_hw.float(), nan=0.0, posinf=0.0, neginf=0.0)
        norm = xyz / self.scale
        freqs = norm[..., None] * self.freq_bands.float()
        encoded = torch.cat((norm[..., None], freqs.sin(), freqs.cos()), -1).reshape(b, h, w, self.freq_channels)
        n = (h // m) * (w // m)
        subpatch = (
            encoded.reshape(b, h // m, m, w // m, m, self.freq_channels)
            .permute(0, 1, 3, 2, 4, 5)
            .contiguous()
            .reshape(b, n, 2, s, 2, s, self.freq_channels)
            .permute(0, 1, 2, 4, 3, 5, 6)
            .contiguous()
            .reshape(b, n, 4, s * s * self.freq_channels)
        )
        position = self.position_embedding_head(self.patch_merge(subpatch).mean(2))
        anchors = xyz[:, m // 2 :: m, m // 2 :: m].reshape(b, n, 3)
        valid = valid_hw.bool()[:, m // 2 :: m, m // 2 :: m].reshape(b, n)
        anchors = torch.where(valid[..., None], anchors, torch.zeros_like(anchors))
        position = position.masked_fill(~valid[..., None], 0.0)
        return position, anchors, valid


class FlorenceObservationEncoder(nn.Module):
    """Encoder-only Florence-2-large visual-language trunk with 3D patch grounding.

    When constructing from a VoxWAM policy checkpoint (which already contains all fine-tuned
    Florence encoder tensors), pass ``from_config_only=True`` with a lightweight metadata/tokenizer
    directory to avoid downloading duplicate pretrained Florence weights.
    """

    def __init__(
        self,
        weights_or_meta_dir: str | Path,
        *,
        hidden_dim: int = 768,
        image_size: int = 224,
        from_config_only: bool = True,
        local_files_only: bool = False,
        _florence: nn.Module | None = None,
        _tokenizer=None,
    ) -> None:
        super().__init__()
        self.weights_dir = str(weights_or_meta_dir)
        self.image_size = int(image_size)
        self.hidden_dim = int(hidden_dim)

        if _florence is None:
            from transformers import AutoConfig, AutoModelForCausalLM, AutoProcessor

            tokenizer = AutoProcessor.from_pretrained(
                self.weights_dir, trust_remote_code=True, local_files_only=local_files_only
            ).tokenizer
            config = AutoConfig.from_pretrained(
                self.weights_dir, trust_remote_code=True, local_files_only=local_files_only
            )
            config._attn_implementation = "sdpa"
            config.text_config._attn_implementation = "sdpa"
            if from_config_only:
                model = AutoModelForCausalLM.from_config(config, trust_remote_code=True)
            else:
                model = AutoModelForCausalLM.from_pretrained(
                    self.weights_dir,
                    config=config,
                    trust_remote_code=True,
                    local_files_only=local_files_only,
                    torch_dtype=torch.float32,
                    attn_implementation="sdpa",
                )
        else:
            model, tokenizer = _florence, _tokenizer

        inner = model.language_model.model
        inner.encoder.embed_tokens = inner.shared
        if hasattr(inner, "decoder"):
            del inner.decoder
        if hasattr(model.language_model, "lm_head"):
            del model.language_model.lm_head
        model.language_model._buffers.pop("final_logits_bias", None)

        self.florence = model.float()
        self.tokenizer = tokenizer
        dim = int(self.florence.config.projection_dim)
        self.vlm_proj = nn.Linear(dim, self.hidden_dim)
        self.aux_visual_proj = nn.Linear(dim, self.hidden_dim)
        self.camera_type = nn.Embedding(2, self.hidden_dim)
        self.language_type = nn.Parameter(torch.zeros(self.hidden_dim))
        self.position_embedding = HighResPatch3DPositionEmbedding(self.hidden_dim)

        preproc_path = Path(self.weights_dir) / "preprocessor_config.json"
        values = json.loads(preproc_path.read_text(encoding="utf-8")) if preproc_path.is_file() else {}
        self.register_buffer("image_mean", torch.tensor(values.get("image_mean", [0.485, 0.456, 0.406]))[None, :, None, None])
        self.register_buffer("image_std", torch.tensor(values.get("image_std", [0.229, 0.224, 0.225]))[None, :, None, None])

    def preprocess_rgb(self, rgb: torch.Tensor) -> torch.Tensor:
        b = rgb.shape[0]
        img = ((rgb.float().flatten(0, 1) + 1.0) * 0.5).clamp(0.0, 1.0)
        img = F.interpolate(img, size=(self.image_size, self.image_size), mode="bicubic", align_corners=False, antialias=True).clamp(0.0, 1.0)
        return ((img - self.image_mean) / self.image_std).reshape(b, 2, 3, self.image_size, self.image_size)

    def forward(self, visual_inputs: dict) -> VisualObservation:
        rgb = visual_inputs["rgb"]
        pixels = self.preprocess_rgb(rgb)
        b = pixels.shape[0]
        encoded = self.tokenizer(
            list(visual_inputs["captions"]),
            return_tensors="pt",
            padding=True,
            truncation=False,
            return_token_type_ids=False,
        )
        input_ids = encoded["input_ids"].to(pixels.device)
        text_mask = encoded["attention_mask"].to(pixels.device).bool()

        image_feats = self.florence._encode_image(pixels.flatten(0, 1))
        image_tokens = image_feats.shape[1]
        image_feats = image_feats.reshape(b, 2, image_tokens, -1)
        text_emb = self.florence.get_input_embeddings()(input_ids)
        merged = torch.cat((image_feats[:, 0], text_emb), dim=1)
        main_mask = torch.cat((torch.ones(b, image_tokens, device=pixels.device, dtype=torch.bool), text_mask), dim=1)
        main_feats = self.florence.language_model.model.encoder(
            inputs_embeds=merged, attention_mask=main_mask.long(), return_dict=True
        ).last_hidden_state
        main = self.vlm_proj(main_feats)
        aux = self.aux_visual_proj(image_feats[:, 1])

        xyz_hw, valid_hw = backproject_current_depth(
            visual_inputs["depth_m"],
            visual_inputs["K_cv"],
            visual_inputs["T_reference_from_camera"],
            image_size=self.image_size,
            depth_valid=visual_inputs.get("depth_valid"),
        )
        geom, centers, sp_valid = self.position_embedding(xyz_hw.flatten(0, 1), valid_hw.flatten(0, 1))
        geom = geom.reshape(b, 2, image_tokens - 1, self.hidden_dim)
        centers = centers.reshape(b, 2, image_tokens - 1, 3)
        sp_valid = sp_valid.reshape(b, 2, image_tokens - 1)

        z_geom = geom.new_zeros(b, 1, self.hidden_dim)
        t_zero = geom.new_zeros(b, text_mask.shape[1], self.hidden_dim)
        main = main + torch.cat((z_geom, geom[:, 0], t_zero), 1) + self.camera_type.weight[0][None, None]
        main = main + torch.cat(
            (main.new_zeros(b, image_tokens, self.hidden_dim), self.language_type[None, None].expand(b, text_mask.shape[1], -1)), 1
        )
        aux = aux + torch.cat((z_geom, geom[:, 1]), 1) + self.camera_type.weight[1][None, None]

        token_mask = torch.cat((main_mask, torch.ones(b, image_tokens, device=pixels.device, dtype=torch.bool)), 1)
        z_xyz = centers.new_zeros(b, 1, 3)
        main_xyz = torch.cat((z_xyz, centers[:, 0], centers.new_zeros(b, text_mask.shape[1], 3)), 1)
        aux_xyz = torch.cat((z_xyz, centers[:, 1]), 1)
        z_sp = torch.zeros(b, 1, device=pixels.device, dtype=torch.bool)
        main_sp = torch.cat((z_sp, sp_valid[:, 0], torch.zeros_like(text_mask)), 1)
        aux_sp = torch.cat((z_sp, sp_valid[:, 1]), 1)
        tokens = torch.cat((main, aux), 1).masked_fill(~token_mask[..., None], 0.0)
        return VisualObservation(
            tokens=tokens,
            mask=token_mask,
            xyz=torch.cat((main_xyz, aux_xyz), 1),
            spatial_mask=torch.cat((main_sp, aux_sp), 1) & token_mask,
        )
