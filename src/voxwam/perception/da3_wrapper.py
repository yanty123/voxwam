"""Frozen Depth Anything 3 (DA3METRIC-LARGE) monocular metric depth & DINO feature wrapper."""
from __future__ import annotations

import json
from pathlib import Path
import sys

from safetensors.torch import load_file
import torch
from torch import nn
from torch.nn import functional as F


class FrozenMetricDepth(nn.Module):
    """Official DA3METRIC-LARGE wrapper with focal/300 metric depth conversion."""

    feature_channels = 1024
    model_name = "da3metric-large"

    def __init__(self, checkpoint: str | Path, *, da3_source: str | Path | None = None, process_res: int = 504) -> None:
        super().__init__()
        if da3_source is not None:
            src = Path(da3_source).resolve()
            pkg_root = src / "src" if (src / "src/depth_anything_3").is_dir() else src
            if str(pkg_root) not in sys.path:
                sys.path.insert(0, str(pkg_root))

        from depth_anything_3.cfg import create_object, load_config
        from depth_anything_3.utils.io.input_processor import InputProcessor
        from omegaconf import OmegaConf

        ckpt = Path(checkpoint).resolve()
        ckpt = ckpt / "model.safetensors" if ckpt.is_dir() else ckpt
        if not ckpt.is_file():
            raise FileNotFoundError(f"DA3METRIC-LARGE safetensors file not found: {ckpt}")
        self.process_res = int(process_res)

        cfg_path = ckpt.with_name("config.json")
        if cfg_path.is_file():
            cfg_json = json.loads(cfg_path.read_text(encoding="utf-8"))
            config = OmegaConf.create(cfg_json["config"])
        else:
            import depth_anything_3

            pkg_dir = Path(depth_anything_3.__file__).resolve().parent
            config = load_config(str(pkg_dir / "configs/da3metric-large.yaml"))

        self.network = create_object(config)
        state = load_file(str(ckpt), device="cpu")
        self.network.load_state_dict({k.removeprefix("model."): v for k, v in state.items()}, strict=True)
        self.network.requires_grad_(False).eval()
        self.processor = InputProcessor()

    def train(self, mode: bool = True):
        super().train(False)
        self.network.eval()
        return self

    @torch.inference_mode()
    def forward(self, rgb: torch.Tensor, intrinsics: torch.Tensor, *, microbatch: int = 8) -> dict[str, torch.Tensor]:
        """Run independent monocular DA3 inference on RGB [N,3,H,W] in [-1,1] and K [N,3,3]."""
        height, width = rgb.shape[-2:]
        device = next(self.network.parameters()).device
        dtype = torch.bfloat16 if device.type == "cuda" and torch.cuda.is_bf16_supported() else torch.float16
        depths, feats = [], []
        for start in range(0, len(rgb), microbatch):
            src = rgb[start : start + microbatch]
            src_k = intrinsics[start : start + microbatch]
            imgs_u8 = ((src.detach().float().cpu() + 1.0) * 127.5).round().clamp(0, 255).to(torch.uint8).permute(0, 2, 3, 1).numpy()
            image, _, processed_k = self.processor(
                list(imgs_u8),
                intrinsics=src_k.detach().float().cpu().numpy(),
                process_res=self.process_res,
                process_res_method="upper_bound_resize",
                sequential=True,
                num_workers=1,
                print_progress=False,
            )
            image = image.to(device=device, dtype=torch.float32)[:, None]
            with torch.autocast(device_type=device.type, dtype=dtype, enabled=device.type == "cuda"):
                output = self.network(image, export_feat_layers=[23], infer_gs=False)
            k = processed_k.to(device=device, dtype=torch.float32)
            focal = (k[:, 0, 0] + k[:, 1, 1]) * 0.5
            metric = output["depth"][:, 0].float() * (focal[:, None, None] / 300.0)
            metric = F.interpolate(metric[:, None], (height, width), mode="bilinear", align_corners=False)
            feat = output["aux"]["feat_layer_23"][:, 0].permute(0, 3, 1, 2).contiguous()
            depths.append(metric)
            feats.append(feat.detach())
        return {"depth": torch.cat(depths, dim=0), "features": torch.cat(feats, dim=0)}
