#!/usr/bin/env python3
"""Standalone Demo 1: Calibrated Multi-View RGB -> 2 cm 19-Class 3D Semantic Occupancy + WebGL HTML."""
from __future__ import annotations

import argparse
from pathlib import Path
import numpy as np

from voxwam import VoxWAMPerception, export_voxel_html


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--perception-model", required=True, help="Local directory or HF repo ID (e.g. VoxWAM/VoxWAM-Perc-LIBERO)")
    parser.add_argument("--da3-checkpoint", required=True, help="Path to DA3METRIC-LARGE model.safetensors")
    parser.add_argument("--da3-source", default=None, help="Optional path to depth-anything-3 repo if not pip-installed")
    parser.add_argument("--sample-npz", required=True, help="Input .npz containing rgb_uint8 [V,H,W,3], K_cv [V,3,3], T_ref_from_cam [V,4,4]")
    parser.add_argument("--output-html", default="predicted_occ_3d.html", help="Output interactive WebGL2 HTML file")
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()

    pipe = VoxWAMPerception.from_pretrained(
        args.perception_model,
        da3_checkpoint=args.da3_checkpoint,
        da3_source=args.da3_source,
        device=args.device,
    )
    sample = np.load(args.sample_npz)
    out = pipe.predict(
        rgb_uint8=sample["rgb_uint8"],
        intrinsics=sample["K_cv"],
        extrinsics=sample["T_ref_from_cam"],
    )
    occ = out["occupancy"][0].cpu().numpy()  # [19, 1, 88, 72, 64]
    html_path = export_voxel_html(occ, args.output_html, title="VoxWAM Calibrated RGB -> 3D Semantic Occupancy")
    print(f"Predicted occupancy shape={occ.shape}, occupied voxels={int(occ.any(0).sum()):,}. Saved viewer to {html_path}")


if __name__ == "__main__":
    main()
