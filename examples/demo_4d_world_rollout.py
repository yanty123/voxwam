#!/usr/bin/env python3
"""Standalone Demo 2: Action-Conditioned 4D Occupancy World Simulation (t0 -> F1..F8 + 16 cm 3D Displacement)."""
from __future__ import annotations

import argparse
import numpy as np
import torch

from voxwam import VoxWAMWorldModel, export_voxel_html


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--world-model", required=True, help="Local dir or HF repo (e.g. VoxWAM/VoxWAM-WM-LIBERO)")
    parser.add_argument("--vae-model", required=True, help="Local dir or HF repo (e.g. VoxWAM/VoxWAM-VAE-ABC8)")
    parser.add_argument("--umt5-model", default="google/umt5-xxl", help="UMT5-XXL text encoder path or HF ID")
    parser.add_argument("--sample-npz", required=True, help="Input .npz with current_occ, future_robot_occ, rgb_current, patch_geometry, patch_valid, frame_times, instruction")
    parser.add_argument("--output-html", default="world_rollout_4d.html")
    parser.add_argument("--euler-steps", type=int, default=20)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()

    wm = VoxWAMWorldModel.from_pretrained(
        args.world_model,
        vae_repo_or_dir=args.vae_model,
        umt5_repo_or_dir=args.umt5_model,
        device=args.device,
    )
    sample = np.load(args.sample_npz, allow_pickle=False)
    cur_occ = torch.from_numpy(sample["current_occ"])          # [1, 19, 1, 88, 72, 64]
    fut_rob = torch.from_numpy(sample["future_robot_occ"])     # [1, 19, 8, 88, 72, 64]
    out = wm.simulate(
        current_occ=cur_occ,
        future_robot_occ=fut_rob,
        rgb_current=torch.from_numpy(sample["rgb_current"]),
        patch_geometry=torch.from_numpy(sample["patch_geometry"]),
        patch_valid=torch.from_numpy(sample["patch_valid"]),
        frame_times=torch.from_numpy(sample["frame_times"]),
        instruction=str(sample["instruction"].item()),
        euler_steps=args.euler_steps,
        seed=args.seed,
    )
    seq_9 = torch.cat((cur_occ[0].bool(), out["future_occ"][0].cpu()), dim=1).numpy()  # [19, 9, 88, 72, 64]
    disp = out["displacement_16cm"][0].cpu().numpy()  # [3, 8, 11, 9, 8] meters
    html_path = export_voxel_html(seq_9, args.output_html, title="VoxWAM-WM 4D Occupancy Rollout (t0 -> F8)")
    print(f"Rollout shape={seq_9.shape}, max 16cm displacement={float(np.linalg.norm(disp, axis=0).max())*100:.2f} cm. Viewer: {html_path}")


if __name__ == "__main__":
    main()
