#!/usr/bin/env python3
"""Standalone Demo 3: End-to-End Calibrated RGB -> 3D Semantic Field -> Action Chunk (with optional CUDA Graph)."""
from __future__ import annotations

import argparse
import time
import numpy as np
import torch

from voxwam import VoxWAMPolicyPipeline, export_voxel_html


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--policy-model", required=True, help="Local dir or HF repo (e.g. VoxWAM/VoxWAM-Policy-LIBERO-RGB)")
    parser.add_argument("--vae-model", required=True, help="Local dir or HF repo (VoxWAM-VAE-ABC8)")
    parser.add_argument("--perception-model", required=True, help="Local dir or HF repo (VoxWAM-Perc-LIBERO)")
    parser.add_argument("--history-codec", required=True, help="Local dir or HF repo (VoxWAM-History-Codec)")
    parser.add_argument("--da3-checkpoint", required=True, help="Path to DA3METRIC-LARGE model.safetensors")
    parser.add_argument("--da3-source", default=None)
    parser.add_argument("--umt5-model", default="google/umt5-xxl")
    parser.add_argument("--sample-npz", required=True, help="Saved raw RGB + calibration + proprioception + history packet")
    parser.add_argument("--accel", choices=("eager", "compile", "cudagraph", "compile_cudagraph"), default="eager")
    parser.add_argument("--output-html", default=None, help="Optional HTML export for predicted workspace occupancy")
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()

    pipe = VoxWAMPolicyPipeline.from_pretrained(
        args.policy_model,
        vae_repo_or_dir=args.vae_model,
        perception_repo_or_dir=args.perception_model,
        history_codec_repo_or_dir=args.history_codec,
        da3_checkpoint=args.da3_checkpoint,
        da3_source=args.da3_source,
        umt5_repo_or_dir=args.umt5_model,
        device=args.device,
        acceleration_mode=args.accel,
    )
    s = np.load(args.sample_npz, allow_pickle=False)
    raw_history = {
        "current_xyz": torch.from_numpy(s["history_current_xyz"])[None],
        "past_xyz": torch.from_numpy(s["history_past_xyz"])[None],
        "history_times": torch.from_numpy(s["history_times"])[None],
        "history_valid": torch.from_numpy(s["history_valid"])[None],
        "point_valid": torch.from_numpy(s["history_point_valid"])[None],
    }

    t0 = time.perf_counter()
    out = pipe.infer(
        rgb_uint8=s["rgb_uint8"],
        intrinsics=s["K_cv"],
        extrinsics=s["T_ref_from_cam"],
        instruction=str(s["instruction"].item()),
        state20=s["state20"],
        action_times=s["action_times"],
        raw_history=raw_history,
        anchor_position=s["anchor_position"] if "anchor_position" in s else None,
        anchor_rotation=s["anchor_rotation"] if "anchor_rotation" in s else None,
        T_world_from_robot=s["T_world_from_robot"] if "T_world_from_robot" in s else None,
    )
    dt_ms = (time.perf_counter() - t0) * 1000.0
    print(f"Inference completed in {dt_ms:.1f} ms | actions20 shape={out['actions20'].shape} | execute_prefix={out['execute_prefix']}")
    if "osc_commands" in out:
        print(f"Decoded absolute OSC commands shape={out['osc_commands'].shape}, first step={np.round(out['osc_commands'][0], 4)}")
    if args.output_html:
        export_voxel_html(out["occupancy"], args.output_html, title="VoxWAM Policy Predicted Workspace Occupancy")
        print(f"Exported predicted workspace HTML to {args.output_html}")


if __name__ == "__main__":
    main()
