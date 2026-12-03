"""Smoke tests for VoxWAM inference package (runs cleanly even on CPU-only dev hosts)."""
from __future__ import annotations

import json
from pathlib import Path
import sys
import unittest

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))


class VoxWAMReleaseSanityTest(unittest.TestCase):
    def test_no_internal_path_or_cluster_leaks(self) -> None:
        forbidden = ("/mnt/", "/cfs/", "/Users/", "/home/", "BEGIN PRIVATE KEY")
        for p in REPO_ROOT.rglob("*"):
            if not p.is_file() or p.name == "test_inference_smoke.py":
                continue
            if p.suffix in (".py", ".yaml", ".yml", ".json", ".md", ".toml"):
                text = p.read_text(encoding="utf-8", errors="ignore")
                for bad in forbidden:
                    self.assertNotIn(bad, text, f"Forbidden internal string {bad!r} found in {p}")

    def test_latent_stats_files_valid(self) -> None:
        stats_dir = REPO_ROOT / "configs/latent_stats"
        data = json.loads((stats_dir / "libero.json").read_text(encoding="utf-8"))
        self.assertEqual(len(data["mean"]), 16)
        self.assertEqual(len(data["std"]), 16)
        self.assertTrue(all(x > 0 for x in data["std"]))
        self.assertEqual(data["shape_zyx"], [88, 72, 64])
        self.assertEqual(data["latent_shape_zyx"], [11, 9, 8])

    def test_action_math_roundtrip(self) -> None:
        try:
            import numpy as np
        except ImportError:
            self.skipTest("numpy not installed in this environment")
        from voxwam.policy.action_math import decode_command, relative_command

        anchor_pos = np.array([0.25, -0.1, 0.4], dtype=np.float64)
        anchor_rot = np.eye(3, dtype=np.float64)
        target_pos = np.array([0.31, -0.05, 0.48], dtype=np.float64)
        theta = 0.35
        target_rot = np.array([[np.cos(theta), -np.sin(theta), 0], [np.sin(theta), np.cos(theta), 0], [0, 0, 1]])
        rel = relative_command(target_pos, target_rot, 0.8, anchor_pos, anchor_rot)
        dec_pos, dec_rot, dec_open = decode_command(rel, anchor_pos, anchor_rot)
        self.assertTrue(np.allclose(dec_pos, target_pos, atol=1e-5))
        self.assertTrue(np.allclose(dec_rot, target_rot, atol=1e-5))
        self.assertAlmostEqual(float(dec_open), 0.8, places=5)

    def test_torch_model_shapes_if_available(self) -> None:
        try:
            import torch
        except ImportError:
            self.skipTest("torch not installed in this environment")
        from voxwam.codec import UnifiedSemanticVAE
        from voxwam.perception import PerceptionConfig, RGBToOccupancy
        from voxwam.world_model import WanConditionedWorld, WanSpacetimeDiT

        vae = UnifiedSemanticVAE(base_channels=16, latent_channels=16).eval()
        occ = torch.zeros(1, 19, 1, 16, 16, 16)
        out = vae(occ, sample=False)
        self.assertEqual(tuple(out.mean.shape), (1, 16, 1, 2, 2, 2))
        self.assertEqual(tuple(out.logits.shape), (1, 19, 1, 16, 16, 16))

        dit = WanSpacetimeDiT(hidden_dim=64, depth=2, num_heads=4, max_shape_zyx=(2, 2, 2))
        wm = WanConditionedWorld(dit, rgb_width=8, text_input_dim=32).eval()
        pred = wm(
            torch.randn(1, 16, 8, 2, 2, 2),
            torch.tensor([500.0]),
            history=torch.randn(1, 16, 1, 2, 2, 2),
            condition_inputs={
                "text_context": torch.randn(1, 4, 32),
                "text_mask": torch.ones(1, 4, dtype=torch.bool),
                "rgb_history": torch.randn(1, 2, 1, 3, 32, 32),
                "rgb_patch_geometry": torch.randn(1, 2, 1, 16, 27),
                "rgb_patch_valid": torch.ones(1, 2, 1, 16, dtype=torch.bool),
            },
            robot_condition=torch.randn(1, 16, 9, 2, 2, 2),
            frame_times=torch.arange(9, dtype=torch.float32)[None] * 0.2,
        )
        self.assertEqual(tuple(pred.velocity.shape), (1, 16, 8, 2, 2, 2))
        self.assertEqual(tuple(pred.flow.shape), (1, 3, 8, 2, 2, 2))

        perc = RGBToOccupancy(PerceptionConfig(shape_zyx=(16, 16, 16), prior_feature_channels=16, rgb_channels=16, prior_channels=16, volume_channels=16, middle_channels=16, coarse_channels=16, output_channels=24)).eval()
        k = torch.eye(3)[None, None].repeat(1, 2, 1, 1)
        k[..., 0, 0] = 32.0
        k[..., 1, 1] = 32.0
        k[..., 0, 2] = 16.0
        k[..., 1, 2] = 16.0
        pout = perc(
            rgb=torch.zeros(1, 2, 3, 32, 32),
            depth=torch.ones(1, 2, 32, 32),
            features=torch.zeros(1, 2, 16, 8, 8),
            intrinsics=k,
            T_workspace_camera=torch.eye(4)[None, None].repeat(1, 2, 1, 1),
            return_packed_features=False,
        )
        self.assertEqual(tuple(pout["occupancy_logits"].shape), (1, 19, 1, 16, 16, 16))


if __name__ == "__main__":
    unittest.main()
