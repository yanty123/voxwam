<div align="center">

<h1>VoxWAM: 4D Semantic Occupancy Fields for World-Action Manipulation from Multi-View RGB</h1>

<p>
  <a href="VoxWAM.pdf"><img src="https://img.shields.io/badge/Paper-PDF-b31b1b" alt="Paper (PDF)"></a>
  <a href="https://yanty123.github.io/voxwam/"><img src="https://img.shields.io/badge/Project-Page-257de0" alt="Project Page"></a>
  <a href="https://huggingface.co/yanty123/voxwam"><img src="https://img.shields.io/badge/Models-HuggingFace-f59e0b" alt="HuggingFace Models"></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/License-Apache_2.0-0aac23" alt="License"></a>
</p>

<p><strong>Official LIBERO Inference Release</strong> — Calibrated RGB-to-3D Semantic Occupancy Perception, Action-Conditioned 4D World Simulation (<code>VoxWAM-WM</code>), and Occupancy-Native Closed-Loop Policies.</p>

</div>

---

## Highlights

- **Pure Calibrated Multi-View RGB (Zero Depth Sensors):** Reconstructs dense $2\,\text{cm}$, $19$-class metric 3D semantic occupancy ($88\times 72\times 64$) via depth-guided lifting and 4-crop volumetric zoom (**`95.68%`** post-VAE semantic IoU and **`92.74%`** target recall on LIBERO).
- **Action-Conditioned 4D World Model (`VoxWAM-WM`):** Conditions a 16-layer 4D spatiotemporal DiT (`160.4M` parameters) on swept 3D robot volumes inside a shared causal 3D Occupancy VAE latent space. It predicts object transport, drawer articulation, clearance, and 3D displacement (**`70.65%`** dynamic New F1, **`97.52%`** Object IoU, **`3.82%`** Ghost, **`4.92 cm`** displacement EPE on LIBERO).
- **Compact & View-Invariant Closed-Loop Policy (`0.8B`):** The release uses the Route C continuation checkpoint (EMA step 4500), trained with terminal action supervision and synchronized language inputs. All three results use this checkpoint and calibrated RGB.
  - **Standard LIBERO (4 suites):** **`98.35%`** (1,967/2,000)
  - **Full official LIBERO-Plus:** **`87.34%`** (8,760/10,030)
  - **LIBERO-Plus Camera Viewpoints:** **`92.62%`** (1,481/1,599)
- **Consumer-GPU profile:** The single-stream policy variant used **5.4 GiB allocated VRAM** in eager mode and reached **184 ms P50** after optimization on one RTX 5090 D v2. The profiled variant is separate from the full-context checkpoint below.

---

## Repository Layout

```text
VoxWAM/
├── configs/
│   ├── taxonomy_strict19.yaml         # 2 cm workspace lattice (88x72x64 ZYX) & 19 semantic classes
│   ├── latent_stats/libero.json       # Train-only 16-ch VAE normalization statistics for LIBERO
│   ├── perception_libero.yaml         # Calibrated dual-512 RGB -> 3D semantic occupancy config
│   ├── world_model_4d.yaml            # VoxWAM-WM 4D simulation config
│   └── policy_libero_rgb.yaml         # Closed-loop calibrated RGB policy config
├── src/voxwam/
│   ├── pipelines.py                   # VoxWAMPerception, VoxWAMWorldModel, VoxWAMPolicyPipeline
│   ├── codec/                         # Causal 3D Occupancy VAE (ABC8) & point-history codec
│   ├── perception/                    # Frozen DA3 wrapper, depth-guided lifting, 4-crop Target-Zoom
│   ├── world_model/                   # 4D Spatiotemporal DiT, multimodal context, 20-step RF sampler
│   ├── policy/                        # Encoder-only Florence-2, Pre-RoPE policy, 10-step action expert, CUDA Graph accelerator
│   └── viz/export_html.py             # Zero-dependency interactive WebGL2 3D/4D HTML exporter
├── examples/
│   ├── demo_rgb_to_occ.py             # Demo 1: Calibrated RGB -> 3D occupancy + interactive HTML
│   ├── demo_4d_world_rollout.py       # Demo 2: Action-conditioned 4D world rollout (t0 -> F1..F8)
│   └── demo_rgb_to_action.py          # Demo 3: Full calibrated RGB -> Action chunk
├── scripts/
│   └── download_weights.py            # Download LIBERO SafeTensors bundles from HuggingFace Hub
└── tests/
    └── test_inference_smoke.py
```

---

## Installation

```bash
conda create -n voxwam python=3.10 -y
conda activate voxwam

# Install PyTorch matching your CUDA toolkit (tested with PyTorch 2.7.1 + CUDA 12.8)
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu128

# Install VoxWAM inference package
pip install -e .

# Install Depth Anything 3 (frozen monocular geometry prior)
pip install git+https://github.com/ByteDance-Seed/Depth-Anything-3.git
```

---

## Released Checkpoints (LIBERO)

The [model repository](https://huggingface.co/yanty123/voxwam) stores one folder per checkpoint in inference-only **SafeTensors** format. The policy and world model use EMA weights. The packages omit optimizer states and training-only auxiliary heads.

| Model ID | Module | Params | Description / Primary Metric |
|---|---|---:|---|
| `VoxWAM-VAE-ABC8` | Causal 3D Occupancy VAE | 140.6M | Shared spatial-$8\times$ / temporal-$1\times$ codec (`98.86%` GT→VAE IoU; 57.5M encoder used by policy) |
| `VoxWAM-History-Codec` | Point-History Encoder | 1.9M | Frozen continuous-time gripper/keypoint history codec (`max_time=3.0s`) |
| `VoxWAM-Perc-LIBERO` | RGB → 3D Perception | 2.4M* | Prototype-specialized LIBERO frontend (`95.68%` post-VAE IoU, `92.74%` target recall) |
| `VoxWAM-WM-LIBERO` | 4D World Model (`VoxWAM-WM`) | 160.4M | LIBERO 4D DiT (`70.65%` New F1, `97.52%` Obj IoU, `3.82%` Ghost, `4.92 cm` 3D displacement EPE) |
| `VoxWAM-Policy-LIBERO-RGB` | Manipulation Policy (Route C) | 801.2M | Continuation EMA4500 (`98.35%` LIBERO, `87.34%` full LIBERO-Plus, `92.62%` Camera Viewpoints) |

*\*Paired with frozen `DA3METRIC-LARGE` (334M). Policy checkpoints bundle their fine-tuned encoder-only Florence-2 weights plus lightweight tokenizer/config metadata, avoiding duplicate Florence downloads.*

After the weight files are available on the Hub, download the LIBERO inference bundle into `./checkpoints`:

```bash
python scripts/download_weights.py --output-dir checkpoints
```

---

## Quickstart

### 1. Calibrated Multi-View RGB → 3D Semantic Occupancy

```python
from voxwam import VoxWAMPerception, export_voxel_html

perc = VoxWAMPerception.from_pretrained(
    "checkpoints/VoxWAM-Perc-LIBERO",
    da3_checkpoint="checkpoints/da3metric-large/model.safetensors",
    device="cuda",
)
out = perc.predict(rgb_uint8=rgb, intrinsics=K, extrinsics=T_ref_from_cam)
export_voxel_html(out["occupancy"][0].cpu().numpy(), "workspace_3d.html")
```

### 2. Action-Conditioned 4D World Simulation (`VoxWAM-WM`)

```python
from voxwam import VoxWAMWorldModel, export_voxel_html

wm = VoxWAMWorldModel.from_pretrained(
    "checkpoints/VoxWAM-WM-LIBERO",
    vae_repo_or_dir="checkpoints/VoxWAM-VAE-ABC8",
    umt5_repo_or_dir="google/umt5-xxl",
    device="cuda",
)
rollout = wm.simulate(
    current_occ=occ_t0,               # [1, 19, 1, 88, 72, 64]
    future_robot_occ=robot_f1_f8,     # [1, 19, 8, 88, 72, 64] swept robot volume
    rgb_current=rgb_ctx,
    patch_geometry=patch_geom,
    patch_valid=patch_valid,
    frame_times=frame_times_sec,      # [1, 9] physical timestamps
    instruction="put the yellow and white mug in the microwave and close it",
)
# rollout["future_occ"]: [1, 19, 8, 88, 72, 64] bool
# rollout["displacement_16cm"]: [1, 3, 8, 11, 9, 8] meters
```

### 3. Closed-Loop Calibrated RGB → Action Control

```python
from voxwam import VoxWAMPolicyPipeline

policy = VoxWAMPolicyPipeline.from_pretrained(
    "checkpoints/VoxWAM-Policy-LIBERO-RGB",
    vae_repo_or_dir="checkpoints/VoxWAM-VAE-ABC8",
    perception_repo_or_dir="checkpoints/VoxWAM-Perc-LIBERO",
    history_codec_repo_or_dir="checkpoints/VoxWAM-History-Codec",
    da3_checkpoint="checkpoints/da3metric-large/model.safetensors",
    umt5_repo_or_dir="google/umt5-xxl",
    acceleration_mode="compile_cudagraph",  # optional 3.4x action speedup
    device="cuda",
)
result = policy.infer(
    rgb_uint8=rgb_512,
    intrinsics=K_512,
    extrinsics=T_ref_from_cam,
    instruction="put the yellow and white mug in the microwave and close it",
    state20=proprio_20d,
    action_times=query_times_20,
    raw_history=history_tensors,
)
actions = result["actions20"]  # (20, 20) relative command chunk
```

---

## Citation

```bibtex
@misc{voxwam,
  title     = {VoxWAM: 4D Semantic Occupancy Fields for World-Action Manipulation from Multi-View RGB},
  author    = {VoxWAM Authors},
  note      = {Preprint}
}
```
