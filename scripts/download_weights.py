#!/usr/bin/env python3
"""Download official VoxWAM LIBERO inference SafeTensors weights from HuggingFace Hub."""
from __future__ import annotations

import argparse
from pathlib import Path

DEFAULT_REPO = "yanty123/voxwam"
ALL_MODELS = (
    "VoxWAM-VAE-ABC8",
    "VoxWAM-History-Codec",
    "VoxWAM-Perc-LIBERO",
    "VoxWAM-WM-LIBERO",
    "VoxWAM-Policy-LIBERO-RGB",
)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo", default=DEFAULT_REPO, help="Hugging Face model repository (owner/name)")
    parser.add_argument("--output-dir", type=Path, default=Path("checkpoints"))
    parser.add_argument("--models", nargs="+", default=list(ALL_MODELS), choices=ALL_MODELS)
    parser.add_argument("--revision", default="main")
    args = parser.parse_args()

    from huggingface_hub import snapshot_download

    args.output_dir.mkdir(parents=True, exist_ok=True)
    print(f"[DOWNLOAD] {args.repo} -> {args.output_dir}")
    snapshot_download(
        repo_id=args.repo,
        revision=args.revision,
        local_dir=str(args.output_dir),
        allow_patterns=[f"{model_id}/**" for model_id in args.models],
    )
    missing = [model_id for model_id in args.models
               if not (args.output_dir / model_id / "model.safetensors").is_file()]
    if missing:
        parser.exit(1, f"Weights are unavailable in {args.repo}: {', '.join(missing)}\n")
    print("Done.")


if __name__ == "__main__":
    main()
