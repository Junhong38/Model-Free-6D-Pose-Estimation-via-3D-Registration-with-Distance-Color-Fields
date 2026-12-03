"""
Upload Affostruction model to HuggingFace Hub.

Usage:
    python scripts/upload_to_hf.py --repo_id chrockey/affostruction

    # Dry run (check files without uploading)
    python scripts/upload_to_hf.py --repo_id chrockey/affostruction --dry_run
"""

import argparse
import json
import shutil
from pathlib import Path

from huggingface_hub import HfApi, create_repo


def main():
    parser = argparse.ArgumentParser(description="Upload Affostruction to HuggingFace")
    parser.add_argument(
        "--repo_id",
        type=str,
        default="chrockey/affostruction",
        help="HuggingFace repo ID (e.g., chrockey/affostruction)",
    )
    parser.add_argument(
        "--checkpoint_dir",
        type=str,
        default="outputs/ss_flow_multiview-resampled_dinov2sparse-224_dit_B_16l8_fp16_b8_1m_affo",
        help="Path to checkpoint directory",
    )
    parser.add_argument(
        "--dry_run",
        action="store_true",
        help="Check files without uploading",
    )
    parser.add_argument(
        "--private",
        action="store_true",
        help="Create private repository",
    )
    args = parser.parse_args()

    checkpoint_dir = Path(args.checkpoint_dir)

    # Define files to upload
    config_path = checkpoint_dir / "config.json"
    ckpt_path = checkpoint_dir / "ckpts" / "denoiser_ema0.9999_step0805000.pt"

    # Verify files exist
    print("Checking files...")
    if not config_path.exists():
        raise FileNotFoundError(f"Config not found: {config_path}")
    if not ckpt_path.exists():
        raise FileNotFoundError(f"Checkpoint not found: {ckpt_path}")

    print(f"  config.json: {config_path} ({config_path.stat().st_size / 1024:.1f} KB)")
    print(
        f"  checkpoint: {ckpt_path} ({ckpt_path.stat().st_size / 1024 / 1024:.1f} MB)"
    )

    if args.dry_run:
        print("\n[Dry run] Would upload to:", args.repo_id)
        print("  - config.json")
        print("  - ckpts/denoiser_ema0.9999_step0805000.pt")
        return

    # Create temporary upload directory
    upload_dir = Path("tmp_upload")
    if upload_dir.exists():
        shutil.rmtree(upload_dir)
    upload_dir.mkdir()

    # Copy files
    print("\nPreparing files...")
    shutil.copy(config_path, upload_dir / "config.json")

    ckpts_dir = upload_dir / "ckpts"
    ckpts_dir.mkdir()
    shutil.copy(ckpt_path, ckpts_dir / ckpt_path.name)

    # Create README
    readme_content = """# Affostruction

Multi-view RGBD to 3D reconstruction with affordance grounding.

## Usage

```python
from affostruction import AffostructionPipeline

# Load pipeline
pipeline = AffostructionPipeline.from_pretrained("chrockey/affostruction")
pipeline.cuda()

# Run reconstruction
outputs = pipeline.run(input_dict)
mesh = outputs["mesh"][0]
gaussian = outputs["gaussian"][0]
```

## Input Format

```python
input_dict = {
    "images": List[PIL.Image],      # RGB images with alpha channel
    "depths": List[np.ndarray],     # Depth maps (0-1 normalized)
    "alphas": List[np.ndarray],     # Alpha masks
    "camera_params": List[dict],    # Camera parameters
}
```

## Model Details

- **Architecture**: DINOv2 sparse voxel + Flow matching
- **Input**: Multi-view RGBD (1-8 views)
- **Output**: 3D Gaussian + Mesh

## Citation

```bibtex
@misc{affostruction2024,
    title={Affostruction: Multi-view RGBD to 3D with Affordance Grounding},
    author={...},
    year={2024}
}
```
"""
    with open(upload_dir / "README.md", "w") as f:
        f.write(readme_content)

    # Upload to HuggingFace
    print(f"\nUploading to {args.repo_id}...")
    api = HfApi()

    # Create repo if not exists
    try:
        create_repo(args.repo_id, repo_type="model", private=args.private)
        print(f"Created repository: {args.repo_id}")
    except Exception as e:
        print(f"Repository exists or error: {e}")

    # Upload folder
    api.upload_folder(
        folder_path=str(upload_dir),
        repo_id=args.repo_id,
        repo_type="model",
    )

    print(f"\nDone! Model uploaded to: https://huggingface.co/{args.repo_id}")

    # Cleanup
    shutil.rmtree(upload_dir)


if __name__ == "__main__":
    main()
