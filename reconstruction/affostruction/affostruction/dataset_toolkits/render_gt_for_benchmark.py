#!/usr/bin/env python3
"""
Render ground truth views for Toys4k test split matching benchmark_inference.py camera parameters.

This script renders the original 3D assets with the exact same camera configuration used
in benchmark_inference.py to enable fair comparison between predictions and ground truth.

The mesh coordinate system is transformed in the Blender script:
- GT mesh: -Y (front), +Z (up)  →  Prediction: +Z (front), +Y (up)
- This is done by rotating 90° around X-axis

Camera parameters (matching render_utils.render_snapshot with r=2, fov=40):
- Resolution: 512x512
- Radius: 2
- FOV: 40 degrees
- 4 views: yaw = [0, π/2, π, 3π/2] + offset (horizontal rotation)
- Yaw offset: -16/180 × π
- Pitch: 20/180 × π (fixed)
- Background: black (0, 0, 0) RGB
"""

import os
import sys
import json
import argparse
import subprocess
import numpy as np
import pandas as pd
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor, as_completed
from tqdm import tqdm


def get_camera_views(r=2, fov=40, offset=(-16 / 180 * np.pi, 20 / 180 * np.pi)):
    """
    Calculate camera views matching render_utils.render_snapshot().

    Args:
        r: Camera radius from origin
        fov: Field of view in degrees
        offset: (yaw_offset, pitch) tuple in radians

    Returns:
        List of dicts with camera parameters
    """
    # Rotate yaw (horizontal rotation around the object)
    yaw_base = [0, np.pi / 2, np.pi, 3 * np.pi / 2]  # 0°, 90°, 180°, 270°
    yaw_offset = offset[0]
    pitch = offset[1]

    views = []
    for yaw in yaw_base:
        views.append(
            {
                "yaw": float(yaw + yaw_offset),
                "pitch": float(pitch),
                "radius": float(r),
                "fov": float(np.deg2rad(fov)),  # Convert to radians for Blender
            }
        )

    return views


def render_sample(
    blend_file, sha256, output_dir, blender_path, render_script, resolution=512, debug=False
):
    """
    Render a single sample with Blender.

    Args:
        blend_file: Path to .blend file
        sha256: SHA256 hash identifier
        output_dir: Base output directory
        blender_path: Path to Blender executable
        render_script: Path to Blender render script
        resolution: Image resolution (default 512)
        debug: Enable verbose debug output

    Returns:
        Dict with sha256 and status
    """
    sample_output_dir = Path(output_dir) / sha256
    sample_output_dir.mkdir(parents=True, exist_ok=True)

    if debug:
        print(f"\n{'='*80}")
        print(f"DEBUG: Rendering sample {sha256}")
        print(f"{'='*80}")
        print(f"Blend file: {blend_file}")
        print(f"Output dir: {sample_output_dir}")

    # Check if already rendered
    expected_views = [sample_output_dir / f"view_{i}.png" for i in range(4)]
    if all(view.exists() for view in expected_views):
        if debug:
            print("All views already exist, skipping...")
        return {"sha256": sha256, "status": "skipped", "message": "Already rendered"}

    # Get camera views matching benchmark_inference.py
    views = get_camera_views(r=2, fov=40)
    views_json = json.dumps(views)

    if debug:
        print(f"\nCamera views:")
        for i, view in enumerate(views):
            print(
                f"  View {i}: yaw={view['yaw']:.4f}, pitch={view['pitch']:.4f}, "
                f"radius={view['radius']}, fov={view['fov']:.4f}"
            )

    # Prepare Blender command
    cmd = [
        blender_path,
        "--background",
        blend_file,
        "--python",
        render_script,
        "--",
        "--views",
        views_json,
        "--object",
        blend_file,
        "--output_folder",
        str(sample_output_dir),
        "--resolution",
        str(resolution),
        "--engine",
        "CYCLES",
    ]

    if debug:
        print(f"\nBlender command:")
        print(" ".join(cmd))
        print(f"\n{'='*80}")
        print("Running Blender (output will be shown below)...")
        print(f"{'='*80}\n")

    try:
        result = subprocess.run(
            cmd,
            stdout=subprocess.PIPE if not debug else None,
            stderr=subprocess.PIPE if not debug else None,
            timeout=300,  # 5 minute timeout per sample
            check=True,
        )

        # Rename files from 000.png, 001.png, etc. to view_0.png, view_1.png, etc.
        for i in range(4):
            src = sample_output_dir / f"{i:03d}.png"
            dst = sample_output_dir / f"view_{i}.png"
            if src.exists():
                if dst.exists():
                    dst.unlink()  # Remove existing file
                src.rename(dst)

        # Verify all views were rendered
        if not all(view.exists() for view in expected_views):
            return {"sha256": sha256, "status": "error", "message": "Not all views were rendered"}

        # Clean up transforms.json if we don't need it
        transforms_path = sample_output_dir / "transforms.json"
        if transforms_path.exists():
            transforms_path.unlink()

        return {"sha256": sha256, "status": "success", "message": "Rendered successfully"}

    except subprocess.TimeoutExpired:
        return {"sha256": sha256, "status": "error", "message": "Timeout"}
    except subprocess.CalledProcessError as e:
        return {
            "sha256": sha256,
            "status": "error",
            "message": f"Blender error: {e.stderr.decode()[:200]}",
        }
    except Exception as e:
        return {"sha256": sha256, "status": "error", "message": str(e)}


def load_test_samples(data_root):
    """
    Load Toys4k test split samples that have valid transforms.json.

    Args:
        data_root: Root directory containing toys4k data

    Returns:
        DataFrame with sha256 and local_path columns
    """
    metadata_path = Path(data_root) / "metadata.csv"

    if not metadata_path.exists():
        raise FileNotFoundError(f"Metadata not found: {metadata_path}")

    metadata = pd.read_csv(metadata_path)

    # Filter for test split
    test_metadata = metadata[metadata["split"] == "test"].copy()

    print(f"Found {len(test_metadata)} test samples")

    # Verify transforms.json exists for each sample
    valid_samples = []
    for _, row in test_metadata.iterrows():
        sha256 = row["sha256"]
        # Check if renders_cond exists (which means transforms.json was successfully created)
        renders_cond_dir = Path(data_root) / "renders_cond" / sha256
        if renders_cond_dir.exists() and (renders_cond_dir / "transforms.json").exists():
            valid_samples.append({"sha256": sha256, "local_path": row["local_path"]})

    print(f"Found {len(valid_samples)} valid test samples with transforms.json")

    return pd.DataFrame(valid_samples)


def main():
    parser = argparse.ArgumentParser(
        description="Render Toys4k ground truth for benchmark comparison"
    )
    parser.add_argument(
        "--data-root",
        type=str,
        default="/path/to/datasets/trellis/toys4k",
        help="Root directory for Toys4k dataset",
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default="/path/to/results/AffordanceRGBD/benchmark/toys4k/gt/renders",
        help="Output directory for rendered images",
    )
    parser.add_argument(
        "--blender-path",
        type=str,
        default="/tmp/blender-3.0.1-linux-x64/blender",
        help="Path to Blender executable",
    )
    parser.add_argument(
        "--render-script",
        type=str,
        default=None,
        help="Path to Blender render script (default: auto-detect)",
    )
    parser.add_argument(
        "--resolution", type=int, default=512, help="Image resolution (default: 512)"
    )
    parser.add_argument(
        "--max-workers",
        type=int,
        default=8,
        help="Maximum number of parallel workers (default: 8)",
    )
    parser.add_argument(
        "--limit", type=int, default=None, help="Limit number of samples to render (for testing)"
    )
    parser.add_argument(
        "--debug-sha256",
        type=str,
        default=None,
        help="Debug a specific sample by SHA256 hash (renders only this sample with verbose output)",
    )

    args = parser.parse_args()

    # Auto-detect render script path (use render_gt_simple.py - same as render.py but with black background)
    if args.render_script is None:
        script_dir = Path(__file__).parent
        render_script = script_dir / "blender_script" / "render_gt_simple.py"
        if not render_script.exists():
            raise FileNotFoundError(f"Render script not found: {render_script}")
        args.render_script = str(render_script)

    # Load test samples
    print("Loading test samples...")
    test_samples = load_test_samples(args.data_root)

    # Filter for debug mode
    if args.debug_sha256:
        test_samples = test_samples[test_samples["sha256"] == args.debug_sha256]
        if len(test_samples) == 0:
            print(f"ERROR: Sample with SHA256 '{args.debug_sha256}' not found in test split")
            return
        print(f"DEBUG MODE: Processing only sample {args.debug_sha256}")
        args.max_workers = 1  # Force single worker for debugging
    elif args.limit:
        test_samples = test_samples.head(args.limit)
        print(f"Limited to {len(test_samples)} samples for testing")

    # Prepare output directory
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    # Render samples in parallel
    print(f"\nRendering {len(test_samples)} samples with {args.max_workers} workers...")
    print(f"Camera parameters: r=2, fov=40°, resolution={args.resolution}x{args.resolution}")
    print(f"Background: black RGB")
    print(f"Output: {output_dir}\n")

    results = []
    with ThreadPoolExecutor(max_workers=args.max_workers) as executor:
        futures = {}

        for _, row in test_samples.iterrows():
            sha256 = row["sha256"]
            blend_file = Path(args.data_root) / row["local_path"]

            if not blend_file.exists():
                results.append(
                    {
                        "sha256": sha256,
                        "status": "error",
                        "message": f"Blend file not found: {blend_file}",
                    }
                )
                continue

            future = executor.submit(
                render_sample,
                str(blend_file),
                sha256,
                args.output_dir,
                args.blender_path,
                args.render_script,
                args.resolution,
                debug=bool(args.debug_sha256),
            )
            futures[future] = sha256

        # Progress bar
        with tqdm(total=len(futures), desc="Rendering") as pbar:
            for future in as_completed(futures):
                result = future.result()
                results.append(result)

                # Update progress bar with status
                status = result["status"]
                if status == "success":
                    pbar.set_postfix({"✓": "success"})
                elif status == "skipped":
                    pbar.set_postfix({"○": "skipped"})
                else:
                    pbar.set_postfix({"✗": result["message"][:30]})

                pbar.update(1)

    # Summary
    results_df = pd.DataFrame(results)
    print("\n" + "=" * 80)
    print("RENDERING SUMMARY")
    print("=" * 80)
    print(results_df["status"].value_counts().to_string())
    print("=" * 80)

    # Save results log
    log_path = output_dir / "rendering_log.csv"
    results_df.to_csv(log_path, index=False)
    print(f"\nDetailed log saved to: {log_path}")

    # Print errors if any
    errors = results_df[results_df["status"] == "error"]
    if len(errors) > 0:
        print(f"\n{len(errors)} errors occurred. First 10:")
        for _, row in errors.head(10).iterrows():
            print(f"  {row['sha256']}: {row['message']}")


if __name__ == "__main__":
    main()
