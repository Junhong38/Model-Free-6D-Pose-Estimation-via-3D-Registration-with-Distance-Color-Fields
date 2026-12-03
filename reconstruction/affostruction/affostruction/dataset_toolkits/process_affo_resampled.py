#!/usr/bin/env python3
"""
Regenerate voxels from original mesh using triangle mesh voxelization.

This script loads the already-processed mesh from renders_cond/{sha256}/mesh.ply
and creates new voxels using Open3D's create_from_triangle_mesh_within_bounds
to avoid holes in the surface. Saves to voxels_resampled/ directory.

IMPORTANT: This script only regenerates voxels. All other data (renders_cond,
affordances, etc.) should already exist from process_affo.py.

Usage:
    # Single node processing
    python process_affo_resampled.py Affo \
        --output_dir ~/datasets/trellis/affo \
        --max_workers 16

    # Multi-node processing (node 0 of 4)
    python process_affo_resampled.py Affo \
        --output_dir ~/datasets/trellis/affo \
        --rank 0 --world_size 4 --max_workers 16
"""

import os
import sys
import time
import importlib
import argparse
from pathlib import Path
from easydict import EasyDict as edict
from functools import partial

import numpy as np
import pandas as pd
import open3d as o3d
import utils3d


def voxelize_from_mesh(file_identifier, sha256, tar_path, glb_path, output_dir, force=False):
    """
    Voxelize mesh using triangle mesh method (following voxelize.py).

    Args:
        file_identifier: Object UID (not used, for compatibility)
        sha256: SHA256 hash
        tar_path: Path to tar.gz file (not used, for compatibility)
        glb_path: Path to glb file (not used, for compatibility)
        output_dir: Base output directory
        force: If True, overwrite existing files

    Returns:
        dict with processing results or None on failure/skip
    """
    try:
        output_dir = Path(output_dir)
        mesh_path = output_dir / "renders_cond" / sha256 / "mesh.ply"
        voxels_resampled_dir = output_dir / "voxels_resampled"
        voxel_output_path = voxels_resampled_dir / f"{sha256}.ply"

        # Check if mesh exists
        if not mesh_path.exists():
            print(f"Mesh not found: {mesh_path}")
            return None

        # Check if already processed (unless force=True)
        if not force and voxel_output_path.exists():
            # Already processed, load and return stats
            pts = utils3d.io.read_ply(str(voxel_output_path))[0]
            return {
                "sha256": sha256,
                "voxelized_resampled": True,
                "num_voxels": len(pts),
            }

        # Create output directory
        voxels_resampled_dir.mkdir(parents=True, exist_ok=True)

        # Load mesh
        mesh = o3d.io.read_triangle_mesh(str(mesh_path))

        # Clamp vertices to the range [-0.5, 0.5] (following voxelize.py)
        vertices = np.clip(np.asarray(mesh.vertices), -0.5 + 1e-6, 0.5 - 1e-6)
        mesh.vertices = o3d.utility.Vector3dVector(vertices)

        # Create voxel grid from triangle mesh
        voxel_grid = o3d.geometry.VoxelGrid.create_from_triangle_mesh_within_bounds(
            mesh, voxel_size=1 / 64, min_bound=(-0.5, -0.5, -0.5), max_bound=(0.5, 0.5, 0.5)
        )

        # Extract voxel grid indices
        voxel_indices = np.array([voxel.grid_index for voxel in voxel_grid.get_voxels()])

        # Verify bounds
        assert np.all(voxel_indices >= 0) and np.all(
            voxel_indices < 64
        ), "Some voxel indices are out of bounds"

        # Convert to normalized coordinates
        vertices_normalized = (voxel_indices + 0.5) / 64 - 0.5

        # Save voxels
        utils3d.io.write_ply(str(voxel_output_path), vertices_normalized)

        return {
            "sha256": sha256,
            "voxelized_resampled": True,
            "num_voxels": len(vertices_normalized),
        }

    except Exception as e:
        print(f"Error processing {sha256}: {e}")
        import traceback

        traceback.print_exc()
        return None


if __name__ == "__main__":
    dataset_utils = importlib.import_module(f"datasets.{sys.argv[1]}")

    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--output_dir", type=str, required=True, help="Directory with processed Affo data"
    )
    parser.add_argument(
        "--skip_existing", action="store_true", help="Skip already processed samples"
    )
    dataset_utils.add_args(parser)
    parser.add_argument(
        "--rank", type=int, default=0, help="Rank of this process in distributed processing"
    )
    parser.add_argument(
        "--world_size",
        type=int,
        default=1,
        help="Total number of processes in distributed processing",
    )
    parser.add_argument(
        "--max_workers", type=int, default=None, help="Maximum number of worker threads"
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="Force regenerate voxels (overwrite existing files)",
    )
    opt = parser.parse_args(sys.argv[2:])
    opt = edict(vars(opt))

    # Create output directory
    os.makedirs(os.path.join(opt.output_dir, "voxels_resampled"), exist_ok=True)

    # Load metadata
    metadata_path = os.path.join(opt.output_dir, "metadata.csv")
    if not os.path.exists(metadata_path):
        print(f"Error: metadata.csv not found at {metadata_path}")
        print("Please run process_affo.py first to generate metadata.")
        sys.exit(1)

    print("Loading metadata...")
    metadata = pd.read_csv(metadata_path)

    # Filter samples where mesh exists
    def mesh_exists(row):
        sha256 = row["sha256"]
        mesh_path = os.path.join(opt.output_dir, "renders_cond", sha256, "mesh.ply")
        return os.path.exists(mesh_path)

    before_count = len(metadata)
    metadata = metadata[metadata.apply(mesh_exists, axis=1)]
    print(f"Found {len(metadata)} samples with mesh.ply (out of {before_count} total)")

    if len(metadata) == 0:
        print("No samples found with mesh.ply. Run process_affo.py first.")
        sys.exit(1)

    # Filter by rank for distributed processing
    if opt.world_size > 1:
        metadata = metadata.iloc[opt.rank :: opt.world_size]
        print(f"Rank {opt.rank}/{opt.world_size}: Processing {len(metadata)} samples")

    # Filter already processed if requested
    if opt.skip_existing and not opt.force:

        def is_processed(row):
            sha256 = row["sha256"]
            voxel_path = os.path.join(opt.output_dir, "voxels_resampled", f"{sha256}.ply")
            return os.path.exists(voxel_path)

        before_count = len(metadata)
        metadata = metadata[~metadata.apply(is_processed, axis=1)]
        print(f"Skipping {before_count - len(metadata)} already processed samples")

    # Process all samples
    print(f"Processing {len(metadata)} samples...")
    if opt.force:
        print("Force mode: Overwriting existing voxels_resampled")

    timestamp = str(int(time.time()))

    # Create wrapper function to pass force parameter
    process_func = partial(voxelize_from_mesh, force=opt.force)

    records_df = dataset_utils.foreach_instance(
        metadata,
        opt.output_dir,
        process_func,
        max_workers=opt.max_workers,
        desc=f"Voxelizing from mesh (rank {opt.rank})",
    )

    # Save processing records
    if len(records_df) > 0:
        output_file = os.path.join(
            opt.output_dir, f"voxelized_resampled_{timestamp}_{opt.rank}.csv"
        )
        records_df.to_csv(output_file, index=False)
        print(f"Saved processing records to {output_file}")
        print(f"Successfully processed: {len(records_df)} samples")

        # Print statistics
        total_voxels = records_df["num_voxels"].sum()
        avg_voxels = records_df["num_voxels"].mean()
        print(f"\nStatistics:")
        print(f"  Total voxels: {total_voxels:,}")
        print(f"  Average voxels per sample: {avg_voxels:.1f}")
    else:
        print("No samples were successfully processed")

    print("\nProcessing complete!")
    print(f"Voxels saved to: {opt.output_dir}/voxels_resampled/")
