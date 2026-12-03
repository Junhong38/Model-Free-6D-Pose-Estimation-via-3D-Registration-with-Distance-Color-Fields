#!/usr/bin/env python3
"""
Process a single Affo dataset sample to TRELLIS format.

This script converts Affo dataset (renders + mesh) to the standard format:
- renders_cond/{sha256}/: 40 RGB images, 2 depth map versions (original + alpha-filtered), mesh.ply, 2 transforms JSON files
- voxels/{sha256}.ply: Voxelized point cloud (from affordance annotation points)
- affordances/{sha256}/: heatmap.npy (voxel XYZ + 5 heatmaps), queries.json, visualization PLY files

Usage:
    python process_affo_sample.py --uid 0000c32fde7f45efb8d14e8ba737d50c --output_dir /tmp/affo_test
"""

import argparse
import hashlib
import json
import os
import re
import sys
import tarfile
from io import BytesIO
from pathlib import Path

import cv2
import matplotlib.pyplot as plt
import numpy as np
import open3d as o3d
from PIL import Image

# Add affordance_segmentation to path
affordance_root = Path(__file__).parent.parent / "affordance_segmentation"
sys.path.insert(0, str(affordance_root))

# Import from affordance_segmentation
from src.utils.io import read_mesh_trimesh, read_depth, read_cam_params


def compute_sha256_from_uid(uid: str) -> str:
    """Compute SHA256 hash from UID for consistency with other datasets."""
    return hashlib.sha256(uid.encode()).hexdigest()


def find_affo_files(uid: str, affo_base_dir: str):
    """
    Find tar.gz render file and glb mesh file for a given UID.

    Args:
        uid: Object UID (e.g., '0000c32fde7f45efb8d14e8ba737d50c')
        affo_base_dir: Base directory containing affo dataset

    Returns:
        dict with 'tar_path' and 'glb_path'
    """
    base_path = Path(affo_base_dir)

    # Search for tar.gz file
    tar_path = None
    for subdir in (base_path / "gobjaverse_reduced").iterdir():
        if subdir.is_dir():
            candidate = subdir / f"{uid}.tar.gz"
            if candidate.exists():
                tar_path = candidate
                break

    # Search for glb file
    glb_path = None
    for subdir in (base_path / "hf-objaverse-v1" / "glbs").iterdir():
        if subdir.is_dir():
            candidate = subdir / f"{uid}.glb"
            if candidate.exists():
                glb_path = candidate
                break

    if tar_path is None:
        raise FileNotFoundError(f"Could not find tar.gz file for UID {uid}")
    if glb_path is None:
        raise FileNotFoundError(f"Could not find glb file for UID {uid}")

    return {"tar_path": str(tar_path), "glb_path": str(glb_path)}


def process_affordance_annotations(uid: str, affo_base_dir: str, sha256: str, output_dir: str):
    """
    Process affordance annotations by applying coordinate transformation and voxelizing with heatmaps.

    Args:
        uid: Object UID
        affo_base_dir: Base directory of Affo dataset
        sha256: SHA256 hash for output directory
        output_dir: Base output directory

    Returns:
        dict with annotation_points_transformed, annotation_heatmaps, voxel_coords, voxel_heatmaps, or None
    """
    # Check if annotations exist
    annotation_dir = Path(affo_base_dir) / "annotations" / uid
    xyzc_path = annotation_dir / "xyzc.npy"
    queries_path = annotation_dir / "queries.json"

    if not xyzc_path.exists():
        print(f"No affordance annotations found for UID {uid}")
        return None

    print("\n==> Processing affordance annotations...")

    # Load annotation data
    xyzc = np.load(xyzc_path)  # Shape: (16384, 8) = XYZ (3) + 5 heatmaps
    xyz_annotation = xyzc[:, :3]  # Point cloud coordinates
    heatmaps_annotation = xyzc[:, 3:]  # 5 heatmap channels

    print(
        f"Loaded annotations: {xyzc.shape[0]} points, {heatmaps_annotation.shape[1]} heatmap channels"
    )
    print(f"  Annotation XYZ range: [{xyz_annotation.min():.3f}, {xyz_annotation.max():.3f}]")
    print(f"  Heatmap range: [{heatmaps_annotation.min():.3f}, {heatmaps_annotation.max():.3f}]")

    # Load queries
    with open(queries_path) as f:
        queries_data = json.load(f)
    queries = queries_data[0]["queries"]  # List of 5 query strings
    print(f"Loaded {len(queries)} affordance queries")

    # Transform annotation points from Unity to 3D-FUTURE coordinate system
    # Annotations are in Unity coords with range [-0.45, 0.45]
    # Target is 3D-FUTURE coords with range [-0.5, 0.5]

    # First, scale from [-0.45, 0.45] to [-0.5, 0.5]
    scale_factor = 0.5 / 0.45
    xyz_scaled = xyz_annotation * scale_factor

    print("\n==> Applying coordinate transformation...")
    print(f"  Scale factor: {scale_factor:.6f}")
    print(f"  Scaled XYZ range: [{xyz_scaled.min():.3f}, {xyz_scaled.max():.3f}]")

    # Apply Unity → 3D-FUTURE coordinate transformation: [x, y, z] → [x, -z, y]
    coord_transform = np.array(
        [
            [1, 0, 0],  # x' = x
            [0, 0, -1],  # y' = -z
            [0, 1, 0],  # z' = y
        ]
    )
    xyz_transformed = (coord_transform @ xyz_scaled.T).T

    print(f"  Transformed XYZ range: [{xyz_transformed.min():.3f}, {xyz_transformed.max():.3f}]")

    # Voxelize annotation points with heatmaps (resolution: 64³)
    print("\n==> Voxelizing annotation points with heatmaps (resolution: 64³)...")

    # Clamp points to valid range
    xyz_clamped = np.clip(xyz_transformed, -0.5 + 1e-6, 0.5 - 1e-6)

    # Convert to voxel grid indices [0, 64)
    voxel_indices = np.floor((xyz_clamped + 0.5) * 64).astype(np.int32)
    voxel_indices = np.clip(voxel_indices, 0, 63)

    # Use ravel to convert 3D indices to 1D hash keys for fast uniqueness check
    voxel_keys = np.ravel_multi_index(voxel_indices.T, (64, 64, 64))

    # Find unique voxels (keeps first occurrence for duplicates)
    _, unique_indices = np.unique(voxel_keys, return_index=True)

    # Get unique voxel indices and corresponding heatmaps
    voxel_indices_unique = voxel_indices[unique_indices]
    voxel_heatmaps = heatmaps_annotation[unique_indices]

    # Convert voxel indices to normalized coordinates (like voxelize.py)
    voxel_coords = (voxel_indices_unique + 0.5) / 64 - 0.5

    print(f"  Generated {len(voxel_coords)} unique voxels with heatmaps")
    print(f"  Voxel coords range: [{voxel_coords.min():.3f}, {voxel_coords.max():.3f}]")
    print(f"  Voxel heatmaps range: [{voxel_heatmaps.min():.3f}, {voxel_heatmaps.max():.3f}]")

    # Save results
    affordances_dir = Path(output_dir) / "affordances" / sha256
    affordances_dir.mkdir(parents=True, exist_ok=True)

    # Save voxel coordinates with heatmaps (XYZ + 5 heatmaps)
    voxel_xyzc = np.concatenate([voxel_coords, voxel_heatmaps], axis=1)
    heatmap_path = affordances_dir / "heatmap.npy"
    np.save(heatmap_path, voxel_xyzc.astype(np.float32))
    print(f"\n==> Saved voxel heatmaps to {heatmap_path}")
    print(f"  Shape: {voxel_xyzc.shape} (voxel XYZ + {voxel_heatmaps.shape[1]} heatmap channels)")

    # Save queries as JSON
    queries_output_path = affordances_dir / "queries.json"
    with open(queries_output_path, "w") as f:
        json.dump(queries, f, indent=2)
    print(f"==> Saved queries to {queries_output_path}")

    return {
        "annotation_points_transformed": xyz_transformed,
        "annotation_heatmaps": heatmaps_annotation,
        "voxel_coords": voxel_coords,
        "voxel_heatmaps": voxel_heatmaps,
        "queries": queries,
    }


def save_heatmap_visualizations(
    voxel_coords: np.ndarray,
    voxel_heatmaps: np.ndarray,
    queries: list,
    sha256: str,
    output_dir: str,
):
    """
    Save heatmap visualizations as colored point clouds using voxel coordinates.

    Args:
        voxel_coords: Voxel coordinates (N, 3)
        voxel_heatmaps: Voxel heatmaps (N, 5)
        queries: List of 5 affordance query strings
        sha256: SHA256 hash for output directory
        output_dir: Base output directory
    """
    print("\n==> Creating heatmap visualizations...")

    affordances_dir = Path(output_dir) / "affordances" / sha256

    # Use matplotlib colormap for visualization
    cmap = plt.get_cmap("jet")

    # Save voxel point cloud colored by average heatmap
    print("  - Saving voxel point cloud (colored by average heatmap)...")
    voxel_pcd = o3d.geometry.PointCloud()
    voxel_pcd.points = o3d.utility.Vector3dVector(voxel_coords)

    # Color by average heatmap intensity
    avg_heatmap = voxel_heatmaps.mean(axis=1)
    colors_voxel = cmap(avg_heatmap)[:, :3]  # RGB only
    voxel_pcd.colors = o3d.utility.Vector3dVector(colors_voxel)

    voxel_pcd_path = affordances_dir / "voxel_heatmap_avg.ply"
    o3d.io.write_point_cloud(str(voxel_pcd_path), voxel_pcd)
    print(f"    Saved: {voxel_pcd_path}")

    # Save visualization for each heatmap channel using voxel coordinates
    for i in range(voxel_heatmaps.shape[1]):
        print(f"  - Creating visualization for channel {i}: {queries[i][:50]}...")

        # Create point cloud from voxel coordinates
        pcd = o3d.geometry.PointCloud()
        pcd.points = o3d.utility.Vector3dVector(voxel_coords)

        # Map heatmap values [0, 1] to colors using colormap
        heatmap_values = voxel_heatmaps[:, i]
        colors = cmap(heatmap_values)[:, :3]  # RGB only (drop alpha)
        pcd.colors = o3d.utility.Vector3dVector(colors)

        # Save PLY file
        ply_path = affordances_dir / f"heatmap_channel_{i}.ply"
        o3d.io.write_point_cloud(str(ply_path), pcd)
        print(f"    Saved: {ply_path}")

    print(f"\n==> Saved {voxel_heatmaps.shape[1]} heatmap visualizations to {affordances_dir}")


def process_affo_sample(uid: str, affo_base_dir: str, output_dir: str):
    """
    Process a single Affo sample to TRELLIS format.

    Args:
        uid: Object UID
        affo_base_dir: Base directory of Affo dataset
        output_dir: Output directory for processed data
    """
    print(f"Processing UID: {uid}")

    # Find input files
    files = find_affo_files(uid, affo_base_dir)
    print(f"Found tar.gz: {files['tar_path']}")
    print(f"Found glb: {files['glb_path']}")

    # Compute SHA256 for output directory naming
    sha256 = compute_sha256_from_uid(uid)
    print(f"SHA256: {sha256}")

    # Create output directories
    renders_cond_dir = Path(output_dir) / "renders_cond" / sha256
    voxels_dir = Path(output_dir) / "voxels"
    renders_cond_dir.mkdir(parents=True, exist_ok=True)
    voxels_dir.mkdir(parents=True, exist_ok=True)

    # Step 1: Load mesh
    print("\n==> Loading mesh...")
    mesh = read_mesh_trimesh(files["glb_path"])
    if mesh is None:
        raise RuntimeError(f"Failed to load mesh from {files['glb_path']}")
    print(f"Mesh loaded: {len(mesh.vertices)} vertices, {len(mesh.faces)} faces")

    # Step 2: Normalize mesh (following Blender's normalize_scene: unit cube [-0.5, 0.5])
    print("\n==> Normalizing mesh...")

    bounds = mesh.bounding_box.bounds
    bounds_min = bounds[0]
    bounds_max = bounds[1]

    # Scale to unit cube [0, 1]
    scale = 1.0 / max(bounds_max - bounds_min)

    # Offset to center at origin
    offset = -(bounds_max + bounds_min) / 2

    print(f"Normalization: scale={scale:.6f}, offset={offset}")

    mesh_normalized = mesh.copy()
    mesh_normalized.vertices = scale * (mesh_normalized.vertices + offset)

    # Step 2.5: Apply Unity to 3D-FUTURE coordinate transformation
    # G-Objaverse uses Unity coordinate system (Y-up, Z-forward)
    # 3D-FUTURE uses: +Z up, -Y front
    # Transformation: Unity [x,y,z] → 3DF [x,-z,y]
    #   Unity Y (up) → 3DF Z (up)
    #   Unity Z (forward) → 3DF -Y (front)
    print("\n==> Applying coordinate transformation to match 3D-FUTURE...")
    coord_transform = np.array(
        [
            [1, 0, 0],  # x' = x
            [0, 0, -1],  # y' = -z (Unity Z → -Y)
            [0, 1, 0],  # z' = y (Unity Y → Z)
        ]
    )
    mesh_normalized.vertices = (coord_transform @ mesh_normalized.vertices.T).T
    print("Transformed mesh: Unity (Y-up, Z-forward) → 3DF (+Z up, -Y front)")

    # Verify normalized bounds after transformation
    bounds = mesh_normalized.bounds
    print(f"Normalized bounds (after transformation): min={bounds[0]}, max={bounds[1]}")

    # Save normalized mesh as PLY
    mesh_ply_path = renders_cond_dir / "mesh.ply"
    mesh_normalized.export(str(mesh_ply_path))
    print(f"Saved mesh to {mesh_ply_path}")

    # Step 3: Load renders from tar.gz (all 40 views)
    # Load manually to preserve RGBA format
    print("\n==> Loading renders from tar.gz...")

    with tarfile.open(files["tar_path"], "r:*") as tar:
        members = tar.getmembers()

        # Group files by view ID
        views_dict = {}
        for m in members:
            fname = os.path.basename(m.name)

            if fname.endswith(".json"):
                view_id = fname[:-5]
                views_dict.setdefault(view_id, {})["json"] = m
            elif fname.endswith("_nd.exr"):
                view_id = fname[:-7]
                views_dict.setdefault(view_id, {})["depth"] = m
            elif re.match(r"\d{5}\.png$", fname):
                view_id = fname[:-4]
                views_dict.setdefault(view_id, {})["image"] = m

        # Sort by view ID and load data
        sorted_view_ids = sorted(views_dict.keys())
        images = []
        depths = []
        c2ws = []
        Ks = []

        for view_id in sorted_view_ids:
            view_files = views_dict[view_id]

            # Load image as RGBA (preserve alpha channel)
            with tar.extractfile(view_files["image"]) as f:
                img = Image.open(BytesIO(f.read()))  # Keep original format (RGBA)
                images.append(img)

            # Load depth
            with tar.extractfile(view_files["depth"]) as f:
                depth = read_depth(f)
                depths.append(depth)

            # Load camera params using read_cam_params (swap_flip)
            with tar.extractfile(view_files["json"]) as f:
                # Use first image size for intrinsics calculation
                img_size = images[0].size
                c2w, K = read_cam_params(f, img_size)

                # Apply same coordinate transformation as mesh: Unity [x,y,z] → 3DF [x,-z,y]
                # For camera-to-world matrix, we need to transform both:
                # 1. Camera position (translation): Unity coords → 3DF coords
                # 2. Camera axes (rotation): Unity axes → 3DF axes

                # Coordinate transform matrix (same as mesh)
                coord_transform_3x3 = np.array(
                    [[1, 0, 0], [0, 0, -1], [0, 1, 0]],  # x' = x  # y' = -z  # z' = y
                    dtype=np.float32,
                )

                # Transform camera position (translation vector)
                c2w_position = c2w[:3, 3]
                c2w_position_transformed = coord_transform_3x3 @ c2w_position

                # Transform camera axes (rotation matrix)
                # Each column of rotation matrix is a camera axis in world coords
                # We need to transform each axis from Unity world to 3DF world
                c2w_rotation = c2w[:3, :3]
                c2w_rotation_transformed = coord_transform_3x3 @ c2w_rotation

                # Reconstruct c2w matrix
                c2w_transformed = np.eye(4, dtype=np.float32)
                c2w_transformed[:3, :3] = c2w_rotation_transformed
                c2w_transformed[:3, 3] = c2w_position_transformed

                # Pre-negate columns 1,2 because dataset loader will apply [:3, 1:3] *= -1
                c2w_transformed[:3, 1] *= -1
                c2w_transformed[:3, 2] *= -1

                c2ws.append(c2w_transformed)
                Ks.append(K)

    num_views = len(images)
    print(f"Loaded {num_views} views")
    print(f"Image size: {images[0].size}, mode: {images[0].mode}")
    print(f"Depth shape: {depths[0].shape}")

    # Step 4: Save RGB images (keep original resolution and RGBA format)
    print("\n==> Saving RGB images...")
    for i, image in enumerate(images):
        image_path = renders_cond_dir / f"{i:03d}.png"
        # Save as RGBA to preserve alpha channel
        image.save(image_path)
    print(f"Saved {num_views} RGB images (mode: {images[0].mode})")

    # Step 5: Save depth maps as 16-bit PNG
    # Use 3D-FUTURE encoding: map [depth_min, depth_max] → [0, 65535]
    # Save two versions: original (for reference) and alpha-filtered (primary version)
    print("\n==> Saving depth maps (2 versions: original, alpha-filtered)...")

    # Store depth ranges for each version
    depth_ranges_original = []
    depth_ranges_alpha_filtered = []

    for i, depth in enumerate(depths):
        # Create mask for valid depth (non-zero)
        valid_mask_original = depth > 0

        if np.any(valid_mask_original):
            # --- Version 1: Original depth (for reference) ---
            depth_min_original = float(depth[valid_mask_original].min())
            depth_max_original = float(depth[valid_mask_original].max())

            depth_16bit_original = np.full(depth.shape, 65535, dtype=np.uint16)
            depth_norm = (depth[valid_mask_original] - depth_min_original) / (
                depth_max_original - depth_min_original + 1e-8
            )
            depth_16bit_original[valid_mask_original] = (depth_norm * 65535).astype(np.uint16)
            depth_path_original = renders_cond_dir / f"{i:03d}_depth.png"
            cv2.imwrite(str(depth_path_original), depth_16bit_original)
            depth_ranges_original.append((depth_min_original, depth_max_original))

            # --- Version 2: Alpha channel filtering (primary version) ---
            # Use alpha channel from RGBA image to filter valid depth pixels
            # Only keep depth where alpha > threshold (254 for nearly opaque pixels)
            img_array = np.array(images[i])
            if img_array.shape[2] == 4:  # RGBA
                alpha_channel = img_array[:, :, 3]
                alpha_threshold = 254  # Nearly opaque pixels only
                valid_mask_alpha = valid_mask_original & (alpha_channel > alpha_threshold)

                depth_16bit_alpha_filtered = np.full(depth.shape, 65535, dtype=np.uint16)
                if np.any(valid_mask_alpha):
                    depth_min_alpha = float(depth[valid_mask_alpha].min())
                    depth_max_alpha = float(depth[valid_mask_alpha].max())

                    # Debug info for first view
                    if i == 0:
                        print(f"\n[DEBUG] Alpha channel filtering for view {i}:")
                        print(f"  Alpha threshold: {alpha_threshold}")
                        print(f"  Valid pixels with depth: {np.sum(valid_mask_original)}")
                        print(
                            f"  Valid pixels with alpha > {alpha_threshold}: {np.sum(alpha_channel > alpha_threshold)}"
                        )
                        print(f"  Valid pixels after alpha filtering: {np.sum(valid_mask_alpha)}")
                        print(
                            f"  Depth range after alpha filtering: [{depth_min_alpha:.4f}, {depth_max_alpha:.4f}]"
                        )

                    depth_norm_alpha = (depth[valid_mask_alpha] - depth_min_alpha) / (
                        depth_max_alpha - depth_min_alpha + 1e-8
                    )
                    depth_16bit_alpha_filtered[valid_mask_alpha] = (
                        depth_norm_alpha * 65535
                    ).astype(np.uint16)
                else:
                    depth_min_alpha = 0.0
                    depth_max_alpha = 1.0
            else:
                # No alpha channel, fallback to original mask
                depth_16bit_alpha_filtered = depth_16bit_original.copy()
                depth_min_alpha = depth_min_original
                depth_max_alpha = depth_max_original

            depth_path_alpha = renders_cond_dir / f"{i:03d}_depth_alpha_filtered.png"
            cv2.imwrite(str(depth_path_alpha), depth_16bit_alpha_filtered)
            depth_ranges_alpha_filtered.append((depth_min_alpha, depth_max_alpha))

        else:
            # All pixels are background (no valid depth)
            depth_16bit = np.full(depth.shape, 65535, dtype=np.uint16)
            depth_min_default = 0.0
            depth_max_default = 1.0

            # Save same background image for both versions
            depth_path_original = renders_cond_dir / f"{i:03d}_depth.png"
            cv2.imwrite(str(depth_path_original), depth_16bit)
            depth_path_alpha = renders_cond_dir / f"{i:03d}_depth_alpha_filtered.png"
            cv2.imwrite(str(depth_path_alpha), depth_16bit)

            # Store default depth ranges for both versions
            depth_ranges_original.append((depth_min_default, depth_max_default))
            depth_ranges_alpha_filtered.append((depth_min_default, depth_max_default))

    print(f"Saved {num_views} depth maps × 2 versions (original, alpha-filtered)")

    # Step 6: Create transforms.json for each depth version
    print("\n==> Creating transforms JSON files...")

    # Helper function to create transforms JSON
    def create_transforms_json(depth_ranges):
        transforms = {
            "aabb": [[-0.5, -0.5, -0.5], [0.5, 0.5, 0.5]],
            "scale": float(scale),
            "offset": offset.tolist(),
            "frames": [],
        }

        for i in range(num_views):
            # Compute camera_angle_x from intrinsics
            image_width = images[i].size[0]
            fx = Ks[i][0, 0]
            camera_angle_x = 2 * np.arctan(image_width / (2 * fx))

            # Use depth range for this version
            depth_min, depth_max = depth_ranges[i]

            frame = {
                "file_path": f"{i:03d}.png",
                "camera_angle_x": float(camera_angle_x),
                "transform_matrix": c2ws[i].tolist(),
                "depth": {"min": depth_min, "max": depth_max},
            }
            transforms["frames"].append(frame)

        return transforms

    # Create and save transforms JSON for both versions
    transforms_versions = [
        ("transforms.json", depth_ranges_original, "original"),
        ("transforms_alpha_filtered.json", depth_ranges_alpha_filtered, "alpha-filtered"),
    ]

    for filename, depth_ranges, version_name in transforms_versions:
        transforms = create_transforms_json(depth_ranges)
        transforms_path = renders_cond_dir / filename
        with open(transforms_path, "w") as f:
            json.dump(transforms, f, indent=4)
        print(f"  - Saved {filename} ({version_name}) with {num_views} frames")

    # Step 7: Process affordance annotations (if available)
    # We do this before voxelization so we can use annotation points for voxelization
    affordance_result = process_affordance_annotations(
        uid=uid,
        affo_base_dir=affo_base_dir,
        sha256=sha256,
        output_dir=output_dir,
    )

    # Step 8: Voxelize using annotation points (if available) or mesh
    print("\n==> Voxelizing...")

    if affordance_result is not None:
        # Use transformed annotation points for voxelization (more uniform sampling)
        print("Using annotation points for voxelization")
        points_to_voxelize = affordance_result["annotation_points_transformed"]
    else:
        # Fallback to mesh vertices if no annotations
        print("Using mesh vertices for voxelization")
        points_to_voxelize = np.asarray(mesh_normalized.vertices)

    print(f"  Points to voxelize: {len(points_to_voxelize)}")

    # Clamp points to the range [-0.5, 0.5]
    points_clamped = np.clip(points_to_voxelize, -0.5 + 1e-6, 0.5 - 1e-6)

    # Create point cloud for voxelization
    pcd = o3d.geometry.PointCloud()
    pcd.points = o3d.utility.Vector3dVector(points_clamped)

    # Create voxel grid from point cloud
    voxel_grid = o3d.geometry.VoxelGrid.create_from_point_cloud_within_bounds(
        pcd, voxel_size=1 / 64, min_bound=(-0.5, -0.5, -0.5), max_bound=(0.5, 0.5, 0.5)
    )

    # Extract voxel positions
    voxel_indices = np.array([voxel.grid_index for voxel in voxel_grid.get_voxels()])
    assert np.all(voxel_indices >= 0) and np.all(
        voxel_indices < 64
    ), "Some voxel indices are out of bounds"
    print(f"Generated {len(voxel_indices)} unique voxels")

    # Convert to normalized coordinates
    voxel_coords = (voxel_indices + 0.5) / 64 - 0.5

    # Verify voxel bounds
    voxel_bounds = [voxel_coords.min(axis=0), voxel_coords.max(axis=0)]
    print(f"Voxel bounds: min={voxel_bounds[0]}, max={voxel_bounds[1]}")

    # Save as PLY (using utils3d for consistency)
    import utils3d

    voxel_path = voxels_dir / f"{sha256}.ply"
    utils3d.io.write_ply(str(voxel_path), voxel_coords)
    print(f"Saved voxels to {voxel_path}")

    # Step 8: Create depth unprojection point clouds (view 0 for validation)
    print("\n==> Creating depth unprojection point clouds (view 0)...")

    # Use view 0 for validation
    view_id = 0

    # Helper function to unproject depth
    def unproject_depth_to_pointcloud(depth_map, view_id, rgb_array):
        """Unproject depth map to 3D point cloud."""
        h, w = depth_map.shape
        y, x = np.mgrid[0:h, 0:w]
        x = x.flatten()
        y = y.flatten()
        z = depth_map.flatten()

        # Filter valid pixels
        valid = z > 0
        x = x[valid]
        y = y[valid]
        z = z[valid]

        if len(x) == 0:
            return None, None, 0

        # Create homogeneous pixel coordinates
        pixels = np.stack([x, y, np.ones_like(x)], axis=0)

        # Unproject to camera space
        K_inv = np.linalg.inv(Ks[view_id])
        rays = K_inv @ pixels
        points_camera = rays * z[None, :]

        # Transform to world coordinates
        c2w_corrected = c2ws[view_id].copy()
        c2w_corrected[:3, 1:3] *= -1

        points_camera_homogeneous = np.vstack(
            [points_camera, np.ones((1, points_camera.shape[1]))]
        )
        points_world = (c2w_corrected @ points_camera_homogeneous)[:3, :].T

        # Extract colors
        colors = rgb_array.reshape(-1, 3)[valid].astype(np.float32) / 255.0

        # Filter points outside [-0.5, 0.5] bounds
        bounds_mask = (points_world >= -0.5) & (points_world <= 0.5)
        bounds_mask = bounds_mask.all(axis=1)  # All 3 coords must be in bounds
        points_world = points_world[bounds_mask]
        colors = colors[bounds_mask]

        return points_world, colors, len(points_world)

    # Load RGB for coloring
    rgb_array = np.array(images[view_id])[:, :, :3]  # Drop alpha

    # Process both versions
    unprojection_versions = [
        (
            "original",
            depth_ranges_original,
            f"{view_id:03d}_depth.png",
            "view_000_unprojected_original.ply",
        ),
        (
            "alpha-filtered",
            depth_ranges_alpha_filtered,
            f"{view_id:03d}_depth_alpha_filtered.png",
            "view_000_unprojected_alpha_filtered.ply",
        ),
    ]

    for version_name, depth_ranges_list, depth_filename, output_filename in unprojection_versions:
        # Load depth PNG
        depth_png_path = renders_cond_dir / depth_filename
        depth_png = cv2.imread(str(depth_png_path), cv2.IMREAD_UNCHANGED)

        # Get depth metadata for this version
        depth_min_v = depth_ranges_list[view_id][0]
        depth_max_v = depth_ranges_list[view_id][1]

        # Decode depth
        depth_decoded = np.zeros_like(depth_png, dtype=np.float32)
        valid_mask = depth_png < 65535
        if np.any(valid_mask):
            depth_norm = depth_png[valid_mask].astype(np.float32) / 65535.0
            depth_decoded[valid_mask] = depth_min_v + depth_norm * (depth_max_v - depth_min_v)

        # Unproject to point cloud
        points_world, colors, num_points = unproject_depth_to_pointcloud(
            depth_decoded, view_id, rgb_array
        )

        if points_world is not None:
            # Save unprojected point cloud
            pcd = o3d.geometry.PointCloud()
            pcd.points = o3d.utility.Vector3dVector(points_world)
            pcd.colors = o3d.utility.Vector3dVector(colors)

            unprojected_path = renders_cond_dir / output_filename
            o3d.io.write_point_cloud(str(unprojected_path), pcd)
            print(f"  - {version_name}: {num_points} points → {output_filename}")
        else:
            print(f"  - {version_name}: No valid points")

    # Step 9: Create affordance visualizations (if annotations exist)
    if affordance_result is not None:
        save_heatmap_visualizations(
            voxel_coords=affordance_result["voxel_coords"],
            voxel_heatmaps=affordance_result["voxel_heatmaps"],
            queries=affordance_result["queries"],
            sha256=sha256,
            output_dir=output_dir,
        )

    print("\n==> Processing complete!")
    print(f"Output directory: {output_dir}")
    print(f"  - renders_cond/{sha256}/:")
    print(f"    - {num_views} RGB images")
    print(f"    - {num_views} × 2 depth map versions (original, alpha-filtered)")
    print("    - 2 transforms JSON files")
    print("    - 2 unprojected point clouds (view 0)")
    print("    - 1 mesh.ply")
    print(f"  - voxels/{sha256}.ply ({len(voxel_indices)} voxels)")
    if affordance_result is not None:
        print(f"  - affordances/{sha256}/:")
        print(
            f"    - heatmap.npy (shape: {len(affordance_result['voxel_coords'])}, 8) - voxel XYZ + 5 heatmaps"
        )
        print(f"    - queries.json ({len(affordance_result['queries'])} queries)")
        print(
            f"    - {len(affordance_result['queries']) + 1} visualization PLY files (voxel coordinates)"
        )


def main():
    parser = argparse.ArgumentParser(description="Process single Affo sample to TRELLIS format")
    parser.add_argument(
        "--uid",
        type=str,
        required=True,
        help="Object UID (e.g., 0000c32fde7f45efb8d14e8ba737d50c)",
    )
    parser.add_argument(
        "--affo_base_dir",
        type=str,
        default="/path/to/datasets/affo",
        help="Base directory of Affo dataset",
    )
    parser.add_argument(
        "--output_dir",
        type=str,
        default="/tmp/affo_test",
        help="Output directory for processed data",
    )

    args = parser.parse_args()

    process_affo_sample(uid=args.uid, affo_base_dir=args.affo_base_dir, output_dir=args.output_dir)


if __name__ == "__main__":
    main()
