#!/usr/bin/env python3
"""
Sample point clouds from predicted meshes for reconstruction evaluation.

This script:
1. Loads predicted mesh.glb files
2. Samples 100 camera views uniformly on a sphere (r=2, fov=40)
3. Renders depth + mask from each view using TRELLIS MeshRenderer
4. Unprojects depth to 3D points (mask filtering)
5. Randomly samples 100k points from all views
6. Saves as PLY file

Output structure:
    {dataset}/{model}/{num_views}/{sha256}/points.ply - Sampled point cloud (100k points)
"""

import os
import sys
import json
import argparse
import numpy as np
import pandas as pd
import trimesh
import torch
from pathlib import Path
from PIL import Image
from tqdm import tqdm

# Set project root
project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))

# Suppress demo import warnings by setting minimal environment
os.environ.setdefault("TRELLIS_MINIMAL_IMPORT", "1")

# Import TRELLIS components
# Note: This requires full TRELLIS environment with all dependencies
from trellis.representations.mesh import MeshExtractResult
from trellis.renderers.mesh_renderer import MeshRenderer
from trellis.utils.render_utils import yaw_pitch_r_fov_to_extrinsics_intrinsics

# Import sphere sampling utility
sys.path.insert(0, str(Path(__file__).parent))
from utils import sphere_hammersley_sequence


def load_glb_as_mesh_extract_result(glb_path: str, device="cuda") -> MeshExtractResult:
    """
    Load a GLB file and convert it to MeshExtractResult format.

    Args:
        glb_path: Path to GLB file
        device: Device to load mesh to (default: 'cuda')

    Returns:
        MeshExtractResult object
    """
    # Load mesh with trimesh
    mesh = trimesh.load(glb_path, force="mesh")

    # Convert to torch tensors
    vertices = torch.from_numpy(mesh.vertices).float().to(device)
    faces = torch.from_numpy(mesh.faces).long().to(device)

    # Handle vertex attributes (colors/normals)
    # GLB meshes from TRELLIS have vertex colors
    vertex_attrs = None
    if hasattr(mesh.visual, "vertex_colors") and mesh.visual.vertex_colors is not None:
        # Normalize colors to [0, 1]
        colors = np.array(mesh.visual.vertex_colors[:, :3]).astype(np.float32) / 255.0
        vertex_attrs = torch.from_numpy(colors).float().to(device)

    # Compute face normals (required for rendering)
    # Face normals: cross product of two edges
    v0 = vertices[faces[:, 0]]
    v1 = vertices[faces[:, 1]]
    v2 = vertices[faces[:, 2]]

    edge1 = v1 - v0
    edge2 = v2 - v0
    face_normals = torch.cross(edge1, edge2, dim=1)
    face_normals = torch.nn.functional.normalize(face_normals, dim=1)

    # Create MeshExtractResult
    mesh_result = MeshExtractResult(
        vertices=vertices,
        faces=faces,
        vertex_attrs=vertex_attrs,
    )

    # Manually add face_normal attribute (required by MeshRenderer)
    mesh_result.face_normal = face_normals

    return mesh_result


def generate_camera_views(num_views=100, r=2.0, fov=40.0, seed=None):
    """
    Generate uniformly distributed camera views on a sphere.

    Args:
        num_views: Number of views to generate (default: 100)
        r: Camera radius (default: 2.0)
        fov: Field of view in degrees (default: 40)
        seed: Random seed for offset (default: None)

    Returns:
        Tuple of (yaws, pitches, rs, fovs) lists
    """
    if seed is not None:
        np.random.seed(seed)

    offset = (np.random.rand(), np.random.rand())

    yaws = []
    pitches = []
    rs = []
    fovs = []

    for i in range(num_views):
        yaw, pitch = sphere_hammersley_sequence(i, num_views, offset)
        yaws.append(float(yaw))
        pitches.append(float(pitch))
        rs.append(float(r))
        fovs.append(float(fov))

    return yaws, pitches, rs, fovs


def unproject_depth_from_mesh_renderer(
    depth_tensor,
    mask_tensor,
    extrinsics,
    intrinsics,
    near=1.0,
    far=100.0,
):
    """
    Unproject depth from MeshRenderer output to 3D world coordinates.

    Args:
        depth_tensor: [H, W] depth tensor (camera-space Z coordinates)
        mask_tensor: [H, W] mask tensor (0-1)
        extrinsics: [4, 4] world-to-camera extrinsics matrix
        intrinsics: [3, 3] camera intrinsics matrix
        near: Near plane (for filtering)
        far: Far plane (for filtering)

    Returns:
        xyz_world: [N, 3] world coordinates of valid points
    """
    device = depth_tensor.device
    H, W = depth_tensor.shape

    # Valid mask (non-zero depth AND mask > 0)
    valid_mask = (depth_tensor > near) & (depth_tensor < far) & (mask_tensor > 0.5)

    if not valid_mask.any():
        return torch.zeros((0, 3), dtype=torch.float32, device=device)

    # Get camera parameters
    fx, fy = intrinsics[0, 0], intrinsics[1, 1]
    cx, cy = intrinsics[0, 2], intrinsics[1, 2]

    # Create coordinate grids
    y_coords, x_coords = torch.meshgrid(
        torch.arange(H, device=device), torch.arange(W, device=device), indexing="ij"
    )

    # Get valid depth values
    z_cam = depth_tensor[valid_mask]
    x_pixel = x_coords[valid_mask].float()
    y_pixel = y_coords[valid_mask].float()

    # Unproject to camera coordinates
    # Note: intrinsics are in normalized coordinates [0, 1]
    # So we need to scale by image dimensions
    x_cam = (x_pixel / W - cx) * z_cam / fx
    y_cam = (y_pixel / H - cy) * z_cam / fy

    # Stack to [N, 3]
    xyz_cam = torch.stack([x_cam, y_cam, z_cam], dim=-1)

    # Transform to world coordinates
    # extrinsics is world-to-camera, so we need camera-to-world (inverse)
    c2w = torch.inverse(extrinsics)

    # Convert to homogeneous coordinates
    xyz_cam_homo = torch.cat([xyz_cam, torch.ones((xyz_cam.shape[0], 1), device=device)], dim=1)
    xyz_world_homo = xyz_cam_homo @ c2w.T
    xyz_world = xyz_world_homo[:, :3]

    # Filter points outside normalized object bounds [-0.5, 0.5]
    # Objects are normalized to this range, points outside are floaters
    bounds_mask = (xyz_world >= -0.5) & (xyz_world <= 0.5)
    bounds_mask = bounds_mask.all(dim=1)
    xyz_world = xyz_world[bounds_mask]

    return xyz_world


def remove_statistical_outliers(points, nb_neighbors=20, std_ratio=2.0, debug=False):
    """
    Remove statistical outliers using local neighbor distances (Open3D method).

    GPU-accelerated using pointops for optimal performance on point clouds.

    Algorithm:
    1. For each point, find K nearest neighbors (GPU KNN via pointops)
    2. Compute average distance to these K neighbors
    3. Compute mean and std of all average distances
    4. Remove points where avg_distance > mean + std_ratio * std

    This is more accurate than global coordinate-based filtering because it
    detects isolated floaters based on local point density.

    Args:
        points: [N, 3] numpy array
        nb_neighbors: Number of neighbors to consider (default: 20)
                      - Higher = more stable, slower
                      - Lower = faster, more sensitive
        std_ratio: Threshold multiplier (default: 2.0)
                   - 1.0: aggressive (~1-5% removal)
                   - 2.0: moderate/recommended (~0.1-1% removal)
                   - 3.0: conservative (~0.01-0.1% removal)
        debug: Enable verbose output

    Returns:
        filtered_points: [M, 3] with outliers removed
        num_removed: number of points removed
    """
    if nb_neighbors <= 0:
        return points, 0

    if len(points) < nb_neighbors + 1:
        if debug:
            print(
                f"  Outlier removal skipped: not enough points ({len(points)} < {nb_neighbors + 1})"
            )
        return points, 0

    # Import pointops here to avoid early GPU initialization
    # pointops is optimized for point cloud operations (faster than torch_cluster)
    from pointops import knn_query

    # Use GPU if available (same device as mesh rendering)
    device = "cuda" if torch.cuda.is_available() else "cpu"

    # Convert to torch tensor
    points_torch = torch.from_numpy(points).float().to(device)

    # Setup batch offsets (single batch: [0, N])
    offset = torch.tensor([0, len(points)], dtype=torch.long, device=device)

    # Find K nearest neighbors using pointops
    # Returns: idx [N, K+1], dist2 [N, K+1] (squared distances)
    idx, dist2 = knn_query(
        nb_neighbors + 1,  # nsample (k+1 to include self)
        points_torch,  # xyz (query points)
        offset,  # offset (batch boundaries)
        points_torch,  # new_xyz (reference points)
        offset,  # new_offset
    )

    # Compute actual distances from squared distances
    dists = torch.sqrt(dist2)

    # Exclude self (first neighbor with distance 0)
    dists_neighbors = dists[:, 1:]  # [N, K]

    # Compute average distance to neighbors for each point
    avg_distances = dists_neighbors.mean(dim=1)

    # Compute threshold based on statistics of average distances
    mean_dist = avg_distances.mean()
    std_dist = avg_distances.std()
    threshold = mean_dist + std_ratio * std_dist

    # Filter outliers
    inliers = avg_distances < threshold
    outliers = ~inliers

    if debug:
        print(f"  Outlier removal (nb_neighbors={nb_neighbors}, std_ratio={std_ratio}):")
        print(f"    Device: {device.upper()} (pointops)")
        print(f"    Mean neighbor distance: {mean_dist.item():.6f}")
        print(f"    Std neighbor distance: {std_dist.item():.6f}")
        print(f"    Threshold: {threshold.item():.6f}")
        print(
            f"    Removed: {outliers.sum().item()} / {len(points)} "
            f"({100*outliers.sum().item()/len(points):.3f}%)"
        )

    # Convert back to numpy
    filtered_points = points_torch[inliers].cpu().numpy()
    num_removed = outliers.sum().item()

    return filtered_points, num_removed


def process_sample(
    mesh_glb_path,
    sha256,
    output_path,
    num_views=100,
    num_points=100000,
    r=2.0,
    fov=40.0,
    resolution=512,
    seed=None,
    debug=False,
    nb_neighbors=20,
    std_ratio=2.0,
    force=False,
):
    """
    Process a single predicted mesh: render, unproject, sample points, save PLY.

    Args:
        mesh_glb_path: Path to mesh.glb file
        sha256: Sample identifier
        output_path: Output path for points.ply
        num_views: Number of camera views (default: 100)
        num_points: Number of points to sample (default: 100k)
        r: Camera radius (default: 2.0)
        fov: Field of view in degrees (default: 40)
        resolution: Render resolution (default: 512)
        seed: Random seed (uses sha256 if None)
        debug: Enable verbose output
        nb_neighbors: Number of neighbors for outlier removal (0=disable, default: 20)
        std_ratio: Std threshold multiplier for outlier removal (default: 2.0)
        force: Force regeneration of existing files (default: False)

    Returns:
        Dict with sha256 and status
    """
    # Skip if already exists (unless force=True)
    if not force and Path(output_path).exists():
        return {"sha256": sha256, "status": "skipped", "message": "Already exists"}

    if debug:
        print(f"\n{'='*80}")
        print(f"Processing sample: {sha256}")
        print(f"{'='*80}")

    # Use sha256 hash as seed for reproducibility
    if seed is None:
        seed = int(sha256[:8], 16) % (2**32)

    try:
        # Step 1: Load mesh
        if debug:
            print(f"[1/5] Loading mesh from {mesh_glb_path}...")

        device = "cuda" if torch.cuda.is_available() else "cpu"
        mesh = load_glb_as_mesh_extract_result(str(mesh_glb_path), device=device)

        if debug:
            print(f"  Vertices: {mesh.vertices.shape[0]}, Faces: {mesh.faces.shape[0]}")

        # Step 2: Generate camera views
        if debug:
            print(f"[2/5] Generating {num_views} camera views (seed={seed})...")

        yaws, pitches, rs, fovs = generate_camera_views(
            num_views=num_views, r=r, fov=fov, seed=seed
        )

        # Convert to extrinsics/intrinsics
        extrinsics_list, intrinsics_list = yaw_pitch_r_fov_to_extrinsics_intrinsics(
            yaws, pitches, rs, fovs
        )

        # Step 3: Setup renderer
        if debug:
            print(f"[3/5] Setting up MeshRenderer...")

        renderer = MeshRenderer(device=device)
        renderer.rendering_options.resolution = resolution
        renderer.rendering_options.near = 1.0
        renderer.rendering_options.far = 100.0
        renderer.rendering_options.ssaa = 1  # No super-sampling for speed

        # Step 4: Render all views using batch rendering
        if debug:
            print(f"[4/5] Rendering {num_views} views with batch rendering...")

        # Stack all extrinsics/intrinsics into batches
        extrinsics_batch = torch.stack(extrinsics_list)  # [num_views, 4, 4]
        intrinsics_batch = torch.stack(intrinsics_list)  # [num_views, 3, 3]

        # Render all views at once
        render_output = renderer.render(
            mesh, extrinsics_batch, intrinsics_batch, return_types=["depth", "mask"]
        )

        depth_batch = render_output["depth"]  # [num_views, H, W]
        mask_batch = render_output["mask"]  # [num_views, H, W]

        if debug:
            print(f"  Rendered {num_views} views in batch")
            print(f"[5/6] Unprojecting {num_views} views...")

        # Step 5: Unproject each view
        all_points = []

        iterator = range(num_views)
        if not debug:
            iterator = tqdm(iterator, total=num_views, desc=f"  {sha256[:8]}", leave=False)

        for view_idx in iterator:
            # Unproject
            xyz = unproject_depth_from_mesh_renderer(
                depth_tensor=depth_batch[view_idx],
                mask_tensor=mask_batch[view_idx],
                extrinsics=extrinsics_list[view_idx],
                intrinsics=intrinsics_list[view_idx],
                near=renderer.rendering_options.near,
                far=renderer.rendering_options.far,
            )

            if xyz.shape[0] > 0:
                all_points.append(xyz.cpu().numpy())

            if debug and view_idx % 20 == 0:
                print(f"  View {view_idx}/{num_views}: {xyz.shape[0]} points")

        # Combine all points
        if len(all_points) == 0:
            return {"sha256": sha256, "status": "error", "message": "No valid points"}

        all_points = np.concatenate(all_points, axis=0)

        if debug:
            print(f"  Total points from all views: {all_points.shape[0]}")

        # Step 6: Remove statistical outliers (before sampling)
        if nb_neighbors > 0:
            if debug:
                print(f"[6/7] Removing statistical outliers...")

            all_points, num_removed = remove_statistical_outliers(
                all_points, nb_neighbors=nb_neighbors, std_ratio=std_ratio, debug=debug
            )

            if debug:
                print(f"  Points after outlier removal: {all_points.shape[0]}")

        # Step 7: Random sample num_points (after outlier removal)
        if debug:
            print(f"[7/7] Sampling {num_points} points...")

        if all_points.shape[0] > num_points:
            np.random.seed(seed)
            indices = np.random.choice(all_points.shape[0], num_points, replace=False)
            sampled_points = all_points[indices]
        else:
            sampled_points = all_points
            if debug:
                print(f"  Warning: Only {all_points.shape[0]} points available (< {num_points})")

        # Save as PLY
        Path(output_path).parent.mkdir(parents=True, exist_ok=True)
        point_cloud = trimesh.PointCloud(sampled_points)
        point_cloud.export(str(output_path))

        if debug:
            print(f"  Saved {sampled_points.shape[0]} points to: {output_path}")

        return {
            "sha256": sha256,
            "status": "success",
            "num_points": sampled_points.shape[0],
        }

    except Exception as e:
        import traceback

        error_msg = f"{str(e)}\n{traceback.format_exc()}"
        return {"sha256": sha256, "status": "error", "message": error_msg[:500]}


def load_samples_from_benchmark_results(
    output_base: Path,
    dataset_name: str,
    model_name: str,
    num_views: int,
):
    """
    Load samples from benchmark inference results.

    Args:
        output_base: Base output directory
        dataset_name: Dataset name (toys4k or affo)
        model_name: Model name
        num_views: Number of views used

    Returns:
        List of (sha256, mesh_glb_path, output_ply_path) tuples
    """
    benchmark_dir = output_base / dataset_name / model_name / str(num_views)

    if not benchmark_dir.exists():
        raise FileNotFoundError(f"Benchmark directory not found: {benchmark_dir}")

    samples = []

    # Iterate through SHA256 subdirectories
    for sha_dir in benchmark_dir.iterdir():
        if not sha_dir.is_dir():
            continue

        sha256 = sha_dir.name
        mesh_glb = sha_dir / "mesh.glb"
        output_ply = sha_dir / "points.ply"

        if mesh_glb.exists():
            samples.append((sha256, str(mesh_glb), str(output_ply)))

    return samples


def main():
    parser = argparse.ArgumentParser(
        description="Sample point clouds from predicted meshes for reconstruction evaluation"
    )
    parser.add_argument(
        "--output-base",
        type=str,
        default="/path/to/results/AffordanceRGBD/benchmark",
        help="Base directory for benchmark outputs",
    )
    parser.add_argument(
        "--dataset",
        type=str,
        required=True,
        help="Dataset name (toys4k or affo)",
    )
    parser.add_argument(
        "--model",
        type=str,
        required=True,
        help="Model name (e.g., dinov2sparse, rgbd-224)",
    )
    parser.add_argument(
        "--num-views",
        type=int,
        default=8,
        help="Number of input views used for prediction (default: 8)",
    )
    parser.add_argument(
        "--sampling-views",
        type=int,
        default=100,
        help="Number of camera views for point sampling (default: 100)",
    )
    parser.add_argument(
        "--num-points", type=int, default=100000, help="Number of points to sample (default: 100k)"
    )
    parser.add_argument("--radius", type=float, default=2.0, help="Camera radius (default: 2.0)")
    parser.add_argument(
        "--fov", type=int, default=40, help="Field of view in degrees (default: 40)"
    )
    parser.add_argument(
        "--resolution", type=int, default=512, help="Render resolution (default: 512)"
    )
    parser.add_argument(
        "--limit", type=int, default=None, help="Limit number of samples (for testing)"
    )
    parser.add_argument(
        "--debug-sha256",
        type=str,
        default=None,
        help="Debug a specific sample by SHA256 (verbose output)",
    )
    parser.add_argument(
        "--seed", type=int, default=None, help="Random seed (default: use sha256 hash)"
    )
    parser.add_argument(
        "--nb-neighbors",
        type=int,
        default=20,
        help="Number of neighbors for statistical outlier removal (0=disable, default: 20)",
    )
    parser.add_argument(
        "--std-ratio",
        type=float,
        default=2.0,
        help="Std ratio for outlier removal threshold (default: 2.0, lower=aggressive, higher=conservative)",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="Force regeneration of existing points.ply files (default: skip existing)",
    )

    args = parser.parse_args()

    # Load samples from benchmark results
    print("Loading samples from benchmark results...")
    output_base = Path(args.output_base)

    samples = load_samples_from_benchmark_results(
        output_base=output_base,
        dataset_name=args.dataset,
        model_name=args.model,
        num_views=args.num_views,
    )

    print(f"Found {len(samples)} samples with mesh.glb files")

    # Filter for debug mode or limit
    if args.debug_sha256:
        samples = [s for s in samples if s[0] == args.debug_sha256]
        if len(samples) == 0:
            print(f"ERROR: Sample '{args.debug_sha256}' not found")
            return
        print(f"DEBUG MODE: Processing only sample {args.debug_sha256}")
        use_parallel = False
    elif args.limit:
        samples = samples[: args.limit]
        print(f"Limited to {len(samples)} samples")
        use_parallel = True
    else:
        use_parallel = True

    # Process samples sequentially (batch rendering makes parallel processing unnecessary)
    print(f"\nProcessing {len(samples)} samples...")
    print(
        f"Camera: {args.sampling_views} views (batch rendering), r={args.radius}, fov={args.fov} degrees"
    )
    print(f"Points: {args.num_points} sampled per mesh")
    print(f"Mode: Sequential (batch rendering per sample)")
    print(f"Output: {output_base / args.dataset / args.model / str(args.num_views)}\n")

    results = []
    log_dir = output_base / args.dataset / args.model / str(args.num_views)
    log_path = log_dir / "points_sampling_log.csv"

    # Sequential processing with progress bar
    iterator = samples if use_parallel else samples
    if use_parallel:
        iterator = tqdm(samples, desc="Processing")

    for sha256, mesh_glb, output_ply in iterator:
        try:
            result = process_sample(
                mesh_glb_path=mesh_glb,
                sha256=sha256,
                output_path=output_ply,
                num_views=args.sampling_views,
                num_points=args.num_points,
                r=args.radius,
                fov=args.fov,
                resolution=args.resolution,
                seed=args.seed,
                debug=not use_parallel,  # Debug mode only when not showing progress bar
                nb_neighbors=args.nb_neighbors,
                std_ratio=args.std_ratio,
                force=args.force,
            )
            results.append(result)

            # Save log incrementally (every 10 results)
            if len(results) % 10 == 0:
                pd.DataFrame(results).to_csv(log_path, index=False)

            # Update progress bar postfix
            if use_parallel:
                status = result["status"]
                if status == "success":
                    iterator.set_postfix({"last": sha256[:8], "status": "OK"})
                elif status == "skipped":
                    iterator.set_postfix({"last": sha256[:8], "status": "skip"})
                else:
                    iterator.set_postfix({"last": sha256[:8], "status": "ERR"})

        except Exception as e:
            results.append(
                {
                    "sha256": sha256,
                    "status": "error",
                    "message": f"Exception: {str(e)[:100]}",
                }
            )
            if use_parallel:
                iterator.set_postfix({"last": sha256[:8], "status": "ERR"})

    # Summary
    results_df = pd.DataFrame(results)
    print("\n" + "=" * 80)
    print("PROCESSING SUMMARY")
    print("=" * 80)
    print(results_df["status"].value_counts().to_string())
    print("=" * 80)

    # Save final log
    results_df.to_csv(log_path, index=False)
    print(f"\nLog saved to: {log_path}")

    # Print errors
    errors = results_df[results_df["status"] == "error"]
    if len(errors) > 0:
        print(f"\n{len(errors)} errors occurred. First 5:")
        for _, row in errors.head(5).iterrows():
            print(f"  {row['sha256'][:8]}: {row.get('message', 'Unknown')[:80]}")


if __name__ == "__main__":
    main()
