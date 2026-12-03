import os
import sys

sys.path.append(os.path.join(os.path.dirname(__file__), ".."))
import copy
import json
import argparse
import numpy as np
import pandas as pd
from tqdm import tqdm
from easydict import EasyDict as edict
from concurrent.futures import ThreadPoolExecutor
from PIL import Image


def get_voxel_grid(resolution=64):
    """
    Generate dense voxel grid coordinates.

    Returns:
        coords: [N, 3] voxel center coordinates in [-0.5, 0.5]^3
        grid_indices: [N, 3] voxel grid indices [0, resolution)^3
    """
    x = np.arange(resolution)
    y = np.arange(resolution)
    z = np.arange(resolution)
    grid_indices = np.stack(np.meshgrid(x, y, z, indexing="ij"), axis=-1).reshape(-1, 3)

    # Convert grid indices to world coordinates
    # Voxel centers: (i + 0.5) / resolution maps [0, 1], then shift to [-0.5, 0.5]
    coords = (grid_indices + 0.5) / resolution - 0.5

    return coords.astype(np.float32), grid_indices


def world_to_camera(xyz_world, c2w_matrix):
    """
    Transform world coordinates to camera coordinates.

    Args:
        xyz_world: [N, 3] world coordinates
        c2w_matrix: [4, 4] camera-to-world matrix (NeRF style)

    Returns:
        xyz_cam: [N, 3] camera coordinates
    """
    # Apply NeRF coordinate system conversion (same as components.py)
    c2w_corrected = c2w_matrix.copy()
    c2w_corrected[:3, 1:3] *= -1  # Flip Y and Z axes (OpenGL to OpenCV)

    # Compute world-to-camera matrix
    w2c = np.linalg.inv(c2w_corrected)

    # Convert to homogeneous coordinates
    xyz_world_homo = np.concatenate([xyz_world, np.ones((xyz_world.shape[0], 1))], axis=1)

    # Transform to camera coordinates
    xyz_cam_homo = xyz_world_homo @ w2c.T
    xyz_cam = xyz_cam_homo[:, :3]

    return xyz_cam


def project_to_image(xyz_cam, focal_length, cx, cy, width, height):
    """
    Project camera coordinates to image pixels.

    Args:
        xyz_cam: [N, 3] camera coordinates
        focal_length: camera focal length
        cx, cy: camera principal point
        width, height: image dimensions

    Returns:
        u, v: [N] pixel coordinates
        depth: [N] depth values (Z coordinate)
        valid_mask: [N] bool mask for valid projections
    """
    # Perspective projection
    depth = xyz_cam[:, 2]

    # Avoid division by zero
    valid_depth = depth > 0

    u = np.zeros_like(depth)
    v = np.zeros_like(depth)

    u[valid_depth] = focal_length * xyz_cam[valid_depth, 0] / depth[valid_depth] + cx
    v[valid_depth] = focal_length * xyz_cam[valid_depth, 1] / depth[valid_depth] + cy

    # Check if projections are within image bounds
    valid_u = (u >= 0) & (u < width)
    valid_v = (v >= 0) & (v < height)
    valid_mask = valid_depth & valid_u & valid_v

    return u, v, depth, valid_mask


def sample_depth_bilinear(depth_image, u, v):
    """
    Sample depth values from depth image using bilinear interpolation.

    Args:
        depth_image: [H, W] depth image
        u, v: [N] pixel coordinates (float)

    Returns:
        sampled_depth: [N] interpolated depth values
    """
    height, width = depth_image.shape

    # Floor coordinates
    u0 = np.floor(u).astype(np.int32)
    v0 = np.floor(v).astype(np.int32)
    u1 = u0 + 1
    v1 = v0 + 1

    # Clip to image bounds
    u0 = np.clip(u0, 0, width - 1)
    u1 = np.clip(u1, 0, width - 1)
    v0 = np.clip(v0, 0, height - 1)
    v1 = np.clip(v1, 0, height - 1)

    # Bilinear interpolation weights
    wu = u - u0
    wv = v - v0

    # Sample four corners
    d00 = depth_image[v0, u0]
    d01 = depth_image[v0, u1]
    d10 = depth_image[v1, u0]
    d11 = depth_image[v1, u1]

    # Interpolate
    d0 = d00 * (1 - wu) + d01 * wu
    d1 = d10 * (1 - wu) + d11 * wu
    sampled_depth = d0 * (1 - wv) + d1 * wv

    return sampled_depth


def compute_tsdf(
    voxel_coords,
    depth_image,
    transform_matrix,
    depth_min,
    depth_max,
    camera_angle_x,
    resolution,
    truncation=0.05,
):
    """
    Compute TSDF for a single view.

    Args:
        voxel_coords: [N, 3] voxel center coordinates in world space
        depth_image: [H, W] normalized depth image [0, 1]
        transform_matrix: [4, 4] camera-to-world matrix
        depth_min, depth_max: depth range
        camera_angle_x: camera field of view
        resolution: depth image resolution
        truncation: truncation distance

    Returns:
        tsdf: [N] truncated signed distance values
        weight: [N] observation weights (1 = observed, 0 = unobserved)
    """
    height, width = depth_image.shape

    # Camera intrinsics
    focal_length = width / (2.0 * np.tan(camera_angle_x / 2.0))
    cx, cy = width / 2.0, height / 2.0

    # Transform voxels to camera space
    c2w = np.array(transform_matrix)
    xyz_cam = world_to_camera(voxel_coords, c2w)

    # Project to image
    u, v, depth_voxel, valid_mask = project_to_image(xyz_cam, focal_length, cx, cy, width, height)

    # Sample depth from image
    depth_surface_normalized = sample_depth_bilinear(depth_image, u, v)

    # Denormalize depth
    depth_surface = depth_surface_normalized * (depth_max - depth_min) + depth_min

    # Compute signed distance: positive = outside, negative = inside
    sdf = depth_surface - depth_voxel

    # Apply truncation
    tsdf = np.clip(sdf, -truncation, truncation)

    # Initialize weight: 1 for observed, 0 for unobserved
    # A voxel is observed if:
    # 1. It projects to valid image coordinates (valid_mask)
    # 2. It's not occluded: sdf > -truncation (within truncation distance from surface)
    #    If sdf <= -truncation, the voxel is far behind the surface (occluded)
    observed_mask = valid_mask & (sdf > -truncation)
    weight = observed_mask.astype(np.float32)

    # Set unobserved voxels to +truncation (outside/unknown)
    tsdf[~observed_mask] = truncation

    return tsdf, weight


def encode_tsdf_for_instance(instance, output_dir, resolution=64, truncation=0.05):
    """
    Encode TSDF for all views of a single instance.

    Args:
        instance: sha256 identifier
        output_dir: dataset output directory
        resolution: voxel grid resolution
        truncation: truncation distance

    Returns:
        record: dict with processing results
    """
    try:
        # Generate voxel grid
        voxel_coords, grid_indices = get_voxel_grid(resolution)

        # Load transforms and depth images
        renders_dir = os.path.join(output_dir, "renders_cond", instance)
        with open(os.path.join(renders_dir, "transforms.json")) as f:
            metadata = json.load(f)

        # Create output directory
        tsdf_dir = os.path.join(output_dir, "tsdfs", instance)
        os.makedirs(tsdf_dir, exist_ok=True)

        # Process each view
        for view_idx, frame in enumerate(metadata["frames"]):
            # Load depth image
            rgb_filename = os.path.basename(frame["file_path"])
            view_name = rgb_filename.split(".")[0]
            depth_path = os.path.join(renders_dir, f"{view_name}_depth.png")

            if not os.path.exists(depth_path):
                print(f"Depth image not found: {depth_path}")
                continue

            # Read depth image (16-bit PNG)
            depth_img = Image.open(depth_path)
            depth_array = np.array(depth_img).astype(np.float32)
            depth_normalized = depth_array / 65535.0  # Normalize to [0, 1]

            # Get camera parameters
            depth_min = frame["depth"]["min"]
            depth_max = frame["depth"]["max"]
            camera_angle_x = frame["camera_angle_x"]
            transform_matrix = frame["transform_matrix"]

            # Compute TSDF
            tsdf, weight = compute_tsdf(
                voxel_coords,
                depth_normalized,
                transform_matrix,
                depth_min,
                depth_max,
                camera_angle_x,
                depth_normalized.shape[0],
                truncation,
            )

            # Reshape to 3D grid
            tsdf_volume = tsdf.reshape(resolution, resolution, resolution)
            weight_volume = weight.reshape(resolution, resolution, resolution)

            # Stack weight and tsdf: shape [2, 64, 64, 64]
            # Channel 0: weight, Channel 1: tsdf
            tsdf_with_weight = np.stack([weight_volume, tsdf_volume], axis=0)

            # Save TSDF with weight
            output_path = os.path.join(tsdf_dir, f"{view_name}.npz")
            np.savez_compressed(output_path, tsdf=tsdf_with_weight)

        return {"sha256": instance, "tsdf_encoded": True}

    except Exception as e:
        print(f"Error processing {instance}: {e}")
        import traceback

        traceback.print_exc()
        return {"sha256": instance, "tsdf_encoded": False}


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--output_dir", type=str, required=True, help="Directory containing the dataset"
    )
    parser.add_argument(
        "--filter_low_aesthetic_score",
        type=float,
        default=None,
        help="Filter objects with aesthetic score lower than this value",
    )
    parser.add_argument(
        "--instances",
        type=str,
        default=None,
        help="Instances to process (file path or comma-separated list)",
    )
    parser.add_argument("--resolution", type=int, default=64, help="Voxel grid resolution")
    parser.add_argument("--truncation", type=float, default=0.05, help="Truncation distance")
    parser.add_argument("--rank", type=int, default=0)
    parser.add_argument("--world_size", type=int, default=1)
    parser.add_argument("--max_workers", type=int, default=None)
    opt = parser.parse_args()
    opt = edict(vars(opt))

    # Create output directory
    os.makedirs(os.path.join(opt.output_dir, "tsdfs"), exist_ok=True)

    # Load metadata
    if not os.path.exists(os.path.join(opt.output_dir, "metadata.csv")):
        raise ValueError("metadata.csv not found")

    metadata = pd.read_csv(os.path.join(opt.output_dir, "metadata.csv"))

    # Filter metadata
    if opt.instances is not None:
        if os.path.exists(opt.instances):
            with open(opt.instances) as f:
                instances = f.read().splitlines()
        else:
            instances = opt.instances.split(",")
        metadata = metadata[metadata["sha256"].isin(instances)]
    else:
        if opt.filter_low_aesthetic_score is not None:
            metadata = metadata[metadata["aesthetic_score"] >= opt.filter_low_aesthetic_score]
        metadata = metadata[metadata["voxelized"] == True]
        metadata = metadata[metadata["cond_rendered"] == True]
        if "tsdf_encoded" in metadata.columns:
            metadata = metadata[metadata["tsdf_encoded"] == False]

    # Distributed processing
    start = len(metadata) * opt.rank // opt.world_size
    end = len(metadata) * (opt.rank + 1) // opt.world_size
    metadata = metadata[start:end]

    records = []

    # Filter out already processed instances
    sha256s = list(metadata["sha256"].values)
    for sha256 in copy.copy(sha256s):
        tsdf_dir = os.path.join(opt.output_dir, "tsdfs", sha256)
        if os.path.exists(tsdf_dir) and len(os.listdir(tsdf_dir)) > 0:
            records.append({"sha256": sha256, "tsdf_encoded": True})
            sha256s.remove(sha256)

    print(f"Processing {len(sha256s)} objects...")

    # Process objects
    max_workers = opt.max_workers or os.cpu_count()
    try:
        with ThreadPoolExecutor(max_workers=max_workers) as executor, tqdm(
            total=len(sha256s), desc="Encoding TSDFs"
        ) as pbar:

            def worker(sha256):
                try:
                    record = encode_tsdf_for_instance(
                        sha256, opt.output_dir, opt.resolution, opt.truncation
                    )
                    records.append(record)
                    pbar.update()
                except Exception as e:
                    print(f"Error processing {sha256}: {e}")
                    pbar.update()

            executor.map(worker, sha256s)
            executor.shutdown(wait=True)
    except:
        print("Error happened during processing.")

    # Save records
    records_df = pd.DataFrame.from_records(records)
    records_df.to_csv(os.path.join(opt.output_dir, f"tsdf_encoded_{opt.rank}.csv"), index=False)
