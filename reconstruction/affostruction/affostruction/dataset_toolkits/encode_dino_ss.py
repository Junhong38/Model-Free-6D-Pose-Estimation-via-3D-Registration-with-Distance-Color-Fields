import os
import sys

sys.path.append(os.path.join(os.path.dirname(__file__), ".."))
import json
import argparse
import torch
import torch.nn.functional as F
import numpy as np
import pandas as pd
from tqdm import tqdm
from easydict import EasyDict as edict

# ThreadPoolExecutor not needed for this script
from torchvision import transforms
from PIL import Image


torch.set_grad_enabled(False)


def depth_to_camera_coords(depth_normalized, depth_min, depth_max, focal_length, cx, cy):
    """
    Convert depth image to camera coordinates.

    Args:
        depth_normalized: [H, W] normalized depth [0, 1]
        depth_min, depth_max: depth range
        focal_length: camera focal length
        cx, cy: principal point

    Returns:
        xyz_cam: [H, W, 3] camera coordinates
        valid_mask: [H, W] bool mask for valid depths
    """
    height, width = depth_normalized.shape

    # Denormalize depth
    depth = depth_normalized * (depth_max - depth_min) + depth_min

    # Valid mask (depth > 0)
    valid_mask = depth > 0

    # Pixel grid
    u, v = np.meshgrid(np.arange(width), np.arange(height))

    # Back-projection
    x = (u - cx) * depth / focal_length
    y = (v - cy) * depth / focal_length
    z = depth

    xyz_cam = np.stack([x, y, z], axis=-1)

    return xyz_cam, valid_mask


def camera_to_world(xyz_cam, c2w_matrix):
    """
    Transform camera coordinates to world coordinates.

    Args:
        xyz_cam: [H, W, 3] or [N, 3] camera coordinates
        c2w_matrix: [4, 4] camera-to-world matrix

    Returns:
        xyz_world: same shape as xyz_cam, world coordinates
    """
    original_shape = xyz_cam.shape
    xyz_cam_flat = xyz_cam.reshape(-1, 3)

    # Apply NeRF coordinate system conversion (OpenGL to OpenCV)
    c2w_corrected = c2w_matrix.copy()
    c2w_corrected[:3, 1:3] *= -1

    # Convert to homogeneous coordinates
    xyz_cam_homo = np.concatenate([xyz_cam_flat, np.ones((xyz_cam_flat.shape[0], 1))], axis=1)

    # Transform to world coordinates
    xyz_world_homo = xyz_cam_homo @ c2w_corrected.T
    xyz_world = xyz_world_homo[:, :3]

    return xyz_world.reshape(original_shape)


def encode_dino_ss_for_view(
    rgb_path,
    depth_path,
    transform_matrix,
    depth_min,
    depth_max,
    camera_angle_x,
    dinov2_model,
    transform,
    device="cuda",
):
    """
    Encode DINOv2 features for a single view as sparse tensor.

    Returns:
        sparse_features: torch.sparse.FloatTensor [1024, 64, 64, 64]
    """
    # Load RGB image
    rgb_image = Image.open(rgb_path).convert("RGBA")
    rgb_image = rgb_image.resize((518, 518), Image.Resampling.LANCZOS)
    rgb_array = np.array(rgb_image).astype(np.float32) / 255
    rgb_array = rgb_array[:, :, :3] * rgb_array[:, :, 3:]  # Alpha blending
    rgb_tensor = torch.from_numpy(rgb_array).permute(2, 0, 1).float()
    rgb_tensor = transform(rgb_tensor).unsqueeze(0).to(device)

    # Load depth image
    depth_image = Image.open(depth_path)
    depth_array = np.array(depth_image).astype(np.float32) / 65535.0  # Normalize to [0, 1]

    # Camera intrinsics
    height, width = depth_array.shape
    focal_length = width / (2.0 * np.tan(camera_angle_x / 2.0))
    cx, cy = width / 2.0, height / 2.0

    # Depth to camera coordinates
    xyz_cam, valid_mask = depth_to_camera_coords(
        depth_array, depth_min, depth_max, focal_length, cx, cy
    )

    # Camera to world coordinates
    c2w = np.array(transform_matrix)
    xyz_world = camera_to_world(xyz_cam, c2w)

    # Extract valid points
    xyz_valid = xyz_world[valid_mask]  # [N, 3]
    xyz_cam_valid = xyz_cam[valid_mask]  # [N, 3] - camera coords for feature sampling

    # Filter points outside [-0.5, 0.5] bounds
    bounds_mask = (xyz_valid >= -0.5) & (xyz_valid <= 0.5)
    bounds_mask = bounds_mask.all(axis=1)  # All 3 coords must be in bounds
    xyz_valid = xyz_valid[bounds_mask]
    xyz_cam_valid = xyz_cam_valid[bounds_mask]  # Also filter camera coords

    if len(xyz_valid) == 0:
        # Return empty sparse tensor
        return torch.sparse_coo_tensor(
            indices=torch.zeros(4, 0, dtype=torch.long),
            values=torch.zeros(0),
            size=[1024, 64, 64, 64],
        )

    # Convert to voxel indices
    xyz_valid_torch = torch.from_numpy(xyz_valid).float().to(device)
    voxel_indices = ((xyz_valid_torch + 0.5) * 64).long()
    voxel_indices = torch.clamp(voxel_indices, 0, 63)  # [N, 3]

    # Extract DINOv2 features
    with torch.no_grad():
        features_dict = dinov2_model(rgb_tensor, is_training=True)
        # features: [1, num_patches, 1024]
        # Remove register tokens and CLS token
        n_patch = 518 // 14  # 37
        patchtokens = features_dict["x_prenorm"][:, dinov2_model.num_register_tokens + 1 :]
        patchtokens = patchtokens.permute(0, 2, 1).reshape(
            1, 1024, n_patch, n_patch
        )  # [1, 1024, 37, 37]

    # Project 3D points to 2D image coordinates for feature sampling
    # Re-project to get UV coordinates
    # xyz_cam_valid already filtered for bounds (line 130-136)
    u_valid = focal_length * xyz_cam_valid[:, 0] / xyz_cam_valid[:, 2] + cx
    v_valid = focal_length * xyz_cam_valid[:, 1] / xyz_cam_valid[:, 2] + cy

    # Normalize to [-1, 1] for grid_sample
    uv_norm = torch.from_numpy(np.stack([u_valid, v_valid], axis=-1)).float()
    uv_norm[:, 0] = uv_norm[:, 0] / width * 2 - 1
    uv_norm[:, 1] = uv_norm[:, 1] / height * 2 - 1
    uv_norm = uv_norm.to(device)  # [N, 2]

    # Sample features using bilinear interpolation
    # patchtokens: [1, 1024, 37, 37]
    # uv_norm: [N, 2] -> [1, N, 1, 2] for grid_sample
    sampled_features = F.grid_sample(
        patchtokens,
        uv_norm.unsqueeze(0).unsqueeze(2),  # [1, N, 1, 2]
        mode="bilinear",
        align_corners=False,
    )  # [1, 1024, N, 1]
    sampled_features = sampled_features.squeeze(3).squeeze(0).permute(1, 0)  # [N, 1024]

    # Create sparse hybrid COO tensor for this single view
    # Format: (64, 64, 64, 1024) with 3 sparse dims (x,y,z) + 1 dense dim (features)
    N = voxel_indices.shape[0]

    if N == 0:
        # Empty tensor
        return torch.sparse_coo_tensor(
            indices=torch.zeros(3, 0, dtype=torch.long),
            values=torch.zeros(0, 1024),
            size=[64, 64, 64, 1024],
        )

    # Move to CPU and convert to float16
    voxel_indices_cpu = voxel_indices.cpu()
    sampled_features_cpu = sampled_features.cpu().half()  # [N, 1024] float16

    # Build hybrid COO indices: [sparse_dims, nnz] = [3, N]
    # Only store (x, y, z) coordinates, features are dense
    coo_indices = voxel_indices_cpu.T  # [3, N]
    coo_values = sampled_features_cpu  # [N, 1024]

    # Create sparse hybrid tensor (coalesce will average any duplicate voxels within this view)
    sparse_features = torch.sparse_coo_tensor(
        indices=coo_indices, values=coo_values, size=[64, 64, 64, 1024]
    ).coalesce()

    return sparse_features


def encode_dino_ss_for_instance(instance, output_dir, dinov2_model, transform, device="cuda"):
    """
    Encode DINOv2 sparse features for all views of a single instance.

    Args:
        instance: sha256 identifier
        output_dir: dataset output directory
        dinov2_model: DINOv2 model
        transform: image transform
        device: torch device

    Returns:
        record: dict with processing results
    """
    try:
        # Load transforms
        renders_dir = os.path.join(output_dir, "renders_cond", instance)
        with open(os.path.join(renders_dir, "transforms.json")) as f:
            metadata = json.load(f)

        # Create output directory
        dino_ss_dir = os.path.join(output_dir, "dino_ss", instance)
        os.makedirs(dino_ss_dir, exist_ok=True)

        # Process each view
        for view_idx, frame in enumerate(metadata["frames"]):
            # Get file paths
            rgb_filename = os.path.basename(frame["file_path"])
            view_name = rgb_filename.split(".")[0]
            rgb_path = os.path.join(renders_dir, rgb_filename)
            depth_path = os.path.join(renders_dir, f"{view_name}_depth.png")

            if not os.path.exists(rgb_path) or not os.path.exists(depth_path):
                print(f"Missing files for {instance} view {view_idx}")
                continue

            # Get camera parameters
            depth_min = frame["depth"]["min"]
            depth_max = frame["depth"]["max"]
            camera_angle_x = frame["camera_angle_x"]
            transform_matrix = frame["transform_matrix"]

            # Encode sparse features
            sparse_features = encode_dino_ss_for_view(
                rgb_path,
                depth_path,
                transform_matrix,
                depth_min,
                depth_max,
                camera_angle_x,
                dinov2_model,
                transform,
                device,
            )

            # Save sparse hybrid tensor as NPZ (more efficient)
            output_path = os.path.join(dino_ss_dir, f"{view_name}.npz")

            # Extract indices and values from sparse tensor
            sparse_indices = sparse_features._indices().numpy()  # [3, nnz]
            sparse_values = sparse_features._values().numpy()  # [nnz, 1024]

            np.savez_compressed(
                output_path,
                indices=sparse_indices.astype(np.uint8),  # [3, nnz] voxel coords [0, 63]
                values=sparse_values,  # [nnz, 1024] float16
                shape=np.array([64, 64, 64, 1024], dtype=np.int32),
            )

        return {"sha256": instance, "dino_ss_encoded": True}

    except Exception as e:
        print(f"Error processing {instance}: {e}")
        import traceback

        traceback.print_exc()
        return {"sha256": instance, "dino_ss_encoded": False}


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
    parser.add_argument("--model", type=str, default="dinov2_vitl14_reg", help="DINOv2 model")
    parser.add_argument("--rank", type=int, default=0)
    parser.add_argument("--world_size", type=int, default=1)
    parser.add_argument("--max_workers", type=int, default=1, help="Number of parallel workers")
    opt = parser.parse_args()
    opt = edict(vars(opt))

    # Create output directory
    os.makedirs(os.path.join(opt.output_dir, "dino_ss"), exist_ok=True)

    # Load DINOv2 model
    print(f"Loading DINOv2 model: {opt.model}")
    dinov2_model = torch.hub.load("facebookresearch/dinov2", opt.model)
    dinov2_model.eval().cuda()

    # Image transform
    transform = transforms.Compose(
        [
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
        ]
    )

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
        metadata = metadata[metadata["cond_rendered"] == True]
        if "dino_ss_encoded" in metadata.columns:
            metadata = metadata[metadata["dino_ss_encoded"] == False]

    # Distributed processing
    start = len(metadata) * opt.rank // opt.world_size
    end = len(metadata) * (opt.rank + 1) // opt.world_size
    metadata = metadata[start:end]

    records = []

    # Filter out already processed instances
    sha256s = list(metadata["sha256"].values)
    for sha256 in sha256s.copy():
        dino_ss_dir = os.path.join(opt.output_dir, "dino_ss", sha256)
        if os.path.exists(dino_ss_dir) and len(os.listdir(dino_ss_dir)) > 0:
            records.append({"sha256": sha256, "dino_ss_encoded": True})
            sha256s.remove(sha256)

    print(f"Processing {len(sha256s)} objects...")

    # Process objects
    for sha256 in tqdm(sha256s, desc="Encoding DINOv2 sparse features"):
        record = encode_dino_ss_for_instance(sha256, opt.output_dir, dinov2_model, transform)
        records.append(record)

    # Save records
    records_df = pd.DataFrame.from_records(records)
    records_df.to_csv(os.path.join(opt.output_dir, f"dino_ss_encoded_{opt.rank}.csv"), index=False)
