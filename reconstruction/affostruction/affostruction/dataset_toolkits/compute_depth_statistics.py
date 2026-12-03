#!/usr/bin/env python3
"""
Compute mean and std statistics for depth images across datasets.
This helps us create proper normalization values for depth conditioning.
"""

import os
import numpy as np
from PIL import Image
from tqdm import tqdm
import argparse
import json


class OnlineStats:
    """
    Compute mean and variance using Welford's online algorithm.
    Numerically stable and memory efficient.
    Optimized for single-channel (grayscale) depth images.
    """

    def __init__(self):
        self.n = 0
        self.mean = 0.0
        self.M2 = 0.0

    def update(self, values):
        """
        Update statistics with new values.
        values: 1D array of values
        """
        values = values.flatten()
        for val in values:
            self.n += 1
            delta = val - self.mean
            self.mean += delta / self.n
            delta2 = val - self.mean
            self.M2 += delta * delta2

    def get_mean(self):
        return self.mean

    def get_std(self):
        if self.n < 2:
            return 0.0
        return np.sqrt(self.M2 / self.n)

    def get_variance(self):
        if self.n < 2:
            return 0.0
        return self.M2 / self.n


def find_depth_images(dataset_root):
    """Find all depth images in a dataset."""
    renders_cond = os.path.join(dataset_root, "renders_cond")
    if not os.path.exists(renders_cond):
        return []

    depth_files = []
    for obj_dir in os.listdir(renders_cond):
        obj_path = os.path.join(renders_cond, obj_dir)
        if os.path.isdir(obj_path):
            # Find all *_depth.png files in this directory
            for f in os.listdir(obj_path):
                if f.endswith("_depth.png"):
                    depth_files.append(os.path.join(obj_path, f))

    return sorted(depth_files)


def compute_statistics(depth_files, sample_rate=1.0, max_images=None):
    """
    Compute mean and std for a list of depth images.

    Args:
        depth_files: List of paths to depth images
        sample_rate: Fraction of images to use (0.0 to 1.0)
        max_images: Maximum number of images to process
    """
    # Sample images if needed
    if sample_rate < 1.0:
        n_samples = int(len(depth_files) * sample_rate)
        indices = np.random.choice(len(depth_files), n_samples, replace=False)
        depth_files = [depth_files[i] for i in sorted(indices)]

    if max_images is not None and len(depth_files) > max_images:
        depth_files = depth_files[:max_images]

    # Initialize statistics
    stats = OnlineStats()

    # Process images
    print(f"Processing {len(depth_files)} depth images...")
    for depth_path in tqdm(depth_files):
        try:
            # Load 16-bit depth image and resize to match training (518x518)
            depth = Image.open(depth_path)
            depth = depth.resize((518, 518), Image.LANCZOS)
            depth_array = np.array(depth).astype(np.float32)

            # Normalize to [0, 1]
            depth_normalized = depth_array / 65535.0

            # Load corresponding RGB image to get alpha mask
            rgb_path = depth_path.replace("_depth.png", ".png")
            rgb = Image.open(rgb_path)
            rgb = rgb.resize((518, 518), Image.LANCZOS)
            alpha = np.array(rgb.getchannel(3)).astype(np.float32) / 255.0
            # Only use pixels where alpha > 0 (valid object pixels)
            valid_mask = alpha > 0
            valid_depth = depth_normalized[valid_mask]
            stats.update(valid_depth)

        except Exception as e:
            print(f"Error processing {depth_path}: {e}")
            continue

    return stats


def main():
    parser = argparse.ArgumentParser(description="Compute depth image statistics")
    parser.add_argument(
        "--data_dirs",
        type=str,
        default="/datasets/trellis/3d-future,/datasets/trellis/abo,/datasets/trellis/hssd",
        help="Comma-separated list of dataset directories",
    )
    parser.add_argument(
        "--sample_rate", type=float, default=1.0, help="Fraction of images to sample (0.0 to 1.0)"
    )
    parser.add_argument(
        "--max_per_dataset", type=int, default=None, help="Maximum images per dataset"
    )
    parser.add_argument("--output", type=str, default=None, help="Output JSON file for statistics")
    args = parser.parse_args()

    data_dirs = args.data_dirs.split(",")

    # Statistics per dataset
    dataset_stats = {}
    all_files = []

    print("=" * 80)
    print("Computing Depth Image Statistics")
    print("=" * 80)

    for data_dir in data_dirs:
        dataset_name = os.path.basename(data_dir.rstrip("/"))
        print(f"\n### Dataset: {dataset_name}")
        print(f"Path: {data_dir}")

        # Find depth images
        depth_files = find_depth_images(data_dir)
        print(f"Found {len(depth_files)} depth images")

        if len(depth_files) == 0:
            print("No depth images found, skipping...")
            continue

        # Compute statistics
        stats = compute_statistics(depth_files, args.sample_rate, args.max_per_dataset)

        mean_single = stats.get_mean()
        std_single = stats.get_std()

        # Replicate to 3 channels for compatibility with RGB normalization format
        mean = [mean_single, mean_single, mean_single]
        std = [std_single, std_single, std_single]

        dataset_stats[dataset_name] = {
            "n_images": len(depth_files),
            "n_pixels": stats.n,
            "mean": mean,
            "std": std,
        }

        print(f"Processed: {len(depth_files)} images ({stats.n:,} pixels)")
        print(f"Mean: [{mean[0]:.6f}, {mean[1]:.6f}, {mean[2]:.6f}]")
        print(f"Std:  [{std[0]:.6f}, {std[1]:.6f}, {std[2]:.6f}]")

        all_files.extend(depth_files)

    # Compute combined statistics
    if len(all_files) > 0:
        print("\n" + "=" * 80)
        print("Combined Statistics (All Datasets)")
        print("=" * 80)

        combined_stats = compute_statistics(all_files, args.sample_rate, None)
        combined_mean_single = combined_stats.get_mean()
        combined_std_single = combined_stats.get_std()

        # Replicate to 3 channels for compatibility
        combined_mean = [combined_mean_single, combined_mean_single, combined_mean_single]
        combined_std = [combined_std_single, combined_std_single, combined_std_single]

        print(f"Total images: {len(all_files)}")
        print(f"Total pixels: {combined_stats.n:,}")
        print(
            f"\nMean: {combined_mean_single:.6f} (replicated to [{combined_mean[0]:.6f}, {combined_mean[1]:.6f}, {combined_mean[2]:.6f}])"
        )
        print(
            f"Std:  {combined_std_single:.6f} (replicated to [{combined_std[0]:.6f}, {combined_std[1]:.6f}, {combined_std[2]:.6f}])"
        )

        # Compare with ImageNet normalization
        imagenet_mean = np.array([0.485, 0.456, 0.406])
        imagenet_std = np.array([0.229, 0.224, 0.225])

        print("\n" + "=" * 80)
        print("Comparison with ImageNet Normalization")
        print("=" * 80)
        print(
            f"ImageNet Mean: [{imagenet_mean[0]:.6f}, {imagenet_mean[1]:.6f}, {imagenet_mean[2]:.6f}]"
        )
        print(
            f"Depth Mean:    [{combined_mean[0]:.6f}, {combined_mean[1]:.6f}, {combined_mean[2]:.6f}]"
        )
        print(
            f"Difference:    [{combined_mean[0]-imagenet_mean[0]:.6f}, {combined_mean[1]-imagenet_mean[1]:.6f}, {combined_mean[2]-imagenet_mean[2]:.6f}]"
        )
        print()
        print(
            f"ImageNet Std:  [{imagenet_std[0]:.6f}, {imagenet_std[1]:.6f}, {imagenet_std[2]:.6f}]"
        )
        print(
            f"Depth Std:     [{combined_std[0]:.6f}, {combined_std[1]:.6f}, {combined_std[2]:.6f}]"
        )
        print(
            f"Difference:    [{combined_std[0]-imagenet_std[0]:.6f}, {combined_std[1]-imagenet_std[1]:.6f}, {combined_std[2]-imagenet_std[2]:.6f}]"
        )

        # Recommendation
        print("\n" + "=" * 80)
        print("Recommended Normalization for Depth Images")
        print("=" * 80)
        print(f"transforms.Normalize(")
        print(
            f"    mean=[{combined_mean[0]:.6f}, {combined_mean[1]:.6f}, {combined_mean[2]:.6f}],"
        )
        print(f"    std=[{combined_std[0]:.6f}, {combined_std[1]:.6f}, {combined_std[2]:.6f}]")
        print(f")")

        # Save to file if requested
        if args.output:
            output_data = {
                "datasets": dataset_stats,
                "combined": {
                    "n_images": len(all_files),
                    "n_pixels": combined_stats.n,
                    "mean": combined_mean,
                    "std": combined_std,
                },
                "recommendation": {"mean": combined_mean, "std": combined_std},
            }
            with open(args.output, "w") as f:
                json.dump(output_data, f, indent=2)
            print(f"\n✓ Statistics saved to {args.output}")

    else:
        print("\n⚠ No depth images found in any dataset")


if __name__ == "__main__":
    main()
