#!/usr/bin/env python3
"""
Update metadata.csv with resampled voxel and latent information.

This script merges the voxelized_resampled and ss_latent_resampled CSV files
into the main metadata.csv file.

Usage:
    python update_metadata_resampled.py --data_dir ~/datasets/trellis/affo
"""

import os
import argparse
import pandas as pd
import glob


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--data_dir", type=str, required=True, help="Directory containing metadata.csv"
    )
    parser.add_argument(
        "--backup",
        action="store_true",
        help="Create backup of metadata.csv before updating",
    )
    args = parser.parse_args()

    metadata_path = os.path.join(args.data_dir, "metadata.csv")
    if not os.path.exists(metadata_path):
        print(f"Error: metadata.csv not found at {metadata_path}")
        return

    # Load metadata
    print(f"Loading metadata from {metadata_path}")
    metadata = pd.read_csv(metadata_path)
    print(f"Loaded {len(metadata)} rows")

    # Backup if requested
    if args.backup:
        backup_path = metadata_path + ".backup"
        metadata.to_csv(backup_path, index=False)
        print(f"Created backup at {backup_path}")

    # Find and merge voxelized_resampled CSV files
    voxelized_resampled_files = sorted(
        glob.glob(os.path.join(args.data_dir, "voxelized_resampled_*.csv"))
    )
    print(f"\nFound {len(voxelized_resampled_files)} voxelized_resampled CSV files")

    if voxelized_resampled_files:
        voxelized_dfs = []
        for csv_file in voxelized_resampled_files:
            df = pd.read_csv(csv_file)
            voxelized_dfs.append(df)
            print(f"  - {os.path.basename(csv_file)}: {len(df)} rows")

        # Combine all voxelized_resampled data
        voxelized_combined = pd.concat(voxelized_dfs, ignore_index=True)
        # Remove duplicates, keeping the last occurrence
        voxelized_combined = voxelized_combined.drop_duplicates(subset=["sha256"], keep="last")
        print(f"Combined voxelized_resampled data: {len(voxelized_combined)} unique samples")

        # Merge with metadata
        # First, ensure voxelized_resampled column exists in metadata
        if "voxelized_resampled" not in metadata.columns:
            metadata["voxelized_resampled"] = False

        # Update metadata with voxelized_resampled info
        metadata = metadata.set_index("sha256")
        voxelized_combined = voxelized_combined.set_index("sha256")

        # Update existing rows
        for col in voxelized_combined.columns:
            if col in metadata.columns and col != "sha256":
                # Update existing column
                metadata.update(voxelized_combined[col])
            else:
                # Add new column
                metadata[col] = voxelized_combined[col]

        metadata = metadata.reset_index()
        print("Merged voxelized_resampled data into metadata")

    # Find and merge ss_latent_resampled CSV files
    ss_latent_resampled_files = sorted(
        glob.glob(os.path.join(args.data_dir, "ss_latent_resampled_*.csv"))
    )
    print(f"\nFound {len(ss_latent_resampled_files)} ss_latent_resampled CSV files")

    if ss_latent_resampled_files:
        ss_latent_dfs = []
        for csv_file in ss_latent_resampled_files:
            df = pd.read_csv(csv_file)
            ss_latent_dfs.append(df)
            print(f"  - {os.path.basename(csv_file)}: {len(df)} rows")

        # Combine all ss_latent_resampled data
        ss_latent_combined = pd.concat(ss_latent_dfs, ignore_index=True)
        # Remove duplicates, keeping the last occurrence
        ss_latent_combined = ss_latent_combined.drop_duplicates(subset=["sha256"], keep="last")
        print(f"Combined ss_latent_resampled data: {len(ss_latent_combined)} unique samples")

        # Merge with metadata
        metadata = metadata.set_index("sha256")
        ss_latent_combined = ss_latent_combined.set_index("sha256")

        # Update existing rows
        for col in ss_latent_combined.columns:
            if col in metadata.columns and col != "sha256":
                # Update existing column
                metadata.update(ss_latent_combined[col])
            else:
                # Add new column - initialize with False for all rows
                metadata[col] = False
                # Then update with True for samples that have the latent
                metadata.loc[ss_latent_combined.index, col] = ss_latent_combined[col]

        metadata = metadata.reset_index()
        print("Merged ss_latent_resampled data into metadata")

    # Save updated metadata
    metadata.to_csv(metadata_path, index=False)
    print(f"\nUpdated metadata saved to {metadata_path}")
    print(f"Total rows: {len(metadata)}")

    # Print statistics
    if "voxelized_resampled" in metadata.columns:
        voxelized_resampled_count = metadata["voxelized_resampled"].sum()
        print(f"Samples with voxelized_resampled: {voxelized_resampled_count}")

    ss_latent_cols = [col for col in metadata.columns if col.startswith("ss_latent_resampled_")]
    if ss_latent_cols:
        print("\nss_latent_resampled statistics:")
        for col in ss_latent_cols:
            count = metadata[col].sum()
            print(f"  {col}: {count}")


if __name__ == "__main__":
    main()
