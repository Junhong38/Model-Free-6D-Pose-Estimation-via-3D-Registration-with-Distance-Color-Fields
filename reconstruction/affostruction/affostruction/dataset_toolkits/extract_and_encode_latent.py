import os
import sys

sys.path.append(os.path.join(os.path.dirname(__file__), ".."))
import copy
import json
import argparse
import torch
import torch.nn.functional as F
import numpy as np
import pandas as pd
import utils3d
from tqdm import tqdm
from easydict import EasyDict as edict
from concurrent.futures import ThreadPoolExecutor
from queue import Queue
from torchvision import transforms
from PIL import Image

import trellis.models as models
import trellis.modules.sparse as sp


torch.set_grad_enabled(False)
torch.set_float32_matmul_precision("high")
torch.backends.cuda.matmul.allow_tf32 = True


def get_data(frames, sha256, opt, render_dir):
    """Load and preprocess images for a single sample"""
    with ThreadPoolExecutor(max_workers=16) as executor:

        def worker(view):
            # Try renders first, fall back to renders_cond if renders doesn't exist
            image_path = os.path.join(opt.output_dir, render_dir, sha256, view["file_path"])
            try:
                image = Image.open(image_path)
            except:
                print(f"Error loading image {image_path}")
                return None
            image = image.resize((518, 518), Image.Resampling.LANCZOS)
            image = np.array(image).astype(np.float32) / 255
            image = image[:, :, :3] * image[:, :, 3:]
            image = torch.from_numpy(image).permute(2, 0, 1).float()

            c2w = torch.tensor(view["transform_matrix"])
            c2w[:3, 1:3] *= -1
            extrinsics = torch.inverse(c2w)
            fov = view["camera_angle_x"]
            intrinsics = utils3d.torch.intrinsics_from_fov_xy(torch.tensor(fov), torch.tensor(fov))

            return {"image": image, "extrinsics": extrinsics, "intrinsics": intrinsics}

        datas = executor.map(worker, frames)
        for data in datas:
            if data is not None:
                yield data


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--output_dir", type=str, required=True, help="Directory to save the metadata"
    )
    parser.add_argument(
        "--filter_low_aesthetic_score",
        type=float,
        default=None,
        help="Filter objects with aesthetic score lower than this value",
    )
    parser.add_argument(
        "--feat_model", type=str, default="dinov2_vitl14_reg", help="Feature extraction model"
    )
    parser.add_argument(
        "--enc_pretrained",
        type=str,
        default="microsoft/TRELLIS-image-large/ckpts/slat_enc_swin8_B_64l8_fp16",
        help="Pretrained encoder model",
    )
    parser.add_argument(
        "--model_root", type=str, default="results", help="Root directory of models"
    )
    parser.add_argument(
        "--enc_model",
        type=str,
        default=None,
        help="Encoder model. if specified, use this model instead of pretrained model",
    )
    parser.add_argument("--ckpt", type=str, default=None, help="Checkpoint to load")
    parser.add_argument("--instances", type=str, default=None, help="Instances to process")
    parser.add_argument("--batch_size", type=int, default=256)
    parser.add_argument("--rank", type=int, default=0)
    parser.add_argument("--world_size", type=int, default=1)
    parser.add_argument(
        "--use_compile",
        action="store_true",
        default=True,
        help="Use torch.compile() for DINOv2 model optimization (default: True)",
    )
    parser.add_argument(
        "--no_compile",
        action="store_false",
        dest="use_compile",
        help="Disable torch.compile() optimization",
    )
    parser.add_argument(
        "--use_amp",
        action="store_true",
        help="Use automatic mixed precision (FP16) for DINOv2 inference",
    )
    opt = parser.parse_args()
    opt = edict(vars(opt))

    # Print optimization settings
    if opt.use_compile:
        print("Optimization: torch.compile() enabled (mode=max-autotune)")
    if opt.use_amp:
        print("Optimization: Mixed precision (FP16) enabled")

    # Setup feature extraction model
    feature_name = opt.feat_model
    dinov2_model = torch.hub.load("facebookresearch/dinov2", opt.feat_model)
    dinov2_model.eval().cuda()

    # Apply torch.compile if requested
    if opt.use_compile:
        print("Compiling DINOv2 model with torch.compile()...")
        dinov2_model = torch.compile(dinov2_model, mode="max-autotune")
    transform = transforms.Compose(
        [
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
        ]
    )
    n_patch = 518 // 14

    # Setup encoder model
    if opt.enc_model is None:
        latent_name = f'{opt.feat_model}_{opt.enc_pretrained.split("/")[-1]}'
        encoder = models.from_pretrained(opt.enc_pretrained).eval().cuda()
    else:
        latent_name = f"{opt.feat_model}_{opt.enc_model}_{opt.ckpt}"
        cfg = edict(json.load(open(os.path.join(opt.model_root, opt.enc_model, "config.json"))))
        encoder = getattr(models, cfg.models.encoder.name)(**cfg.models.encoder.args).cuda()
        ckpt_path = os.path.join(opt.model_root, opt.enc_model, "ckpts", f"encoder_{opt.ckpt}.pt")
        encoder.load_state_dict(torch.load(ckpt_path), strict=False)
        encoder.eval()
        print(f"Loaded model from {ckpt_path}")

    os.makedirs(os.path.join(opt.output_dir, "latents", latent_name), exist_ok=True)

    # Get file list
    if os.path.exists(os.path.join(opt.output_dir, "metadata.csv")):
        metadata = pd.read_csv(os.path.join(opt.output_dir, "metadata.csv"))
    else:
        raise ValueError("metadata.csv not found")

    if opt.instances is not None:
        with open(opt.instances) as f:
            instances = f.read().splitlines()
        metadata = metadata[metadata["sha256"].isin(instances)]
    else:
        if opt.filter_low_aesthetic_score is not None:
            metadata = metadata[metadata["aesthetic_score"] >= opt.filter_low_aesthetic_score]
        # No need to check for feature_{feature_name} since we're generating it on-the-fly
        if f"latent_{latent_name}" in metadata.columns:
            metadata = metadata[metadata[f"latent_{latent_name}"] == False]

    start = len(metadata) * opt.rank // opt.world_size
    end = len(metadata) * (opt.rank + 1) // opt.world_size
    metadata = metadata[start:end]
    records = []

    # Filter out objects that are already processed
    sha256s = list(metadata["sha256"].values)
    for sha256 in copy.copy(sha256s):
        if os.path.exists(os.path.join(opt.output_dir, "latents", latent_name, f"{sha256}.npz")):
            records.append({"sha256": sha256, f"latent_{latent_name}": True})
            sha256s.remove(sha256)

    print(f"Processing {len(sha256s)} samples (rank {opt.rank}/{opt.world_size})")

    # Extract features and encode latents in one pass
    load_queue = Queue(maxsize=4)
    try:
        with ThreadPoolExecutor(max_workers=8) as loader_executor, ThreadPoolExecutor(
            max_workers=8
        ) as saver_executor:

            def loader(sha256):
                """Load images and metadata for a sample"""
                try:
                    # Try renders first, fall back to renders_cond if renders doesn't exist
                    renders_path = os.path.join(
                        opt.output_dir, "renders", sha256, "transforms.json"
                    )
                    renders_cond_path = os.path.join(
                        opt.output_dir, "renders_cond", sha256, "transforms.json"
                    )

                    if os.path.exists(renders_path):
                        render_dir = "renders"
                        metadata_path = renders_path
                    elif os.path.exists(renders_cond_path):
                        render_dir = "renders_cond"
                        metadata_path = renders_cond_path
                    else:
                        raise FileNotFoundError(
                            f"No transforms.json found in renders or renders_cond for {sha256}"
                        )

                    with open(metadata_path) as f:
                        metadata_json = json.load(f)
                    frames = metadata_json["frames"]
                    data = []
                    for datum in get_data(frames, sha256, opt, render_dir):
                        datum["image"] = transform(datum["image"])
                        data.append(datum)
                    positions = utils3d.io.read_ply(
                        os.path.join(opt.output_dir, "voxels", f"{sha256}.ply")
                    )[0]
                    load_queue.put((sha256, data, positions))
                except Exception as e:
                    print(f"Error loading data for {sha256}: {e}")

            loader_executor.map(loader, sha256s)

            def saver(sha256, pack):
                """Save latent to disk"""
                save_path = os.path.join(opt.output_dir, "latents", latent_name, f"{sha256}.npz")
                np.savez_compressed(save_path, **pack)
                records.append({"sha256": sha256, f"latent_{latent_name}": True})

            for _ in tqdm(range(len(sha256s)), desc="Extracting features and encoding latents"):
                sha256, data, positions = load_queue.get()
                positions = torch.from_numpy(positions).float().cuda(non_blocking=True)
                indices = ((positions + 0.5) * 64).long()
                assert torch.all(indices >= 0) and torch.all(
                    indices < 64
                ), "Some vertices are out of bounds"

                n_views = len(data)
                N = positions.shape[0]

                # Extract DINOv2 features
                patchtokens_lst = []
                uv_lst = []
                for i in range(0, n_views, opt.batch_size):
                    batch_data = data[i : i + opt.batch_size]
                    bs = len(batch_data)
                    batch_images = torch.stack([d["image"] for d in batch_data]).cuda(
                        non_blocking=True
                    )
                    batch_extrinsics = torch.stack([d["extrinsics"] for d in batch_data]).cuda(
                        non_blocking=True
                    )
                    batch_intrinsics = torch.stack([d["intrinsics"] for d in batch_data]).cuda(
                        non_blocking=True
                    )

                    # DINOv2 feature extraction with optional AMP
                    if opt.use_amp:
                        with torch.autocast(device_type="cuda", dtype=torch.float16):
                            features = dinov2_model(batch_images, is_training=True)
                    else:
                        features = dinov2_model(batch_images, is_training=True)
                    uv = (
                        utils3d.torch.project_cv(positions, batch_extrinsics, batch_intrinsics)[0]
                        * 2
                        - 1
                    )
                    patchtokens = (
                        features["x_prenorm"][:, dinov2_model.num_register_tokens + 1 :]
                        .permute(0, 2, 1)
                        .reshape(bs, 1024, n_patch, n_patch)
                    )
                    patchtokens_lst.append(patchtokens)
                    uv_lst.append(uv)

                patchtokens = torch.cat(patchtokens_lst, dim=0)
                uv = torch.cat(uv_lst, dim=0)

                # Sample features at voxel positions
                sampled_patchtokens = (
                    F.grid_sample(
                        patchtokens,
                        uv.unsqueeze(1),
                        mode="bilinear",
                        align_corners=False,
                    )
                    .squeeze(2)
                    .permute(0, 2, 1)
                )  # (n_views, N, 1024)

                # Average across views
                averaged_features = torch.mean(sampled_patchtokens, axis=0).half()  # (N, 1024)

                # Encode to latent using SLat VAE encoder
                feats = sp.SparseTensor(
                    feats=averaged_features.float(),
                    coords=torch.cat(
                        [
                            torch.zeros(N, 1, device="cuda").int(),
                            indices.int(),
                        ],
                        dim=1,
                    ),
                ).cuda()

                latent = encoder(feats, sample_posterior=False)
                assert torch.isfinite(latent.feats).all(), "Non-finite latent"

                # Prepare output pack
                pack = {
                    "feats": latent.feats.cpu().numpy().astype(np.float32),
                    "coords": latent.coords[:, 1:].cpu().numpy().astype(np.uint8),
                }

                # Save in background
                saver_executor.submit(saver, sha256, pack)

            saver_executor.shutdown(wait=True)
    except Exception as e:
        print(f"Error happened during processing: {e}")
        import traceback

        traceback.print_exc()

    records = pd.DataFrame.from_records(records)
    records.to_csv(
        os.path.join(opt.output_dir, f"latent_{latent_name}_{opt.rank}.csv"), index=False
    )
    print(f"Finished processing {len(records)} samples")
