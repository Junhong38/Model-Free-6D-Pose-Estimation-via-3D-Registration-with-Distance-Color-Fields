# reconstruction — Generative Reconstruction of the Reference (§3.2) and Query Lifting

Two things live here:

1. **Used by `run.py`:** loading a reconstructed reference mesh (`reference.py`) and back-projecting
   the query view to a colored point cloud (`query.py`). `run.py` reads finished meshes from
   [`reconstructed_meshes/`](reconstructed_meshes/); it does not run the generator.
2. **Building the meshes:** `make_anchors.py` / `run_anchor.py` turn each RGB-D reference view into
   a metric, textured mesh with Affostruction, the generator of the paper. This needs its own
   environment and the generator checkpoints (archive 6 of [`DATA.md`](../DATA.md)).

## Files
| File | Role |
|---|---|
| `reference.py` | load a reconstructed mesh, center it, sample points: `load_reference_mesh`, `sample_surface_points` |
| `query.py` | depth cleaning (erosion, bilateral filter) and pinhole back-projection: `lift_query` |
| `main.py` | **entry point** of the two above: `python -m reconstruction.main --mesh <mesh.glb>` |
| `make_anchors.py` | builds the reference meshes of the six benchmarks: picks the views, shards over GPUs, retries, links duplicate pairs |
| `run_anchor.py` | reconstructs a list of reference views of one dataset |
| `verify_anchors.py` | compares rebuilt meshes with the meshes of the paper |
| `reference_intrinsics/` | corrected intrinsics of the HO3D and YCBInEOAT reference cameras (see below) |
| `affostruction/` | the generator code |
| `third_party/bop_toolkit_lib/` | the two BOP toolkit modules the dataset loaders import |
| `env/` | `install.sh` and `requirements.txt` of the reconstruction environment |
| `reconstructed_meshes/` | where `run.py` reads the meshes from |

## Building the reference meshes

Only needed to regenerate the meshes; to reproduce the pose results, download them (archive 1).

### 1. Environment

Python 3.10, PyTorch 2.4.0 (CUDA 12.1). Needs gcc/g++, conda and a CUDA toolkit to compile a few
packages:

```bash
export CUDA_HOME=/usr/local/cuda-12.4
bash reconstruction/env/install.sh amodal3r
conda activate amodal3r
```

### 2. Checkpoints

Unpack archive 6 of [`DATA.md`](../DATA.md) anywhere (8.3 GB); `--ckpt_dir` is that folder:

```
ss_dit_scratch_resampled_camfix/step1000000.pt            sparse-structure flow transformer, trained with 3D rotation augmentation
ss_vae_rotaug_resampled/decoder_ema0.9999_step0050000.pt  its matching sparse-structure decoder
affostruction/pretrained/                                 Affostruction: config.json, ckpts/
hf/hub/models--microsoft--TRELLIS-image-large/            TRELLIS structured-latent flow and decoders
torch/hub/                                                DINOv2 ViT-L/14 (reg4), code and weights
sam_masks/<dataset>/<index:04d>.png                       reference masks (SAM 2), used instead of the dataset masks
```

The datasets are read from `./pose_data` or `POSE_DATA_ROOT` (archive 2).

### 3. Build

From the repository root; one process per GPU, finished meshes are skipped on a re-run:

```bash
python reconstruction/make_anchors.py --ckpt_dir <ckpts> --gpus 0,1 --out reconstruction/anchor_results
```

There are 2 416 unique reference views (HO3D 4, YCBInEOAT 5, YCB-V 55, LINEMOD 15, REAL275 1 447,
Toyota-Light 890); the 2 000 pairs of REAL275 and of Toyota-Light are completed with symlinks.
A mesh takes about 46 s on an RTX 3090, the full set about 30 GPU-hours. The output has the layout
of `reconstructed_meshes/`, so `MESH_ROOT=reconstruction/anchor_results python run.py ...` uses it.

### 4. Verify

Build the first two references of every dataset and compare them with the meshes of the paper
(archive 1 unpacked in `reconstructed_meshes/`):

```bash
python reconstruction/make_anchors.py --ckpt_dir <ckpts> --limit 2 --out /tmp/recon_verify
python reconstruction/verify_anchors.py --out /tmp/recon_verify
```

Each mesh is placed in the reference camera with its pose and compared by the Chamfer distance, as
a percentage of the bounding-box diagonal:

| Result | Chamfer | Meaning |
|---|---|---|
| `match` | ≤ 0.5 % | the same random draw (0.1 % is what we get on an RTX 3090, for all twelve meshes) |
| `ok` | ≤ 5 % | a different draw: complete, metric and placed correctly; another GPU model can give this |
| `FAIL` | > 5 % | wrong pose or scale, or a broken reconstruction |

Generation is not fully deterministic, so the meshes are never bit-identical.

## Notes
- **Corrected reference intrinsics.** The intrinsics that come with the HO3D and YCBInEOAT
  reference views do not match their images. `reference_intrinsics/<dataset>/<object>.txt` holds
  the corrected matrices; `run_anchor.py` uses them for these nine references. The meshes of the
  paper were built with them.
- The mesh is generated in the frame of the reference camera, and `<obj>_initial_pose.txt` is its
  pose there. `run.py` uses it as the reference pose without any alignment step.
- Mesh centering in `reference.py` (`center = (min + max) / 2`) follows FoundationPose, so poses
  are comparable with its convention.
- The query cloud is used as back-projected, without outlier removal.
