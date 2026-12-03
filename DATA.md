# Data that accompanies the code

The repository does not version the datasets, the reference meshes or the checkpoints.
They are in this folder:

**<https://drive.google.com/drive/folders/1JXFzoLguzOE343iyh3Fbyazl-Xd9syib?usp=sharing>**

Paths below are relative to the repository root.

| Archive | Size | Needed for | Unpack with |
|---|---|---|---|
| `1_reference_meshes_camfix1000_kfix.zip` | 6.5 GB | **our method** | `unzip 1_*.zip -d reconstruction/reconstructed_meshes/` |
| `2_pose_data.zip` | 22.6 GB | **our method** | `mkdir -p pose_data && unzip 2_*.zip -d pose_data/` |
| `5_dgedi_checkpoints.zip` | 1.1 GB | **our method** (or run `download_ckpts.py`) | `unzip 5_*.zip -d matching/feature_extractor/dGeDi/` |
| `6_reconstruction_checkpoints.zip` | 8.3 GB | rebuilding the reference meshes | `unzip 6_*.zip -d <ckpts>` (any folder; passed as `--ckpt_dir`) |
| `SHA256SUMS` | | checksums of the archives | `sha256sum -c --ignore-missing SHA256SUMS` |

Archives **1, 2 and 5** (30 GB) are what `python run.py --dataset all` needs; archive 6 is only
for rebuilding the reference meshes.

## Download

From the browser, or from the command line with [gdown](https://github.com/wkentaro/gdown):

```bash
pip install gdown
gdown --folder "https://drive.google.com/drive/folders/1JXFzoLguzOE343iyh3Fbyazl-Xd9syib" -O share_release
cd share_release && sha256sum -c --ignore-missing SHA256SUMS
```

Google Drive limits the traffic of large files; if `gdown` reports that the quota is exceeded,
download that file from the browser (or add the folder to your own Drive and copy it from there).

## After unpacking

```bash
python evaluation/check_mesh_root.py --mesh_root reconstruction/reconstructed_meshes   # every reference has a mesh
python run.py --dataset lm --stride 100                                               # 30 LINEMOD queries
```

## What is inside

**1 — reference meshes.** The reconstructions the paper uses (Affostruction trained with 3D
rotation augmentation), 4 079 references: YCB-V 55, YCBInEOAT 5, HO3D 4, LINEMOD 15, REAL275 2 000,
Toyota-Light 2 000. Layout `<dataset>/affordancergbd/<reference>/final_mesh_<obj>.glb` (`<reference>` is `<scene>/<obj>` on LINEMOD and YCB-V) with
`<obj>_initial_pose.txt`. The HO3D and YCBInEOAT references are the ones reconstructed with the
corrected reference intrinsics (the `kfix` of the file name).

**2 — pose_data.** The six benchmarks in the layout of [`data/DATASETS.md`](data/DATASETS.md),
reduced to what the loaders and the evaluator read: test images, masks, ground-truth poses, object
models, pair lists and the reference frames. Left out: LINEMOD `train` / `train_pbr`, YCB-V `test`
(the BOP subset `test_bop` is included), the YCBInEOAT `.bag` recordings and `depth_filled`.
The benchmarks keep the licences of their original releases.

**5 — dGeDi checkpoints.** `dGeDi_multi_scale.pth`, `dGeDi_single_scale.pth` from the dGeDi authors.

**6 — reconstruction checkpoints.** What `reconstruction/make_anchors.py` needs to rebuild the
reference meshes: the sparse-structure flow transformer trained with 3D rotation augmentation
(`ss_dit_scratch_resampled_camfix/step1000000.pt`) and its decoder (`ss_vae_rotaug_resampled/`),
the pretrained Affostruction model, the TRELLIS structured-latent models, DINOv2 ViT-L/14, and the
reference masks. The third-party weights keep their own licences. Not needed for the pose results:
archive 1 holds the meshes these checkpoints produce.
