<h1 align="center">Model-Free 6D Pose Estimation via 3D Registration<br>with Distance-Color Fields</h1>

<p align="center">
  <img alt="Python 3.9" src="https://img.shields.io/badge/python-3.9-3776AB?logo=python&logoColor=white">
  <img alt="PyTorch 2.4" src="https://img.shields.io/badge/PyTorch-2.4-EE4C2C?logo=pytorch&logoColor=white">
  <img alt="CUDA 12.1" src="https://img.shields.io/badge/CUDA-12.1-76B900?logo=nvidia&logoColor=white">
  <img alt="six benchmarks" src="https://img.shields.io/badge/benchmarks-6-4c8eda">
  <a href="LICENSE"><img alt="License: MIT" src="https://img.shields.io/badge/license-MIT-green"></a>
</p>

<p align="center">
  <a href="#setup"><b>Setup</b></a> ·
  <a href="#quick-check"><b>Quick check</b></a> ·
  <a href="#reproduce-the-paper"><b>Reproduce</b></a> ·
  <a href="DATA.md"><b>Data</b></a>
</p>

<p align="center">
  <img src="assets/teaser.jpg" width="62%" alt="Reference view, our estimate and the ground truth for a hand-held object in a new scene, a heavily occluded object and a pair with low overlap">
</p>

Official code of **DCF-SAC**. Given **one RGB-D reference view** of an unseen object and an RGB-D
query view, the method estimates the 6D pose of the object in the query, without a CAD model and
without training on the object. The reference is reconstructed into a complete textured mesh, so
the pose can be estimated even when the query shows a side of the object the reference does not.

## Method

<p align="center">
  <img src="assets/pipeline.png" width="92%" alt="Pipeline: generative reconstruction, correspondence extraction, distance-color field construction, sample consensus over hypotheses">
</p>

1. **Generative reconstruction** turns the reference view into a textured mesh.
2. **Correspondence extraction** matches dGeDi descriptors of the mesh and of the query.
3. **Distance-color fields** store, on one 64³ lattice around the mesh, the distance to the
   surface, its direction and the surface color.
4. **DCF-SAC** draws 20 000 hypotheses from congruent triples of correspondences, evaluates each
   by a truncated distance + color cost read from the fields, refines the promising ones by
   DCF-based ICP under early stopping, and returns the pose with the lowest cost.

## Results

BOP AR on six benchmarks, one reference view per object, and the time per query on LINEMOD with
an RTX 3090 (mean of three seeds):

| YCB-V | YCBInEOAT | HO3D | LINEMOD | REAL275 | Toyota-Light | Mean | Time (ms) |
|--:|--:|--:|--:|--:|--:|--:|--:|
| 84.2 | 75.3 | 72.8 | 76.7 | 78.5 | 73.7 | 76.9 | 324 |

<p align="center">
  <img src="assets/qualitative.jpg" width="100%" alt="Qualitative comparison with Oryon, One2Any, Any6D and CoordAR">
</p>

`python run.py --dataset all` with **no further flags runs the configuration of the paper** on the
six benchmarks and prints the BOP AR.

> **Start here:** [Setup](#setup) → [Quick check](#quick-check) → [Reproduce the paper](#reproduce-the-paper).

## Repository layout

| Path | What it holds |
|---|---|
| [`run.py`](run.py) | **the runner**: dataset loop, the four stages, BOP AR and wall time |
| [`reconstruction/`](reconstruction/) | reference mesh loading, query back-projection; the generative reconstruction (`make_anchors.py`, `affostruction/`) |
| [`matching/`](matching/) | dGeDi descriptors and correspondences |
| [`field_construction/`](field_construction/) | distance-color fields and their read-out |
| [`FASTSAC/`](FASTSAC/) | **DCF-SAC** (hypotheses, cost, early stopping, ICP, selection). The folder keeps its working name |
| [`evaluation/`](evaluation/) | evaluator (BOP AR, ADD / ADD-S) and the symmetry annotation |
| [`data/`](data/) | dataset loaders, [`DATASETS.md`](data/DATASETS.md) (layout), [`ANNOTATIONS.md`](data/ANNOTATIONS.md) (symmetry annotation) |
| [`scripts/`](scripts/) | `run_paper.sh` (six benchmarks × seeds), `aggregate.py` (AR per benchmark, mean and std over seeds) |
| [`DATA.md`](DATA.md) | download link of the datasets, reference meshes and checkpoints, and where to unpack them |

Names in the paper and in the code:

| Paper | Code |
|---|---|
| DCF-SAC | package `FASTSAC/` (`FASTSAC/dcf_sac.py`); output folder `sdf_colorfield/` |
| distance-color fields Ω_d, Ω_c, direction field | `field_construction/surface_field.py` (`build_surface_field`, `build_gradient_field`) |
| cost J = J_d + α J_c, θ_d, θ_c, α | `FASTSAC/cost.py`; `--trunc_b` (θ_d, in m), `--trunc_c` (θ_c), `--seq_alpha` (α) |
| early-stopping margin τ, ICP iterations L | `--seq_tau`, `--refine_iters`; DCF-based ICP in `FASTSAC/icp.py` |
| number of hypotheses N, tolerance ε_c | `--proc n_hyp=… n_triples=…`, `--proc tol=…` |
| descriptor points m, n_Φ | `--n_mesh_pts` + `--proc dgedi_mesh_n_pts=…`, `--proc dgedi_cam_n_pts=…` |
| lattice resolution R | `--sdf_res` |
| REAL275, Toyota-Light, LINEMOD | dataset names `nocs`, `toyl`, `lm` |
| reference (view, pose) | "anchor" throughout the code |

## Setup

**1. Environment.** Python 3.9, PyTorch 2.4.1 (CUDA 12.1), one GPU with 24 GB (the paper uses an
RTX 3090), gcc/g++ and a CUDA toolkit:

```bash
conda create -n dcfsac python=3.9 -y && conda activate dcfsac
pip install torch==2.4.1 torchvision==0.19.1 --index-url https://download.pytorch.org/whl/cu121
pip install -r requirements.txt
pip install torch-scatter==2.1.2 -f https://data.pyg.org/whl/torch-2.4.1+cu121.html
pip install --no-build-isolation git+https://github.com/NVlabs/nvdiffrast.git@v0.4.0
```

nvdiffrast compiles a CUDA extension against the installed PyTorch, hence `--no-build-isolation`;
it needs gcc/g++ and a CUDA toolkit.

`requirements.txt` lists the versions the paper was run with.

**2. Data.** The datasets, the reference meshes and the checkpoints are not versioned. They are
in a shared folder; [`DATA.md`](DATA.md) lists the archives and where each one is unpacked:
<https://drive.google.com/drive/folders/1JXFzoLguzOE343iyh3Fbyazl-Xd9syib?usp=sharing>

Archives 1, 2 and 5 (30 GB) are enough for our method. Steps 3–5 describe what they provide.

**3. Descriptor checkpoints** (archive 5, or download the 1.1 GB from the dGeDi authors):

```bash
python matching/feature_extractor/dGeDi/download_ckpts.py
```

**4. Datasets** (archive 2). The loaders read `./pose_data/<dataset>/` (or `POSE_DATA_ROOT=<dir>`), with
`<dataset>` in `ycbv ycbineoat ho3d lm nocs toyl`. The expected layout of each, including the
reference (anchor) frames and the pair lists, is in [`data/DATASETS.md`](data/DATASETS.md).
The prepared `pose_data` tree is not part of the repository; unpack archive 2 or build it
from the public datasets as described there.

**5. Reference meshes** (archive 1). The reconstructions of the paper are not versioned (6.5 GB archive, 6.9 GB unpacked). Unpack them
into [`reconstruction/reconstructed_meshes/`](reconstruction/reconstructed_meshes/) (or point
`MESH_ROOT` / `--mesh_root` at them); the layout is described in the README of that folder.
The paper uses Affostruction trained with 3D rotation augmentation; the archive holds its
4 079 reference meshes.

## Quick check

```bash
python run.py --help                              # lists the options
python run.py --dataset lm --stride 100           # 30 LINEMOD queries, a few minutes on one GPU
```

The second command prints the `[walltime]` line and ends with one line
`sdf_colorfield  <AR (%)>  <n>  <time ms>` (the time of the estimator alone). It writes
`results/lm/sdf_colorfield/summary.csv` (one row per query: R/T error, ADD, ADD-S, MSSD, MSPD, VSD,
AR), `summary.md`, `poses.npz` and `results/lm/timing_ar.csv` (estimator time, not the wall time).

## Reproduce the paper

```bash
scripts/run_paper.sh out/ours            # six benchmarks × seeds 0,1,2  (about 7 GPU-hours)
python scripts/aggregate.py out/ours     # per-benchmark AR, mean, std over seeds
```

or, by hand, one benchmark and one seed:

```bash
python run.py --dataset ycbv --seed_offset 0 --save_dir out/ours/s0
```

(`scripts/run_paper.sh` also sets `CUBLAS_WORKSPACE_CONFIG=:4096:8` and
`PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True`.)

Things to know before comparing numbers:

- **Seeds.** The triples and the sampled points are random; the paper reports the mean of seeds
  0, 1, 2. The standard deviation of the mean AR over seeds is 0.06 (at most 0.39 on one benchmark).
  A single run is not bit-reproducible even with a fixed seed.
- **Symmetry annotation.** The evaluator uses the revised annotation of the paper by default
  (`SYM_MODE=hausdorff`). `SYM_MODE=bop` scores with the original annotation.
- **Full split.** `--stride 1` is the default: 13 861 queries in total
  (4 107 / 746 / 2 008 / 3 000 / 2 000 / 2 000), after the 21 queries with an unusable annotation
  are skipped (`data/datasets/bad_indices.py`).
- **Time.** The reported time is the `[walltime]` line that `run.py` prints for LINEMOD: the wall
  time of a query frame in the evaluation loop, including frame loading and metric computation,
  excluding model loading and one warm-up frame. Run one job alone on the GPU to measure it.
- **Reconstruction is not run by `run.py`.** It reads the meshes. To rebuild them with the generator
  of the paper, see [`reconstruction/README.md`](reconstruction/README.md) (own environment,
  checkpoints in archive 6, about 30 GPU-hours).

The ablations of the paper are flags of `run.py`; `python run.py --help` lists them.

## Running one stage

Each stage folder has a `README.md` and a small `main.py`:

```bash
python -m reconstruction.main     --mesh <mesh.glb>
python -m matching.main           --mesh <mesh.glb>
python -m field_construction.main --mesh <mesh.glb>
python -m FASTSAC.main            --mesh <mesh.glb> --query_npz <frame.npz>
```

## Troubleshooting

- `FileNotFoundError … final_mesh_….glb`: the mesh root is empty or has another layout; see
  [`reconstruction/reconstructed_meshes/README.md`](reconstruction/reconstructed_meshes/README.md).
- `pose_data/...` not found: set `POSE_DATA_ROOT` or link the dataset tree to `./pose_data`.
- EGL / OpenGL errors on a headless server (VSD renderer): `export PYOPENGL_PLATFORM=egl`; on some
  machines also `__EGL_VENDOR_LIBRARY_FILENAMES=<path to 10_nvidia.json>`.
- CUDA out of memory on the larger ablations (`--sdf_kind adf`, `--sdf_res 128`, N = 40 000): run
  the benchmark in ranges with `--s <start> --e <end>`.
- Warp compiles its kernels on the first run; the first query is excluded from the timing.

## Acknowledgements

This code builds on [dGeDi](https://github.com/tev-fbk/dGeDi) (descriptors),
[Affostruction](https://arxiv.org/abs/2601.09211) (generative reconstruction),
[NVIDIA Warp](https://github.com/NVIDIA/warp) (field construction), and the evaluation code of
the [BOP toolkit](https://github.com/thodan/bop_toolkit) as adapted by
[Oryon](https://github.com/jcorsetti/oryon). We thank the authors for releasing their work.

## License

The code written for this project is released under the [MIT License](LICENSE). Third-party
components keep their own licenses ([`THIRD_PARTY_NOTICES.md`](THIRD_PARTY_NOTICES.md)); the
descriptor network (dGeDi) is non-commercial, so the full pipeline is for non-commercial research.

## Citation

The BibTeX entry will be added here when the paper is published.
