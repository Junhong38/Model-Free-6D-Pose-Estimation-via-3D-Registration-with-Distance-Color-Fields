#!/bin/bash
# Create the conda environment of the generative reconstruction (python 3.10, torch 2.4.0 + CUDA 12.1).
# requirements.txt holds the versions of the environment the paper's meshes were built with.
#
#   CUDA_HOME=<cuda toolkit> bash reconstruction/env/install.sh [env_name]
#
# Needs gcc/g++ and a CUDA toolkit, for the compiled packages below.
set -e
: "${CUDA_HOME:?set CUDA_HOME to a CUDA toolkit, e.g. /usr/local/cuda-12.4}"
ENV=${1:-amodal3r}
HERE=$(cd "$(dirname "$0")" && pwd)

source "$(conda info --base)/etc/profile.d/conda.sh"
conda create -y -n "$ENV" python=3.10 git
conda activate "$ENV"

pip install torch==2.4.0 torchvision==0.19.0 --index-url https://download.pytorch.org/whl/cu121
pip install --no-deps -r "$HERE/requirements.txt"
# built against the installed torch, hence no build isolation; no cache because its setup.py
# renames the wheel into the pip cache, which fails when /tmp and ~/.cache are on different disks
pip install --no-deps --no-build-isolation --no-cache-dir flash_attn==2.8.3
pip install --no-deps kaolin==0.18.0 -f https://nvidia-kaolin.s3.us-east-2.amazonaws.com/torch-2.4.0_cu121.html
pip install --no-deps torch-scatter==2.1.2 -f https://data.pyg.org/whl/torch-2.4.0+cu121.html
pip install --no-deps git+https://github.com/EasternJournalist/utils3d.git@9a4eb15e4021b67b12c460c7057d642626897ec8
pip install --no-deps git+https://github.com/NVlabs/nvdiffrast.git@v0.3.3

SRC=$(mktemp -d)
git clone -q https://github.com/autonomousvision/mip-splatting.git "$SRC/mip-splatting"
git -C "$SRC/mip-splatting" checkout -q dda02ab5ecf45d6edb8c540d9bb65c7e451345a9
git -C "$SRC/mip-splatting" submodule update --init --recursive submodules/diff-gaussian-rasterization
pip install --no-deps --no-build-isolation "$SRC/mip-splatting/submodules/diff-gaussian-rasterization"

python -c "import torch, flash_attn, kaolin, nvdiffrast, spconv, torch_scatter, utils3d, diff_gaussian_rasterization; print('env ok, torch', torch.__version__)"
