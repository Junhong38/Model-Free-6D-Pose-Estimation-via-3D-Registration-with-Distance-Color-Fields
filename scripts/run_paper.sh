#!/bin/bash
# Run one configuration of run.py on the six benchmarks, once per seed.
#
#   scripts/run_paper.sh <out_dir> [run.py flags...]
#
#   scripts/run_paper.sh out/ours                      # the paper configuration (Tab. 1, "Ours")
#   scripts/run_paper.sh out/alpha010 --seq_alpha 0.1  # one ablation cell
#   SEEDS="0" DATASETS="lm" scripts/run_paper.sh out/quick --stride 10
#
# Environment (all optional):
#   SEEDS      seeds to run, default "0 1 2" (the paper averages three seeds)
#   DATASETS   default "ycbv ycbineoat ho3d lm nocs toyl"
#   MESH_ROOT  reference meshes, default reconstruction/reconstructed_meshes
#   CUDA_VISIBLE_DEVICES  the GPU to use; one job per GPU if you care about the time column
#
# Output: <out_dir>/s<seed>/<dataset>/sdf_colorfield/summary.csv (one row per query) and a log next
# to it. Aggregate with scripts/aggregate.py <out_dir>.
set -u
out=${1:?usage: scripts/run_paper.sh <out_dir> [run.py flags...]}; shift
cd "$(dirname "$0")/.."
SEEDS=${SEEDS:-"0 1 2"}
DATASETS=${DATASETS:-"ycbv ycbineoat ho3d lm nocs toyl"}
export SYM_MODE=${SYM_MODE:-hausdorff} ADI_FROM_BOP=${ADI_FROM_BOP:-0}      # the revised symmetry annotation
export POSE_DATA_ROOT=${POSE_DATA_ROOT:-./pose_data}
export CUBLAS_WORKSPACE_CONFIG=${CUBLAS_WORKSPACE_CONFIG:-:4096:8}
export PYTORCH_CUDA_ALLOC_CONF=${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}
for s in $SEEDS; do
  for ds in $DATASETS; do
    d="$out/s$s"; mkdir -p "$d"
    if [ -f "$d/$ds/sdf_colorfield/summary.csv" ]; then echo "[skip] $d/$ds (done)"; continue; fi
    echo "[run ] seed $s  $ds  -> $d/$ds"
    python run.py --dataset "$ds" --seed_offset "$s" --save_dir "$d" "$@" > "$d/$ds.log" 2>&1 \
      || echo "[FAIL] seed $s $ds -- see $d/$ds.log"
  done
done
python scripts/aggregate.py "$out"
