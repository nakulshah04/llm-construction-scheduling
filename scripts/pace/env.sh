#!/bin/bash
# Sourced by every PACE script for this project. Every cache lives on scratch (home is 30 GB and fills up).
# PROJ defaults to ~/scratch/projects/CS7650-Scheduling; export PROJ first to use another folder.
# Pass "noactivate" to skip the virtual environment.
export PROJ=${PROJ:-$HOME/scratch/projects/CS7650-Scheduling}
export DATA=$PROJ/data/raw/collected-input/07_test-train
export HF_HOME=$PROJ/.cache/huggingface
export XDG_CACHE_HOME=$PROJ/.cache
export PIP_CACHE_DIR=$PROJ/.cache/pip
export TORCH_HOME=$PROJ/.cache/torch
export TRITON_CACHE_DIR=$PROJ/.cache/triton
export TORCHINDUCTOR_CACHE_DIR=$PROJ/.cache/inductor
export CUDA_CACHE_PATH=$PROJ/.cache/nv
export MPLCONFIGDIR=$PROJ/.cache/matplotlib
export TOKENIZERS_PARALLELISM=false
export PYTHONDONTWRITEBYTECODE=1
export HF_HUB_DISABLE_TELEMETRY=1
module load python/3.11.9 >/dev/null 2>&1
if [[ "${1:-}" != "noactivate" && -f $PROJ/.venv/bin/activate ]]; then
  # shellcheck disable=SC1091
  source $PROJ/.venv/bin/activate
fi
cd $PROJ
