#!/bin/bash
# Build the project virtual environment on the login node (run detached by run.sh --setup).
# Versions match the configuration (a) Colab runs (torch 2.14.1, transformers 5.22.2,
# accelerate 1.15.0, bitsandbytes 0.50.2, huggingface_hub 1.33.0, jinja2 3.1.6). The only
# difference is torch's CUDA build: cu126 here (PACE driver) instead of cu130 on Colab.
set -euo pipefail
source /home/hice1/kfatemifar3/scratch/projects/CS7650-Scheduling/pace/env.sh noactivate
mkdir -p "$PIP_CACHE_DIR"
echo "[$(date +%T)] python: $(command -v python3) $(python3 --version)"
if [[ ! -f $PROJ/.venv/bin/activate ]]; then
  python3 -m venv $PROJ/.venv
fi
source $PROJ/.venv/bin/activate
python -m pip install --upgrade pip
echo "[$(date +%T)] installing torch 2.14.1+cu126"
python -m pip install --index-url https://download.pytorch.org/whl/cu126 torch==2.14.1
echo "[$(date +%T)] installing pinned packages"
python -m pip install transformers==5.22.2 accelerate==1.15.0 bitsandbytes==0.50.2 \
  huggingface_hub==1.33.0 jinja2==3.1.6 numpy
python -m pip check
python -m pip freeze > $PROJ/pace/logs/pip-freeze.txt
python -c "import torch, transformers, accelerate, bitsandbytes, huggingface_hub; print('torch', torch.__version__, 'cuda', torch.version.cuda); print('transformers', transformers.__version__, 'accelerate', accelerate.__version__, 'bitsandbytes', bitsandbytes.__version__, 'hub', huggingface_hub.__version__)"
du -sh $PROJ/.venv $PIP_CACHE_DIR
echo "[$(date +%T)] SETUP_OK"
