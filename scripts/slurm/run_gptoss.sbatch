#!/bin/bash
#SBATCH --job-name=gptoss-val
#SBATCH -p ice-gpu --gres=gpu:h100:1
#SBATCH --nodes=1 --ntasks-per-node=8
#SBATCH --time=6:30:00 --qos=coc-ice
#SBATCH --output=./logs/%x-%j.out

# submit from the repo root: mkdir -p logs && sbatch scripts/slurm/run_gptoss.sbatch
# resubmitting resumes: finished projects are skipped.
set -eo pipefail
cd "$SLURM_SUBMIT_DIR"
module load anaconda3
conda activate ~/scratch/envs/sched
export HF_HOME=$HOME/scratch/hf HF_HUB_OFFLINE=1
DATA=${DATA:-data/raw/collected-input/07_test-train}
nvidia-smi --query-gpu=name,memory.total --format=csv

# each session is capped at 10800s by the trial scripts; a second pass resumes the remaining projects
for i in 1 2; do
  python -m src.generation.gpt_oss_v4_validation_trial --data-root "$DATA" --output-dir runs/gpt-oss-v4 --session-seconds 10000 || echo "session $i exited nonzero"
done
