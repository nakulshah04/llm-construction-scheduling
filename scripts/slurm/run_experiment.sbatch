#!/bin/bash
#SBATCH --job-name=exp
#SBATCH -p ice-gpu --gres=gpu:1 --constraint="H100|H200|A100-80GB"
#SBATCH --nodes=1 --ntasks-per-node=8
#SBATCH --time=6:30:00 --qos=coc-ice
#SBATCH --output=./logs/%x-%j.out

# Generic runner for any experiment config. Submit from the repo root, e.g.
#   mkdir -p logs
#   sbatch --job-name=b-gemma --export=ALL,CONFIG=b_rag,MODEL=gemma,SEED=42 scripts/slurm/run_experiment.sbatch
#   sbatch --array=1-3 --export=ALL,CONFIG=a_single,MODEL=gemma scripts/slurm/run_experiment.sbatch   # seeds 41+array id
# Output: runs/${CONFIG}-${MODEL}-${SPLIT}-s${SEED}. Never edit src/ while a run you intend to resume exists.
set -eo pipefail
cd "$SLURM_SUBMIT_DIR"
module load anaconda3
conda activate ~/scratch/envs/sched
export HF_HOME=$HOME/scratch/hf HF_HUB_OFFLINE=1
: "${CONFIG:?set CONFIG, e.g. a_single}" "${MODEL:?set MODEL: qwen|gemma|gpt-oss}"
SPLIT=${SPLIT:-validation}
SEED=${SEED:-$((41 + ${SLURM_ARRAY_TASK_ID:-1}))}
DATA=${DATA:-data/raw/collected-input/07_test-train}
OUT=runs/${CONFIG}-${MODEL}-${SPLIT}-s${SEED}
nvidia-smi --query-gpu=name,memory.total --format=csv
# each session is capped at 10800s; the second pass resumes whatever is left
for i in 1 2; do
  python -m src.experiments.run --config configs/experiments/${CONFIG}.json --model "$MODEL" \
    --data-root "$DATA" --split "$SPLIT" --seed "$SEED" --output-dir "$OUT" --session-seconds 10000 \
    || echo "session $i exited nonzero"
done
echo "OUTPUT_DIRECTORY=$OUT"
