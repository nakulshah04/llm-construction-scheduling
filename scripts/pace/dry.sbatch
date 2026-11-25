#!/bin/bash
# CPU dry run: b1..b4 on all 23 validation projects with the fake model but the REAL retrievers (b4 runs the BGE
# models on CPU), then audit.py counts every prompt with the Gemma tokenizer (the engine refuses > 12,000 tokens)
# and lists which projects retrieved a near-identical train twin. Output: runs/b-dry-<jobid>/.
#SBATCH --job-name=cs7650-bdry
#SBATCH -p ice-cpu --qos=coc-ice
#SBATCH --cpus-per-task=8 --mem=32G --time=01:30:00
# run.sh --drycheck adds --output=$PROJ/runs/logs/%x-%j.out (an #SBATCH line cannot read $PROJ).
set -uo pipefail
PROJ=${PROJ:-$HOME/scratch/projects/CS7650-Scheduling}
source $PROJ/pace-b/env.sh
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 OMP_NUM_THREADS=8
cd $PROJ/repo
OUT=$PROJ/runs/b-dry-$SLURM_JOB_ID
echo "repo $(git rev-parse --short HEAD), dirty: $(git status --porcelain | wc -l) files"
rc=0
for cfg in b1_rag_bm25 b2_rag_fewshot b3_rag_both b4_rag_hybrid; do
  start=$(date +%s)
  python -u -m src.experiments.run --config configs/experiments/$cfg.json --model fake \
    --data-root data/raw/collected-input/07_test-train --split validation --seed 42 --output-dir $OUT/$cfg > $OUT.$cfg.log 2>&1 \
    || { echo "FAIL $cfg (see $OUT.$cfg.log)"; tail -5 $OUT.$cfg.log; rc=1; continue; }
  echo "ran $cfg in $(( $(date +%s) - start )) s"
done
python -u $PROJ/pace-b/audit.py $OUT || rc=1
[[ $rc -eq 0 ]] && echo "DRYCHECK_PASSED" || echo "DRYCHECK_FAILED"
exit $rc
