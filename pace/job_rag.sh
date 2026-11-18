#!/bin/bash
# Configuration (b) work step. Runs inside a held allocation (srun from go.sh) or as a
# plain sbatch job once proven:  sbatch pace/job_rag.sh
#SBATCH --job-name=cs7650-rag
#SBATCH -p ice-gpu --gres=gpu:1 --qos=coc-ice
#SBATCH --constraint=H100|H200|A100-80GB
#SBATCH --cpus-per-task=8 --mem=64G --time=05:00:00
#SBATCH --signal=B:TERM@600
#SBATCH --output=/home/hice1/kfatemifar3/scratch/projects/CS7650-Scheduling/runs/logs/%x-%j.out
#
# 1. GPU and offline-model checks (seconds), 2. evidence built once and frozen, 3. the trial.
# The trial's first attempt is the preflight; it exits 3 if it produced no model output.
# The session budget is the job's remaining walltime minus 15 minutes, so no project starts
# that cannot finish; SIGTERM lets the project in flight finish and starts no new one.
set -uo pipefail
source /home/hice1/kfatemifar3/scratch/projects/CS7650-Scheduling/pace/env.sh
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
RUN_TAG=${RUN_TAG:-rag-gemma-v3-seed42}
OUT=$PROJ/runs/$RUN_TAG
say() { echo "[$(date +%H:%M:%S)] $*"; }

say "job ${SLURM_JOB_ID:-none} on $(hostname); output $OUT"
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader || true
say "importing torch (30-60 s on a cold file system is normal)"
python - <<'PY' || { echo "FATAL: GPU not usable; not burning the allocation" >&2; exit 2; }
import sys, torch
ok = torch.cuda.is_available()
name = torch.cuda.get_device_name(0) if ok else 'none'
print('torch', torch.__version__, 'cuda', torch.version.cuda, '| gpu', name)
if not ok or not any(g in name for g in ('A100', 'H100', 'H200')):
    sys.exit(1)
x = torch.ones(1024, 1024, device='cuda'); assert float((x @ x).sum()) == 1024 ** 3
PY
python pace/models.py --verify || { echo "FATAL: models not complete in the offline cache" >&2; exit 2; }

say "step 1: evidence (built once, then frozen)"
python -u -m src.generation.rag_validation_trial --data-root "$DATA" --output-dir "$OUT" --build-evidence --device cuda \
  || { echo "FATAL: evidence build failed" >&2; exit 4; }

left=$(squeue -h -j "${SLURM_JOB_ID:-0}" -o %L 2>/dev/null || true)
session=$(python - "$left" <<'PY'
import sys
text = sys.argv[1].strip()
if not text or text in ('INVALID', 'UNLIMITED', 'NOT_SET'):
    print(21600); sys.exit()
days, _, clock = text.rpartition('-')
parts = [int(p) for p in clock.split(':')]
while len(parts) < 3:
    parts.insert(0, 0)
seconds = (int(days) if days else 0) * 86400 + parts[0] * 3600 + parts[1] * 60 + parts[2]
print(max(900, min(57600, seconds - 900)))
PY
)
say "step 2: trial, session budget ${session}s (walltime left: ${left:-unknown})"
python -u -m src.generation.rag_validation_trial --data-root "$DATA" --output-dir "$OUT" --session-seconds "$session" &
child=$!
trap 'say "SIGTERM: passing it to the trial"; kill -TERM $child 2>/dev/null' TERM
wait $child; rc=$?
while kill -0 $child 2>/dev/null; do wait $child; rc=$?; done
say "trial exited with $rc"
cat "$OUT/summary.json" 2>/dev/null || true
exit $rc
