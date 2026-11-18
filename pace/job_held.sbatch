#!/bin/bash
# Held GPU allocation for configuration (b), as a batch job (no login-node process to be reaped).
# GPU: whichever of H100, H200 or A100-80GB frees first (the constraint keeps it off V100/A40/L40S;
# job_rag.sh refuses anything else). 5 h: the (a) Gemma pass took 3.2 GPU-hours on an A100; a
# session cut short resumes on resubmission.
#   success            -> exits at once, node released
#   failure            -> keeps the node up to HOLD_GRACE_MIN minutes waiting for a fix:
#                         touch $PROJ/pace/RETRY to rerun on the same node, $PROJ/pace/RELEASE to give it back
#   walltime (SIGTERM) -> the project in flight finishes, nothing new starts; resubmit to resume
#SBATCH --job-name=cs7650-rag
#SBATCH -p ice-gpu --gres=gpu:1 --qos=coc-ice
#SBATCH --constraint=H100|H200|A100-80GB
#SBATCH --cpus-per-task=8 --mem=64G --time=05:00:00
#SBATCH --signal=B:TERM@600
#SBATCH --output=/home/hice1/kfatemifar3/scratch/projects/CS7650-Scheduling/runs/logs/%x-%j.out
set -uo pipefail
PROJ=/home/hice1/kfatemifar3/scratch/projects/CS7650-Scheduling
GRACE=${HOLD_GRACE_MIN:-45}
STATE=$PROJ/runs/logs/held-${SLURM_JOB_ID}.state
say() { echo "[$(date +%H:%M:%S)] $*"; echo "$(date +%H:%M:%S) $*" > "$STATE"; }
child=""; stopping=0
trap 'stopping=1; say "SIGTERM from Slurm"; [[ -n "$child" ]] && kill -TERM "$child" 2>/dev/null' TERM

attempt=0
while true; do
  attempt=$((attempt + 1))
  rm -f $PROJ/pace/RETRY $PROJ/pace/RELEASE
  say "attempt $attempt running"
  bash $PROJ/pace/job_rag.sh &
  child=$!
  wait $child; rc=$?
  while kill -0 $child 2>/dev/null; do wait $child; rc=$?; done
  child=""
  if [[ $rc -eq 0 ]]; then say "attempt $attempt finished cleanly; releasing the node"; exit 0; fi
  if [[ $stopping -eq 1 ]]; then say "stopped at walltime (rc $rc); resubmit to resume"; exit 0; fi
  deadline=$(( $(date +%s) + GRACE * 60 ))
  say "attempt $attempt failed (rc $rc); holding the node until $(date -d @$deadline +%H:%M) for RETRY or RELEASE"
  while (( $(date +%s) < deadline )); do
    [[ -f $PROJ/pace/RETRY ]] && break
    [[ -f $PROJ/pace/RELEASE ]] && { say "RELEASE requested"; exit "$rc"; }
    sleep 20 &
    wait $!
    [[ $stopping -eq 1 ]] && exit "$rc"
  done
  [[ -f $PROJ/pace/RETRY ]] || { say "no fix within ${GRACE} min; releasing the node"; exit "$rc"; }
done
