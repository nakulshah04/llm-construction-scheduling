#!/bin/bash
# Config b on validation, one array task per config (1 b1_rag_bm25, 2 b2_rag_fewshot, 3 b3_rag_both, 4 b4_rag_hybrid).
# GPU: whichever of H100 or A100-80GB frees first (work.sh refuses anything else). No H200: the team's Gemma
# engine (src/generation/live_gemma.py) refuses any GPU that is not an A100 or H100.
# 6 h: the largest project needs a fresh 3-hour session (as in the team's run_experiment.sbatch), so each task
# can run two sessions. A held allocation, as a batch job:
#   success            -> exits at once, node released
#   failure            -> keeps the node up to HOLD_GRACE_MIN minutes waiting for a fix:
#                         runs/flags/RETRY-<task> reruns on the same node, runs/flags/RELEASE-<task> gives it back
#   walltime (SIGTERM) -> the project in flight is killed with the job; resubmitting resumes
#SBATCH --job-name=cs7650-b
#SBATCH -p ice-gpu --gres=gpu:1 --qos=coc-ice
#SBATCH --constraint=H100|A100-80GB
#SBATCH --cpus-per-task=8 --mem=64G --time=06:00:00
#SBATCH --signal=B:TERM@600
#SBATCH --array=1-4
# run.sh --submit adds --output=$PROJ/runs/logs/%x-%A_%a.out (an #SBATCH line cannot read $PROJ).
set -uo pipefail
PROJ=${PROJ:-$HOME/scratch/projects/CS7650-Scheduling}
TASK=${SLURM_ARRAY_TASK_ID:?array task}
GRACE=${HOLD_GRACE_MIN:-30}
FLAGS=$PROJ/runs/flags
STATE=$FLAGS/state-$TASK
mkdir -p $FLAGS
say() { echo "[$(date +%H:%M:%S)] $*"; echo "$(date '+%m-%d %H:%M') job ${SLURM_ARRAY_JOB_ID}_$TASK: $*" > "$STATE"; }
child=""; stopping=0
trap 'stopping=1; say "SIGTERM from Slurm"; [[ -n "$child" ]] && kill -TERM "$child" 2>/dev/null' TERM

attempt=0
while true; do
  attempt=$((attempt + 1))
  rm -f $FLAGS/RETRY-$TASK $FLAGS/RELEASE-$TASK
  say "attempt $attempt running"
  bash $PROJ/pace-b/work.sh "$TASK" &
  child=$!
  wait $child; rc=$?
  while kill -0 $child 2>/dev/null; do wait $child; rc=$?; done
  child=""
  if [[ $rc -eq 0 ]]; then say "attempt $attempt finished cleanly; releasing the node"; exit 0; fi
  if [[ $stopping -eq 1 ]]; then say "stopped at walltime (rc $rc); resubmit to resume"; exit 0; fi
  deadline=$(( $(date +%s) + GRACE * 60 ))
  say "attempt $attempt failed (rc $rc); holding the node until $(date -d @$deadline +%H:%M) for RETRY-$TASK or RELEASE-$TASK"
  while (( $(date +%s) < deadline )); do
    [[ -f $FLAGS/RETRY-$TASK ]] && break
    [[ -f $FLAGS/RELEASE-$TASK ]] && { say "RELEASE requested"; exit "$rc"; }
    sleep 20 &
    wait $!
    [[ $stopping -eq 1 ]] && exit "$rc"
  done
  [[ -f $FLAGS/RETRY-$TASK ]] || { say "no fix within ${GRACE} min; releasing the node"; exit "$rc"; }
done
