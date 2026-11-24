#!/bin/bash
# One config-b task on a GPU node. Exit codes: 0 done, 2 environment, 3 smoke test failed, other = runner error.
#   1. GPU, commit, clean tree and offline models (seconds)
#   2. smoke: 3 smallest TRAIN projects with the real model (skipped when the validation trial already exists);
#      at least one must complete with dependencies and retrieved evidence, or the task stops before validation
#   3. validation, seed 42, in sessions of min(10800 s, walltime left - 15 min) until nothing is pending,
#      a session makes no progress, the next session would reach no never-attempted project, or the
#      walltime runs out
set -uo pipefail
TASK=${1:?task 1..4}
CONFIGS=(b1_rag_bm25 b2_rag_fewshot b3_rag_both b4_rag_hybrid)
CFG=${CONFIGS[$((TASK - 1))]}
PROJ=${PROJ:-$HOME/scratch/projects/CS7650-Scheduling}
source $PROJ/pace-b/env.sh
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
cd $PROJ/repo
D=data/raw/collected-input/07_test-train
OUT=$PROJ/runs/b-gemma/$CFG-gemma-validation-s42
SMOKE=$PROJ/runs/b-gemma/smoke/$CFG-gemma-train-s42
say() { echo "[$(date +%H:%M:%S)] $*"; }

say "$CFG on $(hostname), job ${SLURM_ARRAY_JOB_ID:-none}_$TASK"
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader || true
python - <<'PY' || { echo "FATAL: GPU not usable" >&2; exit 2; }
import sys, torch
ok = torch.cuda.is_available()
name = torch.cuda.get_device_name(0) if ok else 'none'
print('torch', torch.__version__, 'cuda', torch.version.cuda, '| gpu', name)
if not ok or not any(g in name for g in ('A100', 'H100')):   # the Gemma engine's own rule
    sys.exit(1)
x = torch.ones(1024, 1024, device='cuda'); assert float((x @ x).sum()) == 1024 ** 3
PY
head=$(git rev-parse HEAD)
[ "$head" = "$(cat $PROJ/pace-b/COMMIT)" ] || { echo "FATAL: repo at $head, not the staged commit" >&2; exit 2; }
[ -z "$(git status --porcelain)" ] || { echo "FATAL: repo has local changes" >&2; exit 2; }
say "code at ${head:0:7}, clean"
python $PROJ/pace-b/models.py --verify > /dev/null || { echo "FATAL: models not complete in the offline cache" >&2; exit 2; }

# Ask for this array task by name: the task Slurm starts last is given the array's own job id, and
# `squeue -j <array id>` lists every task of the array, one line each (b4's first run stopped on that).
JOBSPEC=${SLURM_JOB_ID:-0}
[ -n "${SLURM_ARRAY_JOB_ID:-}" ] && JOBSPEC=${SLURM_ARRAY_JOB_ID}_${SLURM_ARRAY_TASK_ID}
seconds_left() {
  python - "$(squeue -h -j "$JOBSPEC" -o %L 2>/dev/null)" <<'PY'
import sys
text = sys.argv[1].strip()
if not text or text in ('INVALID', 'UNLIMITED', 'NOT_SET'):
    print(21600); sys.exit()
days, _, clock = text.rpartition('-')
parts = [int(p) for p in clock.split(':')]
while len(parts) < 3:
    parts.insert(0, 0)
print((int(days) if days else 0) * 86400 + parts[0] * 3600 + parts[1] * 60 + parts[2])
PY
}
field() { python -c "import json,sys; s=json.load(open(sys.argv[1])); print(s.get('$2'))" "$1/summary.json" 2>/dev/null || echo none; }
# The runner tries never-attempted projects first (smallest first) and retries failed ones after them; it stops at
# the first project whose time allowance (max_time + 300 s, from settings_for) no longer fits the session budget.
# Exit 0 when the next never-attempted project fits; exit 1 when none is left or it does not fit, because a session
# that only retries failures with the same seed mostly repeats them.
reaches_new() {
  python - "$OUT/trial.json" "$1" <<'PY'
import json, math, sys
state, budget = json.load(open(sys.argv[1])), int(sys.argv[2])
seen = {r['project_id'] for r in state['results']}
for p in state['plan']['projects']:                     # plan order: smallest first
    if p['project_id'] in seen:
        continue
    tokens = min(65536, 512 + 160 * p['activity_count'])
    need = min(10800, max(900, 60 + math.ceil(tokens / 6))) + 300
    print(f"  next never-attempted project {p['project_id']} needs {need}s of the {budget}s budget")
    sys.exit(0 if need <= budget else 1)
print("  every project has been attempted")
sys.exit(1)
PY
}

if [ ! -f $OUT/trial.json ]; then
  say "smoke: 3 smallest train projects"
  python -u -m src.experiments.run --config configs/experiments/$CFG.json --model gemma --data-root $D \
    --split train --limit 3 --seed 42 --output-dir $SMOKE --session-seconds 3600 || { echo "FATAL: smoke run crashed" >&2; exit 3; }
  python - $SMOKE <<'PY' || exit 3
import json, sys
rows = json.load(open(sys.argv[1] + '/project-results.json'))
good = [r for r in rows if r['status'] == 'completed' and (r.get('predicted_dependencies') or 0) > 0
        and (r.get('retrieved_count') or 0) > 0]
for r in rows:
    print(f"  smoke {r['project_id']}: {r['status']} edges {r.get('predicted_dependencies')} "
          f"retrieved {r.get('retrieved_count')} f1 {r.get('dependency_f1')} {r.get('error') or ''}")
if not good:
    print('SMOKE FAILED: no completed project with dependencies and evidence', file=sys.stderr)
    sys.exit(1)
print('SMOKE PASSED')
PY
fi

session=0
while :; do
  left=$(seconds_left) && [[ "$left" =~ ^[0-9]+$ ]] || { echo "FATAL: could not read the walltime left ($left)" >&2; exit 2; }
  budget=$(( left - 900 )); (( budget > 10800 )) && budget=10800
  pending=$(field $OUT pending); before=$(field $OUT attempted)
  [ "$pending" = 0 ] && { say "nothing pending"; break; }
  (( budget < 900 )) && { say "walltime too short for another session; resubmit to resume"; break; }
  if [ -f $OUT/trial.json ] && ! reaches_new $budget; then
    say "the next session would reach no never-attempted project; stopping (pending $pending)"; break
  fi
  session=$((session + 1))
  say "validation session $session, budget ${budget}s (walltime left ${left}s, pending $pending)"
  python -u -m src.experiments.run --config configs/experiments/$CFG.json --model gemma --data-root $D \
    --split validation --seed 42 --output-dir $OUT --session-seconds $budget; rc=$?
  [ $rc -eq 0 ] || { echo "FATAL: runner exited $rc" >&2; exit $rc; }
  [ "$(field $OUT attempted)" = "$before" ] && [ "$(field $OUT pending)" = "$pending" ] && { say "no progress this session"; break; }
done
cat $OUT/summary.json
say "done"
