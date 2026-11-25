#!/usr/bin/env bash
# Config b (b1_rag_bm25, b2_rag_fewshot, b3_rag_both, b4_rag_hybrid) through the shared runner on PACE-ICE, driven
# from Git Bash anywhere in this repo. The code on PACE is a git clone made from a bundle of the committed branch,
# so every trial records its commit; nothing on PACE talks to GitHub. PACE_HOST (default login-ice.pace.gatech.edu,
# user from ~/.ssh/config) and PACE_PROJ (default ~/scratch/projects/CS7650-Scheduling on PACE) override the target.
#   bash scripts/pace/run.sh --stage          bundle the current branch, clone or update $PROJ/repo at that commit
#   bash scripts/pace/run.sh --data DIR       copy the 07_test-train split package in DIR to PACE
#   bash scripts/pace/run.sh --setup          build $PROJ/.venv on the login node (detached; runs/logs/setup.log)
#   bash scripts/pace/run.sh --models WHICH   download small (BGE) or gemma weights on the login node (detached)
#   bash scripts/pace/run.sh --check          login-node check: commit, clean tree, packages, models, corpus, tests
#   bash scripts/pace/run.sh --drycheck       CPU job: b1..b4 on validation with the fake model and real retrievers
#   bash scripts/pace/run.sh --submit [TASKS] GPU array tasks (default 1-4, b1..b4; e.g. 4 for b4 only)
#   bash scripts/pace/run.sh --status         queue, per-task state, per-config summary
#   bash scripts/pace/run.sh --log [TASK] [N] tail of the newest log (TASK 1..4, or 'dry')
#   bash scripts/pace/run.sh --retry TASK     rerun a held task after a fix (stage first)
#   bash scripts/pace/run.sh --release TASK   give a held task's node back
#   bash scripts/pace/run.sh --fetch          copy runs/b-gemma and the logs to runs/pace/ here (git-ignored)
set -euo pipefail
case "${1:-}" in
--stage|--data|--setup|--models|--check|--drycheck|--submit|--status|--log|--retry|--release|--fetch) ;;
*) sed -n '2,17p' "$0"; exit 1 ;;
esac
HOST=${PACE_HOST:-login-ice.pace.gatech.edu}
HERE=$(cd "$(dirname "$0")" && pwd)
REPO=$(git -C "$HERE" rev-parse --show-toplevel)
SSH_OPTS=(-o BatchMode=yes -o ConnectTimeout=20 -o ServerAliveInterval=30)
PROJ=${PACE_PROJ:-$(ssh "${SSH_OPTS[@]}" "$HOST" 'echo $HOME')/scratch/projects/CS7650-Scheduling}
rsh() { ssh "${SSH_OPTS[@]}" "$HOST" "export PROJ=$PROJ; $*"; }
QUEUED="squeue -h -u \$USER -n cs7650-b | grep -q ."

case "$1" in
--stage)
  [ -z "$(git -C "$REPO" status --porcelain)" ] || { echo "commit first: $REPO has uncommitted changes"; exit 1; }
  branch=$(git -C "$REPO" rev-parse --abbrev-ref HEAD)
  [ "$branch" != HEAD ] || { echo "check out a branch first"; exit 1; }
  commit=$(git -C "$REPO" rev-parse HEAD)
  rsh "if $QUEUED; then echo 'a cs7650-b job is queued or running; stage after it ends'; exit 1; fi"
  tmp=$(mktemp -d); trap 'rm -rf "$tmp"' EXIT
  mkdir "$tmp/pace-b"
  git -C "$REPO" bundle create "$tmp/pace-b/b.bundle" "refs/heads/$branch" 2>/dev/null
  cp "$HERE"/*.sh "$HERE"/*.sbatch "$HERE"/*.py "$tmp/pace-b/"
  sed -i 's/\r$//' "$tmp/pace-b/"*.sh "$tmp/pace-b/"*.sbatch "$tmp/pace-b/"*.py
  echo "$commit" > "$tmp/pace-b/COMMIT"
  echo "$branch" > "$tmp/pace-b/BRANCH"
  echo "staging $branch at ${commit:0:7}"
  ( cd "$tmp" && tar -czf - pace-b ) | rsh "mkdir -p $PROJ/runs/logs $PROJ/runs/flags && rm -rf $PROJ/pace-b && tar -xzf - -C $PROJ && bash $PROJ/pace-b/sync_repo.sh"
  ;;
--data)
  dir=${2:?path to the 07_test-train split package}
  [ -f "$dir/splits.json" ] || { echo "$dir has no splits.json"; exit 1; }
  ( cd "$dir" && tar -czf - . ) | rsh "mkdir -p $PROJ/data/raw/collected-input/07_test-train && tar -xzf - -C $PROJ/data/raw/collected-input/07_test-train && echo 'split package copied'"
  ;;
--setup)
  rsh "mkdir -p $PROJ/runs/logs && nohup setsid bash $PROJ/pace-b/setup_env.sh > $PROJ/runs/logs/setup.log 2>&1 < /dev/null & echo started"
  ;;
--models)
  which=${2:?small or gemma}
  rsh "source $PROJ/pace-b/env.sh && nohup setsid python -u $PROJ/pace-b/models.py --download --only $which > $PROJ/runs/logs/models-$which.log 2>&1 < /dev/null & echo started"
  ;;
--check)
  rsh "bash $PROJ/pace-b/check.sh"
  ;;
--drycheck)
  rsh "sbatch --parsable --output=$PROJ/runs/logs/%x-%j.out $PROJ/pace-b/dry.sbatch"
  ;;
--submit)
  rsh "if $QUEUED; then echo 'a cs7650-b job already exists; not submitting twice'; squeue -u \$USER -n cs7650-b; exit 1; fi; \
       sbatch --parsable --output=$PROJ/runs/logs/%x-%A_%a.out ${2:+--array=$2} $PROJ/pace-b/job.sbatch"
  ;;
--status)
  rsh "squeue -u \$USER -o '%.14i %.12j %.8T %.10M %.10L %.22R'; \
       for f in $PROJ/runs/flags/state-*; do [ -f \"\$f\" ] && echo \"\$(basename \$f): \$(cat \$f)\"; done; \
       for d in $PROJ/runs/b-gemma/b*-gemma-validation-s42; do [ -f \$d/summary.json ] && python3 -c \"import json,sys; s=json.load(open(sys.argv[1])); print(s['config'], 'completed', s['completed'], 'failed', s['failed_or_interrupted'], 'pending', s['pending'], 'empty', s['empty_predictions'], 'microF1', s['successful_only']['micro_dependency_f1'])\" \$d/summary.json; done; true"
  ;;
--log)
  which=${2:-1}; n=${3:-40}
  if [ "$which" = dry ]; then pat="cs7650-bdry-*.out"; else pat="cs7650-b-*_${which}.out"; fi
  rsh "f=\$(ls -t $PROJ/runs/logs/$pat 2>/dev/null | head -1); [ -n \"\$f\" ] && { echo \"== \$f\"; tail -n $n \"\$f\"; } || echo 'no log yet'"
  ;;
--retry)
  rsh "touch $PROJ/runs/flags/RETRY-${2:?task 1..4} && echo 'retry requested for task $2'"
  ;;
--release)
  rsh "touch $PROJ/runs/flags/RELEASE-${2:?task 1..4} && echo 'release requested for task $2'"
  ;;
--fetch)
  mkdir -p "$REPO/runs/pace"
  rsh "cd $PROJ/runs && tar -czf - b-gemma logs" | tar -xzf - -C "$REPO/runs/pace"
  echo "copied to $REPO/runs/pace/b-gemma"
  ;;
esac
