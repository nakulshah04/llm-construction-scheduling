#!/usr/bin/env bash
# Configuration (b) on PACE-ICE, driven from Git Bash in the 0_Github-RAG folder:
#   bash pace/run.sh --stage        code + split package to PACE, with a SHA-256 manifest
#   bash pace/run.sh --setup        build .venv on the login node (detached; log pace/logs/setup.log)
#   bash pace/run.sh --models WHICH download models on the login node: small | gemma (detached)
#   bash pace/run.sh --check        triple check on the login node (files, environment, models, tests)
#   bash pace/run.sh --drycheck     end-to-end dry run, fake model, all 23 projects, as a short CPU job
#   bash pace/run.sh --submit       held H100 job (refuses a second copy)
#   bash pace/run.sh --status       queue, held-job state, trial summary
#   bash pace/run.sh --log          tail of the newest work log
#   bash pace/run.sh --retry        rerun on the held node after a fix (stage first)
#   bash pace/run.sh --release      give the held node back
#   bash pace/run.sh --fetch        copy runs/<tag> back next to this folder
set -euo pipefail
HOST=login-ice.pace.gatech.edu
PROJ=/home/hice1/kfatemifar3/scratch/projects/CS7650-Scheduling
DATA_LOCAL="../Collected Input - CD"
RUN_TAG=${RUN_TAG:-rag-gemma-v3-seed42}
SSH_OPTS=(-o BatchMode=yes -o ConnectTimeout=20 -o ServerAliveInterval=30)
rsh() { ssh "${SSH_OPTS[@]}" "$HOST" "$@"; }
CODE=(src tests scripts configs examples docs pace requirements.txt README.md)
DATA_PARTS=(splits.json README.md 00_template retrieval train validation test)

case "${1:-}" in
--stage)
  tmp=$(mktemp -d)
  trap 'rm -rf "$tmp"' EXIT
  # Code: tracked and new files, never caches or local runs.
  tar -cf "$tmp/code.tar" --exclude='__pycache__' --exclude='*.pyc' --exclude='pace/logs' "${CODE[@]}"
  ( cd "$DATA_LOCAL" && tar -cf "$tmp/data.tar" "${DATA_PARTS[@]}" )
  mkdir -p "$tmp/m/data/raw/collected-input/07_test-train"
  tar -xf "$tmp/code.tar" -C "$tmp/m"
  tar -xf "$tmp/data.tar" -C "$tmp/m/data/raw/collected-input/07_test-train"
  find "$tmp/m/pace" -type f \( -name '*.sh' -o -name '*.sbatch' -o -name '*.py' \) -exec sed -i 's/\r$//' {} +
  ( cd "$tmp/m" && find . -type f ! -name MANIFEST.sha256 -print0 | sort -z | xargs -0 sha256sum > MANIFEST.sha256 )
  echo "staging $(wc -l < "$tmp/m/MANIFEST.sha256") files ($(du -sh "$tmp/m" | cut -f1)) to $HOST:$PROJ"
  ( cd "$tmp/m" && tar -czf - . ) | rsh "mkdir -p $PROJ/runs/logs $PROJ/pace/logs && tar -xzf - -C $PROJ && echo staged"
  ;;
--setup)
  rsh "mkdir -p $PROJ/pace/logs && nohup setsid bash $PROJ/pace/setup_env.sh > $PROJ/pace/logs/setup.log 2>&1 < /dev/null & echo started"
  ;;
--models)
  which=${2:?small or gemma}
  rsh "source $PROJ/pace/env.sh && nohup setsid python -u pace/models.py --download --only $which > pace/logs/models-$which.log 2>&1 < /dev/null & echo started"
  ;;
--check)
  rsh "bash $PROJ/pace/check.sh"
  ;;
--drycheck)
  rsh "cd $PROJ && sbatch --parsable -p ice-cpu --qos=coc-ice -c 4 --mem=16G -t 00:45:00 -J cs7650-drycheck \
       -o $PROJ/runs/logs/%x-%j.out --wrap 'source $PROJ/pace/env.sh && RAG_TEST_DATA_ROOT=\$DATA python -m unittest discover -s tests -p test_rag_trial.py -v'"
  ;;
--submit)
  rsh "if squeue -h -u \$USER -n cs7650-rag | grep -q .; then echo 'a cs7650-rag job already exists; not submitting twice'; squeue -u \$USER -n cs7650-rag; exit 1; fi; \
       cd $PROJ && RUN_TAG=$RUN_TAG sbatch --parsable --export=ALL,RUN_TAG=$RUN_TAG pace/job_held.sbatch"
  ;;
--status)
  rsh "squeue -u \$USER -o '%.10i %.14j %.8T %.10M %.10L %.20R'; squeue -u \$USER -n cs7650-rag --start -h 2>/dev/null; \
       for f in $PROJ/runs/logs/held-*.state; do [ -f \"\$f\" ] && echo \"\$(basename \$f): \$(cat \$f)\"; done; \
       [ -f $PROJ/runs/$RUN_TAG/summary.json ] && cat $PROJ/runs/$RUN_TAG/summary.json || echo 'no summary yet'"
  ;;
--log)
  rsh "f=\$(ls -t $PROJ/runs/logs/cs7650-rag-*.out 2>/dev/null | head -1); [ -n \"\$f\" ] && { echo \"== \$f\"; tail -n ${2:-40} \"\$f\"; } || echo 'no work log yet'"
  ;;
--retry)
  rsh "touch $PROJ/pace/RETRY && echo 'retry requested'"
  ;;
--release)
  rsh "touch $PROJ/pace/RELEASE && echo 'release requested (the held job exits within 20 s)'"
  ;;
--fetch)
  mkdir -p "../PACE-runs"
  rsh "cd $PROJ/runs && tar -czf - $RUN_TAG logs" | tar -xzf - -C "../PACE-runs"
  echo "copied to ../PACE-runs/$RUN_TAG"
  ;;
*)
  sed -n '2,15p' "$0"; exit 1 ;;
esac
