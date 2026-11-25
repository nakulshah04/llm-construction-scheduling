#!/bin/bash
# Login-node check before any GPU job (light work only).
set -uo pipefail
PROJ=${PROJ:-$HOME/scratch/projects/CS7650-Scheduling}
source $PROJ/pace-b/env.sh
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
cd $PROJ/repo
fail=0
ok()  { echo "  OK   $*"; }
bad() { echo "  FAIL $*"; fail=1; }
D=data/raw/collected-input/07_test-train

echo "== code"
head=$(git rev-parse HEAD); want=$(cat $PROJ/pace-b/COMMIT)
[ "$head" = "$want" ] && ok "repo at ${head:0:7} = staged commit" || bad "repo at $head, staged $want"
[ -z "$(git status --porcelain)" ] && ok "clean tree (the trial will record dirty=false)" || bad "local changes in repo"
for c in b1_rag_bm25 b2_rag_fewshot b3_rag_both b4_rag_hybrid; do
  [ -f configs/experiments/$c.json ] && ok "config $c" || bad "missing config $c"; done

echo "== data"
if python -m src.evaluation.preflight --data-root $D --report $PROJ/runs/logs/b-data-preflight.json >$PROJ/runs/logs/b-data-preflight.txt 2>&1; then
  ok "split package preflight: $(tail -1 $PROJ/runs/logs/b-data-preflight.txt)"
else bad "split package preflight: $(tail -2 $PROJ/runs/logs/b-data-preflight.txt | tr '\n' ' ')"; fi
python - <<'PY' || fail=1
from src.retrieval.corpus import load_corpus
from src.retrieval.hybrid import to_windows
p = load_corpus('data/raw/collected-input/07_test-train')
kinds = {}
for x in p:
    kinds[x.kind] = kinds.get(x.kind, 0) + 1
print(f"  OK   corpus (train-only history enforced): {len(p)} passages {kinds}; b4 windows {len(to_windows(p))}")
PY

echo "== environment"
python - <<'PY' || fail=1
import importlib.metadata as md, sys
want = {'torch': '2.14.1+cu126', 'transformers': '5.22.2', 'accelerate': '1.15.0', 'bitsandbytes': '0.50.2',
        'huggingface_hub': '1.33.0', 'jinja2': '3.1.6'}
bad = {k: md.version(k) for k in want if md.version(k) != want[k]}
print(f"  {'OK  ' if not bad else 'FAIL'} python {sys.version.split()[0]}; " + ', '.join(f'{k} {md.version(k)}' for k in want))
sys.exit(1 if bad else 0)
PY
python $PROJ/pace-b/models.py --verify 2>&1 | sed 's/^/  /'; [[ ${PIPESTATUS[0]} -eq 0 ]] || fail=1

echo "== tests"
if python -m unittest discover -s tests > $PROJ/runs/logs/b-unit-tests.txt 2>&1; then
  ok "unit tests: $(grep -E '^Ran ' $PROJ/runs/logs/b-unit-tests.txt) $(tail -1 $PROJ/runs/logs/b-unit-tests.txt)"
else bad "unit tests: $(tail -3 $PROJ/runs/logs/b-unit-tests.txt | tr '\n' ' ')"; fi
[ -z "$(git status --porcelain)" ] || bad "tests left files in the repo"
pace-quota 2>/dev/null | grep -E "^(Home|Scratch):" | sed 's/^/  INFO /'
[[ $fail -eq 0 ]] && echo "CHECK_PASSED" || { echo "CHECK_FAILED"; exit 1; }
