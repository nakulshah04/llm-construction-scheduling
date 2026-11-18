#!/bin/bash
# Triple check on the login node (light work only):
#   pass 1 files: every staged file against the local SHA-256 manifest, CRLF in scripts,
#                 the split package (90/23/46, 477 file hashes, every projection), corpus load
#   pass 2 environment: Python and package versions against configuration (a), pip check,
#                 caches on scratch not home, quotas
#   pass 3 models and prompts: offline configs/tokenizers/weights, Gemma template,
#                 prompt sizes of all 23 validation projects, unit tests
# The CPU end-to-end dry run (fake model, all 23 projects) runs as a short CPU job: run.sh --drycheck
set -uo pipefail
source /home/hice1/kfatemifar3/scratch/projects/CS7650-Scheduling/pace/env.sh
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
fail=0
ok()  { echo "  OK   $*"; }
bad() { echo "  FAIL $*"; fail=1; }
mkdir -p $PROJ/runs/logs

echo "== pass 1: files"
if sha256sum --quiet -c MANIFEST.sha256 > runs/logs/manifest-check.txt 2>&1; then
  ok "$(wc -l < MANIFEST.sha256) staged files match the local manifest"
else bad "manifest mismatch: $(grep -c -v ': OK' runs/logs/manifest-check.txt) files (runs/logs/manifest-check.txt)"; fi
crlf=$(grep -l $'\r' pace/*.sh pace/*.sbatch 2>/dev/null | wc -l)
[[ $crlf -eq 0 ]] && ok "no CRLF in pace scripts" || bad "$crlf pace scripts have CRLF line endings"
if python -m src.evaluation.preflight --data-root "$DATA" --report runs/logs/data-preflight.json > runs/logs/data-preflight.txt 2>&1; then
  ok "split package preflight: $(cat runs/logs/data-preflight.txt)"
else bad "split package preflight: $(tail -1 runs/logs/data-preflight.txt)"; fi
python - <<'PY' || fail=1
import os
from src.retrieval.corpus import load_corpus
passages, prov = load_corpus(os.environ['DATA'])
kinds = {}
for p in passages:
    kinds[p['kind']] = kinds.get(p['kind'], 0) + 1
print(f"  OK   corpus: {prov['chunks']} chunks, {prov['passages']} windows {kinds}, "
      f"{prov['manual_chunks_dropped_under_min_words']} short manual chunks dropped")
PY

echo "== pass 2: environment"
python - <<'PY' || fail=1
import importlib.metadata as md, sys
want = {'torch': '2.14.1+cu126', 'transformers': '5.22.2', 'accelerate': '1.15.0', 'bitsandbytes': '0.50.2',
        'huggingface_hub': '1.33.0', 'jinja2': '3.1.6'}
bad = {k: md.version(k) for k in want if md.version(k) != want[k]}
print(f"  {'OK  ' if not bad else 'FAIL'} python {sys.version.split()[0]}; packages "
      + ', '.join(f'{k} {md.version(k)}' for k in want))
sys.exit(1 if bad else 0)
PY
if python -m pip check > runs/logs/pip-check.txt 2>&1; then ok "pip check"; else bad "pip check: $(head -3 runs/logs/pip-check.txt)"; fi
for v in HF_HOME XDG_CACHE_HOME PIP_CACHE_DIR TORCH_HOME TRITON_CACHE_DIR; do
  [[ "${!v}" == /home/hice1/kfatemifar3/scratch/* ]] && ok "$v on scratch" || bad "$v=${!v} not on scratch"
done
pace-quota 2>/dev/null | grep -E "^(Home|Scratch):" | sed 's/^/  INFO /'

echo "== pass 3: models, prompts, tests"
python pace/models.py --verify 2>&1 | sed 's/^/  /' ; [[ ${PIPESTATUS[0]} -eq 0 ]] || fail=1
python - <<'PY' || fail=1
from transformers import AutoTokenizer
from src.generation.live_gemma import MODEL_ID, MODEL_REVISION, check_template
from src.generation.rag import build_messages
from src.generation.rag_validation_trial import validation_inputs
from src.retrieval.evidence import PROMPT_TOKEN_CEILING, BUDGET_TOKENS
import os
tok = AutoTokenizer.from_pretrained(MODEL_ID, revision=MODEL_REVISION)
check_template(tok)
sizes = {}
for pid, (_, record) in validation_inputs(os.environ['DATA']).items():
    text = tok.apply_chat_template(build_messages(record, []), tokenize=False, add_generation_prompt=True,
                                   enable_thinking=False)
    sizes[pid] = len(tok(text, add_special_tokens=False)['input_ids'])
worst = max(sizes, key=sizes.get)
room = PROMPT_TOKEN_CEILING - sizes[worst]
print(f"  {'OK  ' if room >= BUDGET_TOKENS else 'WARN'} Gemma template verified; prompts without evidence "
      f"{min(sizes.values())}..{sizes[worst]} tokens ({worst}); room for evidence {room} (budget {BUDGET_TOKENS})")
PY
if python -m unittest discover -s tests > runs/logs/unit-tests.txt 2>&1; then
  ok "unit tests: $(grep -E '^Ran ' runs/logs/unit-tests.txt) $(tail -1 runs/logs/unit-tests.txt)"
else bad "unit tests: $(tail -3 runs/logs/unit-tests.txt | tr '\n' ' ')"; fi

echo "== home usage (must not grow): $(du -sh /home/hice1/kfatemifar3/.cache 2>/dev/null | cut -f1) in ~/.cache"
[[ $fail -eq 0 ]] && echo "CHECK_PASSED" || { echo "CHECK_FAILED"; exit 1; }
