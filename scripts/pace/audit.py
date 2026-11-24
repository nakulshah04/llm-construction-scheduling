"""Audit dry or real config-b runs: prompt sizes with the Gemma tokenizer and twin retrieval.

    python audit.py RUNS_DIR       (RUNS_DIR holds one folder per config, each a shared-runner trial)

Fails (exit 1) when a config did not complete every project with the fake model, when a prompt exceeds the
engine's 12,000-token input limit, or when a project's own schedule was retrieved.
"""
import json
import sys
from pathlib import Path

LIMIT = 12000
# validation project: train project with (nearly) the same activity list, measured by activity-name Jaccard
TWINS = {'ghent_C2016-21': 'ghent_C2016-16', 'ghent_C2016-41': 'ghent_C2016-40', 'ghent_C2014-05': 'ghent_C2014-06',
         'ghent_C2016-14': 'ghent_C2016-13', 'ghent_C2015-04': 'ghent_C2015-06'}


def main(root):
    sys.path.insert(0, str(Path.cwd()))   # run from the repo root so `src` imports
    from transformers import AutoTokenizer
    from src.generation.live_gemma import MODEL_ID, MODEL_REVISION
    tok = AutoTokenizer.from_pretrained(MODEL_ID, revision=MODEL_REVISION)
    fail = False
    for run in sorted(p for p in Path(root).iterdir() if (p / 'summary.json').is_file()):
        summary = json.loads((run / 'summary.json').read_text())
        rows = json.loads((run / 'project-results.json').read_text())
        sizes, over, twin_hits, own_hits, retrieved = {}, [], [], [], []
        for row in rows:
            pid = row['project_id']
            for call in sorted((run / 'projects' / pid / 'calls').glob('*/call.json')):
                messages = json.loads(call.read_text(encoding='utf-8'))['messages']
                text = tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=True, enable_thinking=False)
                n = len(tok(text, add_special_tokens=False)['input_ids'])
                sizes[pid] = max(sizes.get(pid, 0), n)
                if n > LIMIT:
                    over.append(f'{pid} {n}')
            ev_path = run / 'projects' / pid / 'evidence.json'
            evidence = json.loads(ev_path.read_text()) if ev_path.is_file() else []
            retrieved.append(len(evidence))
            sources = {e.get('project_id') for e in evidence}
            if pid in sources:
                own_hits.append(pid)
            twin = TWINS.get(pid)   # manual passages carry project_id None, so test for a real twin only
            if twin and twin in sources:
                twin_hits.append(pid)
        worst = max(sizes, key=sizes.get)
        print(f"{run.name}: completed {summary['completed']}/{summary['total_projects']}, passages per project "
              f"{min(retrieved)}..{max(retrieved)} (mean {sum(retrieved) / len(retrieved):.1f}), prompt tokens "
              f"{min(sizes.values())}..{sizes[worst]} ({worst})")
        print(f"   over {LIMIT}: {over or 'none'}; own schedule retrieved: {own_hits or 'never'}; "
              f"twin or sibling retrieved for: {twin_hits or 'none'}")
        if summary['completed'] != summary['total_projects'] or over or own_hits:
            fail = True
    print('AUDIT_FAILED' if fail else 'AUDIT_PASSED')
    return 1 if fail else 0


if __name__ == '__main__':
    sys.exit(main(sys.argv[1]))
