"""Rescore shared-runner trials with one repair: a dependency key that Gemma mangled with a stray
token ("prede서", "prede서cessor", "predezecessor") is renamed back to the key it was meant to be.

    python scripts/rescore_key_repair.py RUN_DIR [RUN_DIR ...]
        [--repo .] [--data-root data/raw/collected-input/07_test-train] [--out runs/rescored]

RUN_DIR is a trial folder written by src.experiments.run (trial.json, projects/<id>/raw_response.txt).
Nothing in RUN_DIR is changed; results go to <out>/<run name>/ (summary.json, project-results.json,
repairs.json, projects/<id>/ for every rescored project).

What it does, per run:
  1. checks that the local split package is the one the run used (input hashes from the trial plan,
     reference hashes from completed projects) and that the scoring code matches the run's commit;
  2. replays every completed project from its saved raw response with the same parse and scoring
     code and requires the same F1 and duration error as the run recorded (so local scoring = PACE);
  3. for projects that failed only on the dependency key check, applies the key repair and scores
     them with the unchanged shared code (schema validation, metrics, diagnostics);
  4. writes both summaries (strict, as run; repaired) with the runner's own summarize().

Repair rule (nothing else is changed): in one dependency object, if exactly one required key is
missing and exactly one unknown key is present, and the repo's `garbled_key` (src/experiments/pipeline.py)
reads the unknown key as the missing one, the unknown key is renamed to the missing one. That is the
rule the runner applies at parse time, so a rescore here equals a rerun at the repo's HEAD. Each
repair is listed in repairs.json and in the rescored run.json.
"""
import argparse
import json
import math
import subprocess
import sys
import tempfile
from pathlib import Path

sys.stdout.reconfigure(encoding='utf-8')
REPO = Path(__file__).resolve().parents[1]
REQUIRED = ('predecessor', 'successor', 'type', 'lag_days')
KEY_ERROR = 'ValueError: Each dependency requires'
SCORING_CODE = ['src/generation/schema.py', 'src/generation/live_qwen.py', 'src/generation/dev_batch.py',
                'src/experiments/scoring.py', 'src/evaluation', 'src/generation/ghent.py']


def repair_keys(data):
    fixes = []
    deps = data.get('dependencies') if isinstance(data, dict) else None
    for i, edge in enumerate(deps if isinstance(deps, list) else []):
        if not isinstance(edge, dict):
            continue
        missing = [k for k in REQUIRED if k not in edge]
        extra = [k for k in edge if k not in REQUIRED]
        if len(missing) != 1 or len(extra) != 1:
            continue
        if garbled_key(extra[0], missing[0]):
            edge[missing[0]] = edge.pop(extra[0])
            fixes.append({'dependency_index': i, 'from': extra[0], 'to': missing[0]})
    return fixes


def shown(path):
    """A path relative to the working directory when it lies inside it, so outputs carry no user folders."""
    try:
        return Path(path).resolve().relative_to(Path.cwd().resolve()).as_posix()
    except ValueError:
        return str(path)


def same(a, b):
    if a is None or b is None:
        return a is b
    return math.isclose(a, b, rel_tol=1e-9, abs_tol=1e-12)


def code_check(repo, commit):
    """None when the scoring code at HEAD equals the run's commit, otherwise a warning string."""
    if not commit:
        return 'run records no commit; scoring code not checked'
    git = ['git', '-C', str(repo)]
    if subprocess.run(git + ['cat-file', '-e', commit + '^{commit}'], capture_output=True).returncode:
        return f'run commit {commit[:7]} not in {repo}; scoring code not checked'
    diff = subprocess.run(git + ['diff', '--name-only', commit, 'HEAD', '--'] + SCORING_CODE,
                          capture_output=True, text=True, check=True).stdout.split()
    return f'scoring code differs from run commit {commit[:7]}: {diff}' if diff else None


def score(raw, project_id, visible, reference_path, folder, sh):
    data = sh['parse_response'](raw)
    fixes = repair_keys(data)
    schedule = sh['validate_schedule'](data, project_id)
    provenance = sh['write_metrics'](folder, schedule, visible, reference_path)
    sh['write_json'](folder / 'schedule.json', schedule)
    return fixes, provenance


def row_from(folder, manifest, old_row, sh):
    sh['write_json'](folder / 'run.json', manifest)
    row = sh['summary_row'](folder)
    row['run_directory'] = shown(row['run_directory']) if row.get('run_directory') else row.get('run_directory')
    for k in ('llm_calls', 'n_violations', 'repair_rounds', 'retrieved_count', 'ended_with_eos'):
        row[k] = old_row.get(k)
    return row


def rescore_run(run, data_root, out_root, repo, sh):
    state = json.loads((run / 'trial.json').read_text(encoding='utf-8'))
    plan, rows = state['plan'], state['results']
    items = {p['project_id']: p for p in sh['load_projects'](data_root, plan['split'])}
    problems = []

    warning = code_check(repo, (plan.get('git') or {}).get('commit'))
    if (plan.get('git') or {}).get('dirty'):
        problems.append('run was made from a dirty tree')
    for p in plan['projects']:
        item = items.get(p['project_id'])
        if item is None or sh['digest'](item['input_path']) != p['input_sha256']:
            problems.append(f"input of {p['project_id']} differs from the run's")

    out = out_root / run.name
    out.mkdir(parents=True, exist_ok=True)
    new_rows, repairs, replay_bad = [], [], []
    for row in rows:
        pid = row['project_id']
        src_dir = run / 'projects' / pid
        manifest = json.loads((src_dir / 'run.json').read_text(encoding='utf-8'))
        visible = json.loads((src_dir / 'input.json').read_text(encoding='utf-8'))
        raw_path = src_dir / 'raw_response.txt'
        reference_path = items[pid]['reference_path']
        if row['status'] == 'completed':
            if manifest.get('reference_sha256') and sh['digest'](reference_path) != manifest['reference_sha256']:
                problems.append(f'reference of {pid} differs from the one the run scored against')
            with tempfile.TemporaryDirectory() as tmp:   # replay with the same code; must match the run
                fixes, _ = score(raw_path.read_text(encoding='utf-8'), pid, visible, reference_path, Path(tmp), sh)
                replay = row_from(Path(tmp), manifest, row, sh)
            # a run made with the repair in the runner (1cf1213 on) records its renames in notes; the replay
            # must make exactly those, and a run made before it must need none
            notes = [f"dependency {f['dependency_index']}: garbled key {f['from']!r} read as {f['to']!r}" for f in fixes]
            run_notes = [n for n in manifest.get('notes') or [] if 'garbled key' in n]
            if notes != run_notes or not all(same(replay.get(k), row.get(k)) for k in (
                    'dependency_f1', 'duration_mae_days', 'predicted_dependencies')):
                replay_bad.append(pid)
            new_rows.append(row)
            continue
        if row['status'] != 'failed' or not (row.get('error') or '').startswith(KEY_ERROR) or not raw_path.is_file():
            new_rows.append(row)
            continue
        folder = out / 'projects' / pid
        folder.mkdir(parents=True, exist_ok=True)
        try:
            fixes, provenance = score(raw_path.read_text(encoding='utf-8'), pid, visible, reference_path, folder, sh)
        except (ValueError, TypeError, KeyError) as error:
            repairs.append({'project_id': pid, 'repairs': [], 'result': f'still failed: {type(error).__name__}: {error}'})
            new_rows.append(row)
            continue
        manifest.update(provenance, status='completed', error=None, key_repairs=fixes,
                        rescored_from=shown(src_dir), original_error=row.get('error'))
        new = row_from(folder, manifest, row, sh)
        repairs.append({'project_id': pid, 'repairs': fixes, 'result': 'completed',
                        'dependency_f1': new.get('dependency_f1')})
        new_rows.append(new)

    if replay_bad:
        problems.append(f'replay of completed projects did not match the run: {replay_bad}')
    strict, repaired = sh['summarize'](plan, rows), sh['summarize'](plan, new_rows)
    for name, value in (('summary.json', repaired), ('project-results.json', new_rows), ('repairs.json', {
            'run': shown(run), 'rule': __doc__.split('Repair rule')[1].strip(), 'code_warning': warning,
            'problems': problems, 'strict_summary': strict, 'projects': repairs})):
        (out / name).write_text(json.dumps(value, indent=2, ensure_ascii=False) + '\n', encoding='utf-8')
    return strict, repaired, repairs, problems, warning, len(rows) - len(replay_bad) - sum(r['status'] != 'completed' for r in rows)


def fmt(x, pct=False):
    return 'n/a' if x is None else (f'{x:.3f}' if not pct else f'{100 * x:.0f}%')


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('runs', nargs='+', type=Path)
    ap.add_argument('--repo', type=Path, default=REPO, help='checkout whose code scores the runs (default: this repo)')
    ap.add_argument('--data-root', type=Path, default=REPO / 'data/raw/collected-input/07_test-train')
    ap.add_argument('--out', type=Path, default=REPO / 'runs/rescored')
    args = ap.parse_args()
    sys.path.insert(0, str(args.repo.resolve()))
    global garbled_key
    from src.experiments.pipeline import garbled_key
    from src.experiments.runner import digest, load_projects, summarize
    from src.experiments.scoring import write_metrics
    from src.generation.baseline import write_json
    from src.generation.dev_batch import summary_row
    from src.generation.live_qwen import parse_response
    from src.generation.schema import validate_schedule
    sh = dict(digest=digest, load_projects=load_projects, summarize=summarize, write_metrics=write_metrics,
              write_json=write_json, summary_row=summary_row, parse_response=parse_response,
              validate_schedule=validate_schedule)
    failed = False
    for run in args.runs:
        strict, repaired, repairs, problems, warning, replayed = rescore_run(run.resolve(), args.data_root.resolve(),
                                                                            args.out.resolve(), args.repo, sh)
        print(f'\n== {run.name}  (replayed {replayed} completed projects: identical scores)')
        if warning:
            print(f'   WARNING {warning}')
        for p in problems:
            print(f'   PROBLEM {p}')
        failed |= bool(problems)
        for r in repairs:
            keys = ', '.join(sorted({f"{f['from']!r}" for f in r['repairs']}))
            print(f"   {r['project_id']}: {r['result']}, {len(r['repairs'])} key(s) renamed ({keys}), "
                  f"F1 {fmt(r.get('dependency_f1'))}")
        print(f"   {'':34}{'strict (as run)':>18}{'key repair':>14}")
        for label, key in (('completed', 'completed'), ('failed or interrupted', 'failed_or_interrupted'),
                           ('pending (never attempted)', 'pending'), ('empty predictions', 'empty_predictions')):
            print(f'   {label:34}{strict[key]:>18}{repaired[key]:>14}')
        for label, get in (('macro F1, attempted, failures 0', lambda s: s['macro_dependency_f1_attempted_failures_zero']),
                           ('micro F1, completed only', lambda s: s['successful_only']['micro_dependency_f1']),
                           ('mean duration MAE (days)', lambda s: s['successful_only']['mean_project_duration_mae_days'])):
            print(f'   {label:34}{fmt(get(strict)):>18}{fmt(get(repaired)):>14}')
    print('\nRESCORE_FAILED' if failed else '\nRESCORE_OK')
    return 1 if failed else 0


if __name__ == '__main__':
    sys.exit(main())
