"""Five size-selected training projects, one model load, bounded wall time."""
import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import time
import uuid

from src.generation.baseline import read_json, write_json, prepare_messages, PROMPTS
from src.generation.schema import project_input, validate_schedule
from src.generation.live_qwen import QwenEngine, run, MODEL_ID, MODEL_REVISION


def select_projects(data_root):
    """Selection uses named training inputs and counts only, never reference answers."""
    data_root = Path(data_root)
    allowed = set(read_json(data_root / 'splits.json')['splits']['train'])
    candidates = []
    for path in sorted((data_root / 'train/inputs').glob('*.json')):
        record = read_json(path)
        if record.get('split') != 'train' or record.get('access') != 'model_input':
            raise ValueError(f'Non-training input in training folder: {path.name}')
        if record['project_id'] not in allowed:
            raise ValueError(f'Project absent from training manifest: {path.name}')
        visible = project_input(record)
        count = len(visible['activities'])
        if 1 <= count <= 30:
            candidates.append((count, path.name, record['project_id']))
    if len(candidates) < 5:
        raise ValueError('Need at least five eligible training projects')
    selected = []
    for target in (7, 12, 18, 24, 30):
        row = min(candidates, key=lambda r: (abs(r[0]-target), r[0], r[1]))
        candidates.remove(row)
        path = data_root / 'train/inputs' / row[1]
        selected.append({'project_id': row[2], 'activity_count': row[0],
            'input': path.relative_to(data_root).as_posix(),
            'reference': 'train/references/' + row[1].replace('_input.json', '_reference.json'),
            'input_sha256': hashlib.sha256(path.read_bytes()).hexdigest()})
    return selected


def summary_row(folder):
    manifest = read_json(folder / 'run.json')
    row = {key: manifest.get(key) for key in ('project_id', 'status', 'error', 'input_tokens',
        'output_tokens', 'generation_latency_seconds', 'ended_with_eos')}
    row['run_directory'] = str(folder)
    if (folder / 'metrics.json').is_file():
        metrics = read_json(folder / 'metrics.json')
        score = metrics.get('reference_evaluation', {})
        row.update(input_activity_coverage=metrics['input_activity_coverage'],
            has_directed_cycle=metrics['graph_checks']['has_directed_cycle'],
            dependency_f1=score.get('typed_edges_ignoring_lag', {}).get('f1'),
            predicted_dependencies=score.get('typed_edges_ignoring_lag', {}).get('predicted_count'),
            reference_dependencies=score.get('typed_edges_ignoring_lag', {}).get('reference_count'),
            duration_mae_days=score.get('duration_mae_days'),
            duration_prediction_coverage=score.get('duration_prediction_coverage'),
            resource_quantity_coverage=score.get('resource_quantity_coverage'))
    return row


def experiment_plan(data_root, project_ids=None):
    plan = select_projects(data_root)
    if project_ids is None:
        return plan
    requested = set(project_ids)
    if not requested or len(requested) != len(project_ids) or requested - {p['project_id'] for p in plan}:
        raise ValueError('Choose unique project IDs from the five selected training projects')
    return [p for p in plan if p['project_id'] in requested]


def resume_results(data_root, output_root, resume_from, plan, prompt_version='v2'):
    """Reuse only intact completed runs with matching inputs, prompt and model identity."""
    original = Path(resume_from).resolve()
    source = read_json(original/'batch.json')
    identity = {'model_id':MODEL_ID, 'model_revision':MODEL_REVISION, 'prompt_version':prompt_version, 'seed':42}
    if any(source.get(k) != v for k,v in identity.items()) or source['projects'] != plan:
        raise ValueError('Resume source does not match the selected inputs/model/prompt/seed')
    candidates = [(original, source)]
    output_root = Path(output_root).resolve()
    for path in sorted(output_root.glob('*/batch.json')):
        record = read_json(path)
        if record.get('source_batch') == str(original):
            if any(record.get(k) != v for k,v in identity.items()) or record['projects'] != plan:
                raise ValueError('An existing resume has incompatible settings')
            candidates.append((path.parent, record))
    by_id = {item['project_id']:item for item in plan}
    reused = {}
    for batch_path, record in candidates:
        for row in record['results']:
            if row.get('status') != 'completed':
                continue
            project_id = row['project_id']
            if project_id not in by_id:
                raise ValueError('Unexpected project in resume results')
            folder = Path(row['run_directory']).resolve()
            if not (folder.is_relative_to(original) or folder.is_relative_to(output_root)):
                raise ValueError('Resume artifact path lies outside the experiment folders')
            run_record = read_json(folder/'run.json')
            item = by_id[project_id]
            raw_input = read_json(Path(data_root)/item['input'])
            prompt = json.dumps(prepare_messages(raw_input,prompt_version),ensure_ascii=False,sort_keys=True).encode()
            expected = {**identity, 'project_id':project_id, 'input_sha256':item['input_sha256'],
                        'prompt_sha256':hashlib.sha256(prompt).hexdigest(), 'status':'completed',
                        'ended_with_eos':True}
            if any(run_record.get(k) != v for k,v in expected.items()):
                raise ValueError(f'Cannot reuse mismatched completed run: {folder}')
            if hashlib.sha256((folder/'raw_response.txt').read_bytes()).hexdigest() != run_record['response_sha256']:
                raise ValueError(f'Raw output checksum mismatch: {folder}')
            validate_schedule(read_json(folder/'schedule.json'), project_id)
            if not (folder/'metrics.json').is_file():
                raise ValueError(f'Missing saved evaluation: {folder}')
            reused[project_id] = dict(summary_row(folder), reused=True, source_batch=str(batch_path))
    return [reused[item['project_id']] for item in plan if item['project_id'] in reused]


def run_batch(data_root, output_root, *, engine=None, budget_seconds=2400,
              per_project_seconds=900, resume_from=None, prompt_version='v2', project_ids=None):
    if prompt_version not in PROMPTS:
        raise ValueError('Unknown prompt version')
    if not 0 < budget_seconds <= 5400 or not 0 < per_project_seconds <= 1800:
        raise ValueError('Invalid batch/project time budget')
    data_root = Path(data_root)
    plan = experiment_plan(data_root, project_ids)
    reused = resume_results(data_root, output_root, resume_from, plan, prompt_version) if resume_from else []
    pending = [p for p in plan if p['project_id'] not in {r['project_id'] for r in reused}]
    batch = Path(output_root) / (datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')+'-'+uuid.uuid4().hex[:8])
    batch.mkdir(parents=True, exist_ok=False)
    manifest = {'status': 'loading', 'model_id': MODEL_ID, 'model_revision': MODEL_REVISION,
        'prompt_version': prompt_version, 'seed': 42, 'selection': 'nearest sizes 7,12,18,24,30; training only; optional explicit subset',
        'budget_seconds': budget_seconds, 'per_project_seconds':per_project_seconds,
        'source_batch':str(Path(resume_from).resolve()) if resume_from else None,
        'projects': plan, 'results': reused, 'new_attempts':0,
        'execution_note':'Reused runs may use slower reference kernels. New runs require optimized kernels; compare timings by backend, not as one uniform cohort.',
        'note': 'Development results, not representative benchmark estimates. Missing predictions remain failures or missing coverage.'}
    write_json(batch/'batch.json', manifest)
    print(f'BATCH_DIRECTORY={batch}', flush=True)
    started = time.monotonic()
    engine = engine if engine is not None else QwenEngine(require_optimized=True)
    try:
        if pending:
            engine.load()
            manifest.update(status='running', engine=engine.metadata)
        print(f'Reusing {len(reused)} completed projects; {len(pending)} pending.', flush=True)
        write_json(batch/'batch.json', manifest)
        for index, item in enumerate(pending):
            remaining = budget_seconds - (time.monotonic()-started)
            # Never truncate a project to squeeze it into the remaining batch budget.
            if remaining < per_project_seconds + 30:
                manifest['status'] = 'budget_exhausted'
                break
            path = data_root/item['input']
            if hashlib.sha256(path.read_bytes()).hexdigest() != item['input_sha256']:
                raise ValueError('Input changed after batch selection')
            print(f"PENDING PROJECT {index+1}/{len(pending)}: {item['project_id']} ({item['activity_count']} activities)", flush=True)
            manifest['new_attempts'] += 1
            folder = run(path, batch/'projects', data_root/item['reference'],
                max_new_tokens=min(8192, 512+item['activity_count']*160), engine=engine,
                prompt_version=prompt_version, max_seconds=per_project_seconds, raise_on_error=False)
            manifest['results'].append(summary_row(folder))
            write_json(batch/'batch.json', manifest)
            print(manifest['results'][-1], flush=True)
        else:
            manifest['status'] = ('completed' if all(r['status']=='completed' for r in manifest['results'])
                                  else 'completed_with_failures')
    except BaseException as error:
        manifest.update(status='failed', error=f'{type(error).__name__}: {error}')
        raise
    finally:
        manifest['elapsed_seconds'] = time.monotonic()-started
        finished = {r['project_id'] for r in manifest['results'] if r['status']=='completed'}
        manifest['unfinished_projects'] = [p['project_id'] for p in plan if p['project_id'] not in finished]
        write_json(batch/'batch.json', manifest)
        print(f"BATCH_STATUS={manifest['status']} | completed {len(finished)}/{len(plan)} | new attempts {manifest['new_attempts']}", flush=True)
    return batch


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data-root', required=True, type=Path)
    parser.add_argument('--output-dir', required=True, type=Path)
    parser.add_argument('--plan-only', action='store_true')
    parser.add_argument('--resume-from', type=Path)
    parser.add_argument('--prompt-version', choices=tuple(PROMPTS), default='v2')
    parser.add_argument('--project-id', action='append', dest='project_ids', help='Limit to these selected training projects; repeat for multiple IDs')
    parser.add_argument('--budget-seconds', type=int, default=2400)
    parser.add_argument('--per-project-seconds', type=int, default=900)
    args = parser.parse_args()
    if args.plan_only:
        args.output_dir.mkdir(parents=True, exist_ok=True)
        plan = experiment_plan(args.data_root, args.project_ids)
        reused = resume_results(args.data_root,args.output_dir,args.resume_from,plan,args.prompt_version) if args.resume_from else []
        result = {'projects':plan,'reuse':[r['project_id'] for r in reused],
                  'pending':[p['project_id'] for p in plan if p['project_id'] not in {r['project_id'] for r in reused}]}
        write_json(args.output_dir/'development-plan.json', result)
        print(json.dumps(result,indent=2))
    else:
        run_batch(args.data_root, args.output_dir, resume_from=args.resume_from,
                  budget_seconds=args.budget_seconds, per_project_seconds=args.per_project_seconds,
                  prompt_version=args.prompt_version, project_ids=args.project_ids)
