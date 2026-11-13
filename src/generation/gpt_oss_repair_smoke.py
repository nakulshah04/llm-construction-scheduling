"""Two fixed training projects; saved attempts are never silently repeated."""
import argparse
import hashlib
import json
from pathlib import Path

from src.generation.baseline import read_json, write_json, prepare_messages
from src.generation.schema import project_input
from src.generation.live_gpt_oss import MODEL_ID, MODEL_REVISION, QUANTIZATION, REASONING_EFFORT, PROMPT_DATE, EOT
from src.generation.gpt_oss_repair import RepairEngine, PROMPT_VERSION, PREFILL_CHUNK_SIZE
from src.generation.live_gpt_oss_repair import run
from src.generation.dev_batch import select_projects, summary_row as base_summary_row
from src.generation.validation_trial import digest, write_state


def summary_row(folder):
    row=base_summary_row(folder)
    manifest=read_json(folder/'run.json')
    row.update({k:manifest.get(k) for k in ('reasoning_tokens','final_answer_tokens',
        'peak_gpu_memory_bytes','peak_gpu_reserved_bytes','free_gpu_memory_bytes')})
    return row


def make_plan(data_root):
    root = Path(data_root)
    # Same size-selected training cases used for Qwen; no reference-based selection.
    selected = select_projects(root)
    hashes = {r['path']: r['sha256'] for r in read_json(root/'splits.json')['files']}
    projects = [selected[0], selected[3]]
    for item, tokens in zip(projects, (4096, 8192)):
        if digest(root/item['input']) != hashes[item['input']]:
            raise ValueError('Training input checksum mismatch')
        messages = prepare_messages(read_json(root/item['input']), PROMPT_VERSION)
        item.update(reference_sha256=hashes[item['reference']],
            prompt_sha256=hashlib.sha256(json.dumps(messages, ensure_ascii=False, sort_keys=True).encode()).hexdigest(),
            max_new_tokens=tokens, max_seconds=900)
    source_root = Path(__file__).resolve().parents[1]
    return dict(schema='gpt-oss-repair-smoke/1',prefill_chunk_size=PREFILL_CHUNK_SIZE,suppress_tokens=[EOT], model_id=MODEL_ID, model_revision=MODEL_REVISION,
        prompt_version=PROMPT_VERSION, seed=42, split='train', enable_thinking=None, reasoning_effort=REASONING_EFFORT, prompt_date=PROMPT_DATE,
        quantization=QUANTIZATION,
        sampling=dict(do_sample=True, temperature=0.7, top_p=0.8, top_k=20, repetition_penalty=1.0),
        source_hashes={p.relative_to(source_root).as_posix(): digest(p)
                       for p in sorted(source_root.rglob('*.py'))}, projects=projects)


def open_smoke(data_root, output_root):
    root = Path(output_root)
    plan = make_plan(data_root)
    root.mkdir(parents=True, exist_ok=True)
    state_path = root/'smoke.json'
    if state_path.exists():
        state = read_json(state_path)
        if state['plan'] != plan:
            raise ValueError('Frozen gpt-oss smoke settings/source/data changed; use a new experiment folder')
    else:
        state = dict(plan=plan, results=[])
    expected = {p['project_id']:p for p in plan['projects']}
    recovered = {}
    for path in sorted((root/'projects').glob('*/run.json')):
        record = read_json(path)
        pid = record['project_id']
        if pid not in expected or pid in recovered:
            raise ValueError('Unexpected or duplicate gpt-oss smoke attempts')
        item = expected[pid]
        identity = dict(model_id=MODEL_ID, model_revision=MODEL_REVISION, prompt_version=PROMPT_VERSION,
            seed=42, evaluation_split='train', input_sha256=item['input_sha256'],
            prompt_sha256=item['prompt_sha256'],reasoning_effort=REASONING_EFFORT,
            prompt_date=PROMPT_DATE,quantization=QUANTIZATION)
        # A killed load may not have recorded its engine metadata yet.
        identity.pop('model_revision')
        if any(record.get(k) != v for k,v in identity.items()) or record.get('model_revision') not in (None, MODEL_REVISION):
            raise ValueError('Saved attempt differs from gpt-oss smoke identity')
        if record.get('generation') != dict(plan['sampling'], max_new_tokens=item['max_new_tokens'], max_time=item['max_seconds']):
            raise ValueError('Saved generation settings differ')
        if 'response_sha256' in record and digest(path.parent/'raw_response.txt') != record['response_sha256']:
            raise ValueError('Saved response integrity check failed')
        if 'raw_harmony_sha256' in record and digest(path.parent/'raw_harmony.txt') != record['raw_harmony_sha256']:
            raise ValueError('Saved native response integrity check failed')
        if record['status'] == 'completed' and record.get('reference_sha256') != item['reference_sha256']:
            raise ValueError('Saved scoring reference differs')
        row = summary_row(path.parent)
        if row['status'] in {'prepared', 'loading', 'generating'}:
            row.update(status='interrupted', error='Prior session ended; no automatic retry')
        recovered[pid] = row
    if {r['project_id'] for r in state['results']} - recovered.keys():
        raise ValueError('Previously recorded smoke artifacts are missing')
    state['results'] = [recovered[p['project_id']] for p in plan['projects'] if p['project_id'] in recovered]
    state['pending'] = [p for p in plan['projects'] if p['project_id'] not in recovered]
    state['status'] = ('pending' if state['pending'] else 'completed' if
        all(r['status']=='completed' for r in state['results']) else 'completed_with_failures')
    write_state(state_path, state)
    return state


def run_smoke(data_root, output_root, engine=None):
    root = Path(output_root)
    state = open_smoke(data_root, root)
    if not state['pending']:
        print('Both smoke projects already attempted. No weights loaded and no calls repeated.', flush=True)
        return state
    engine = engine if engine is not None else RepairEngine()
    # A failed synthetic check stops before any real project is attempted.
    try:
        probe = engine.memory_probe()
    except BaseException as error:
        write_json(root/'memory-probe.json',dict(status='failed',error=f'{type(error).__name__}: {error}'))
        raise
    write_json(root/'memory-probe.json',probe)
    print(json.dumps(probe,indent=2),flush=True)
    for item in state['pending']:
        print(f"GPT-OSS REPAIR PILOT: {item['project_id']} ({item['activity_count']} activities)", flush=True)
        try:
            folder = run(Path(data_root)/item['input'], root/'projects',
                Path(data_root)/item['reference'], engine=engine, prompt_version=PROMPT_VERSION, seed=42,
                max_new_tokens=item['max_new_tokens'], max_seconds=item['max_seconds'], raise_on_error=False)
        finally:
            open_smoke(data_root, root)
        print(json.dumps(summary_row(folder), indent=2), flush=True)
        # Persist each attempt, including invalid/truncated responses.
        state_after = open_smoke(data_root, root)
        if read_json(folder/'run.json')['status'] != 'completed':
            print('Stopping after unsuccessful smoke output; review it before further GPU spending.', flush=True)
            return state_after
        metrics = read_json(folder/'metrics.json')
        coverage=metrics.get('reference_evaluation',{}).get('duration_prediction_coverage',0)
        if not coverage or any(metrics['input_activity_coverage'].values()) or metrics['graph_checks']['has_directed_cycle']:
            print('Stopping after missing duration estimates or coverage/cycle issue; review before further GPU spending.', flush=True)
            return state_after
    return open_smoke(data_root, root)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data-root', required=True, type=Path)
    parser.add_argument('--output-dir', required=True, type=Path)
    parser.add_argument('--plan-only', action='store_true')
    args = parser.parse_args()
    result = (open_smoke if args.plan_only else run_smoke)(args.data_root, args.output_dir)
    print(json.dumps(result, indent=2))
