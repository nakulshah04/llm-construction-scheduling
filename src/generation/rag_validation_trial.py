"""Configuration (b), single LLM + RAG: one frozen Gemma / v3-rag / seed-42 pass over the
23 validation projects.

Matched to the configuration (a) Gemma validation trial in every setting except the
retrieved passages: same model and revision, NF4 loading, sampling, seed, output-token
and time caps, project order, input limit, scorer and summary. Two steps:

  1. ``--build-evidence`` retrieves passages for every validation project once and
     freezes them in ``evidence.json`` (needs the embedder and reranker, GPU preferred);
  2. the trial generates one schedule per project from the frozen evidence.

Differences from the (a) runner, on purpose:
- sessions may last up to 16 h (the PACE-ICE walltime cap), not 3 h (Colab);
- the first attempt of every session is a preflight: if it leaves no raw response
  the session stops with exit code 3 instead of spending the allocation;
- an attempt interrupted before any model output (node lost, walltime) is set aside
  and retried once, because no output was seen; attempts with output are never retried.
The test split is never opened.
"""
import argparse
from datetime import datetime, timezone
import hashlib
import json
import math
from pathlib import Path
import signal
import time
import uuid

from src.generation.baseline import read_json, write_json
from src.generation.dev_batch import summary_row
from src.generation.gemma_validation_trial import digest, summarize, write_state
from src.generation.ghent import normalize_record
from src.generation.live_gemma import MODEL_ID, MODEL_REVISION, GemmaEngine
from src.generation.live_qwen import finish
from src.generation.rag import PROMPT_VERSION, build_messages, system_prompt_sha256
from src.generation.schema import project_input, validate_schedule
from src.retrieval import evidence as ev
from src.retrieval.corpus import load_corpus

SEED = 42
SAMPLING = dict(do_sample=True, temperature=0.7, top_p=0.8, top_k=20, repetition_penalty=1.0)
MAX_SESSION_SECONDS = 57600
VALIDATION_SIZE = 23
CONFIGURATION = 'b_single_llm_rag'
PREFLIGHT_EXIT = 3


def prompt_hash(messages):
    return hashlib.sha256(json.dumps(messages, ensure_ascii=False, sort_keys=True).encode('utf-8')).hexdigest()


def validation_inputs(data_root):
    data_root = Path(data_root)
    allowed = set(read_json(data_root / 'splits.json')['splits']['validation'])
    if len(allowed) != VALIDATION_SIZE:
        raise ValueError('Expected the agreed 23-project validation split')
    records = {}
    for path in sorted((data_root / 'validation/inputs').glob('*.json')):
        record = read_json(path)
        if (record.get('split') != 'validation' or record.get('access') != 'model_input'
                or record['project_id'] not in allowed):
            raise ValueError(f'Unexpected validation input {path.name}')
        records[record['project_id']] = (path, record)
    if set(records) != allowed:
        raise ValueError('Validation membership is incomplete or duplicated')
    return records


# ---------------------------------------------------------------- evidence (step 1)

def gemma_counter():
    """Token counter and chat-template renderer using the pinned Gemma tokenizer (no weights)."""
    from transformers import AutoTokenizer
    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID, revision=MODEL_REVISION)

    def count(text):
        return len(tokenizer(text, add_special_tokens=False)['input_ids'])

    def prompt_tokens(messages):
        rendered = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True,
                                                 enable_thinking=False)
        return count(rendered)
    return count, prompt_tokens


def build_evidence(data_root, output_root, *, device='cuda', retriever=None, counter=None):
    """Retrieve and freeze evidence for all validation projects. Never overwrites."""
    output_root = Path(output_root)
    path = output_root / 'evidence.json'
    if path.exists():
        print(f'evidence already frozen: {path} (sha256 {digest(path)})', flush=True)
        return path
    started = time.perf_counter()
    records = validation_inputs(data_root)
    passages, provenance = load_corpus(data_root)
    if retriever is None:
        from src.retrieval.hybrid import HybridRetriever
        from src.retrieval.neural import Embedder, Reranker, package_versions
        embedder, reranker = Embedder(device), Reranker(device)
        retriever = HybridRetriever(passages, embedder, reranker)
        models = dict(embedder=embedder.metadata, reranker=reranker.metadata, packages=package_versions())
    else:
        models = dict(embedder='injected', reranker='injected')
    count, prompt_tokens = counter or gemma_counter()
    projects = {}
    for pid, (_, record) in sorted(records.items()):
        visible = project_input(record)
        base_tokens = prompt_tokens(build_messages(record, []))
        budget = min(ev.BUDGET_TOKENS, ev.PROMPT_TOKEN_CEILING - base_tokens - 8)
        if budget <= 0:
            raise ValueError(f'{pid}: no room for evidence under the prompt ceiling')
        queries = ev.activity_queries(visible)
        results = retriever.search([q[2] for q in queries], allowed=lambda p, pid=pid: p['project_id'] != pid)
        selected = ev.select(visible, results, retriever.passages, count, budget)
        selected['prompt_tokens'] = prompt_tokens(build_messages(record, selected['passages']))
        selected['prompt_tokens_without_evidence'] = base_tokens
        if selected['prompt_tokens'] > ev.PROMPT_TOKEN_CEILING:
            raise ValueError(f'{pid}: prompt with evidence exceeds the ceiling')
        projects[pid] = selected
        print(f'evidence {pid}: {len(selected["passages"])} passages, {selected["used_tokens"]} tokens, '
              f'prompt {selected["prompt_tokens"]} tokens', flush=True)
    value = dict(schema='rag-evidence/1', created_at=datetime.now(timezone.utc).isoformat(),
                 splits_sha256=digest(Path(data_root) / 'splits.json'), corpus=provenance,
                 retrieval=dict(settings=retriever.settings, budget_tokens=ev.BUDGET_TOKENS,
                                max_windows_per_chunk=ev.MAX_WINDOWS_PER_CHUNK,
                                prompt_token_ceiling=ev.PROMPT_TOKEN_CEILING,
                                query_format='<activity name>. Work package: <WBS group name>.',
                                **models),
                 seconds=round(time.perf_counter() - started, 1), projects=projects)
    output_root.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix('.tmp')
    write_json(temporary, value)
    temporary.replace(path)
    print(f'evidence frozen: {path} (sha256 {digest(path)})', flush=True)
    return path


# ---------------------------------------------------------------- plan

def make_plan(data_root, output_root):
    data_root, output_root = Path(data_root), Path(output_root)
    evidence_path = output_root / 'evidence.json'
    if not evidence_path.is_file():
        raise ValueError('Build the evidence first (--build-evidence)')
    evidence = read_json(evidence_path)
    split = read_json(data_root / 'splits.json')
    if evidence['splits_sha256'] != digest(data_root / 'splits.json'):
        raise ValueError('splits.json changed after the evidence was built')
    for relative, sha in evidence['corpus']['files'].items():
        if digest(data_root / relative) != sha:
            raise ValueError(f'Retrieval corpus file changed: {relative}')
    train = set(split['splits']['train'])
    hashes = {r['path']: r['sha256'] for r in split['files']}
    records = validation_inputs(data_root)
    if set(evidence['projects']) != set(records):
        raise ValueError('Evidence does not cover exactly the validation projects')
    items = []
    for pid, (path, record) in records.items():
        relative = path.relative_to(data_root).as_posix()
        if digest(path) != hashes[relative]:
            raise ValueError('Validation input checksum mismatch')
        passages = evidence['projects'][pid]['passages']
        for p in passages:
            source = p['chunk_id'].split('_', 2)
            if p['kind'] == 'historical_schedule' and f'ghent_{source[1]}' not in train:
                raise ValueError(f'{pid}: evidence from a non-train past schedule ({p["chunk_id"]})')
        count = len(project_input(record)['activities'])
        tokens = min(65536, 512 + 160 * count)
        seconds = min(10800, max(900, 60 + math.ceil(tokens / 6)))
        reference = relative.replace('/inputs/', '/references/').replace('_input.json', '_reference.json')
        items.append(dict(project_id=pid, activity_count=count, input=relative, input_sha256=hashes[relative],
                          reference=reference, reference_sha256=hashes[reference],
                          evidence_ids=[p['passage_id'] for p in passages],
                          prompt_sha256=prompt_hash(build_messages(record, passages)),
                          max_new_tokens=tokens, max_seconds=seconds))
    # Same order as configuration (a): input activity count, never answers.
    items.sort(key=lambda p: (p['activity_count'], p['project_id']))
    source_root = Path(__file__).resolve().parents[1]
    return dict(schema='rag-validation-trial/1', configuration=CONFIGURATION, model_id=MODEL_ID,
                model_revision=MODEL_REVISION, prompt_version=PROMPT_VERSION,
                system_prompt_sha256=system_prompt_sha256(), seed=SEED, split='validation', variant='named',
                repetitions=1, quantization='NF4 4bit double-quant, bfloat16 compute', sampling=SAMPLING,
                input_token_limit=12000, enable_thinking=False, attention_implementation='sdpa',
                kernel_policy='pytorch_sdpa_no_custom_build', evidence_sha256=digest(evidence_path),
                retrieval=evidence['retrieval'],
                policy=('One attempt per project; attempts with model output are never retried or repaired. '
                        'An attempt interrupted before any output is set aside and retried once.'),
                source_hashes={p.relative_to(source_root).as_posix(): digest(p)
                               for p in sorted(source_root.rglob('*.py'))},
                projects=items)


# ---------------------------------------------------------------- one project

def run_project(item, data_root, output_root, messages, *, engine):
    """Generate and score one project; mirrors live_gemma_validation.run with RAG messages."""
    data_root = Path(data_root)
    input_path, reference_path = data_root / item['input'], data_root / item['reference']
    raw_input = read_json(input_path)
    if raw_input.get('split') != 'validation' or raw_input.get('access') != 'model_input':
        raise ValueError('Configuration (b) runs named validation inputs only')
    visible = project_input(raw_input)
    run_dir = Path(output_root) / 'projects' / (datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')
                                               + '-' + uuid.uuid4().hex[:8])
    run_dir.mkdir(parents=True, exist_ok=False)
    write_json(run_dir / 'input.json', visible)
    write_json(run_dir / 'messages.json', messages)
    manifest = dict(created_at=datetime.now(timezone.utc).isoformat(), project_id=visible['project_id'],
                    schema_version='ghent-input-v1', configuration=CONFIGURATION, model_label=MODEL_ID,
                    prompt_sha256=prompt_hash(messages), prompt_version=PROMPT_VERSION,
                    llm_calls_this_run=0, input_tokens=None, output_tokens=None,
                    generation_latency_seconds=None, estimated_cost=None, status='prepared',
                    reference_used_for_generation=False, input_sha256=digest(input_path),
                    input_normalizations=normalize_record(raw_input)[1], evidence_ids=item['evidence_ids'],
                    mode='live_single_llm_rag', model_id=MODEL_ID, purpose='validation_trial',
                    evaluation_split='validation', enable_thinking=False,
                    quantization='bitsandbytes NF4 4bit double-quant, bfloat16 compute',
                    generation={**SAMPLING, 'max_new_tokens': item['max_new_tokens'], 'max_time': item['max_seconds']},
                    seed=SEED, sampling_note='Identical to the configuration (a) Gemma validation trial.')
    if manifest['prompt_sha256'] != item['prompt_sha256']:
        raise ValueError('Prompt differs from the frozen plan')
    write_json(run_dir / 'run.json', manifest)
    print(f'RUN_DIRECTORY={run_dir}', flush=True)
    started = time.perf_counter()
    try:
        engine.load()
        if engine.metadata.get('model_revision') != MODEL_REVISION:
            raise ValueError('Engine revision differs from the pinned Gemma revision')
        manifest.update(engine.metadata)
        manifest.update(status='generating', llm_calls_this_run=1)
        write_json(run_dir / 'run.json', manifest)
        raw, usage = engine.generate(messages, manifest['generation'], SEED, run_dir)
        manifest.update(usage)
        manifest['response_sha256'] = hashlib.sha256(raw.encode()).hexdigest()
        (run_dir / 'raw_response.txt').write_text(raw, encoding='utf-8')
        write_json(run_dir / 'run.json', manifest)
        if not manifest['ended_with_eos']:
            manifest['status'] = ('token_limit' if manifest['output_tokens'] >= item['max_new_tokens']
                                  else 'timed_out' if manifest['generation_latency_seconds'] >= item['max_seconds']
                                  else 'incomplete_generation')
            manifest['error'] = 'Generation stopped before EOS; raw output preserved, no repair or scoring attempted.'
        else:
            manifest.update(finish(run_dir, raw, reference_path))
            manifest['status'] = 'completed'
    except (ValueError, TypeError, KeyError) as error:   # model output problems: recorded, run continues
        manifest.update(status='failed', error=f'{type(error).__name__}: {error}')
    except BaseException as error:                          # infrastructure problems: recorded, session stops
        manifest.update(status='failed', error=f'{type(error).__name__}: {error}')
        raise
    finally:
        manifest['total_elapsed_seconds'] = time.perf_counter() - started
        write_json(run_dir / 'run.json', manifest)
        print(f'Run status: {manifest["status"]}; artifacts: {run_dir}', flush=True)
    return run_dir


# ---------------------------------------------------------------- trial

def open_trial(data_root, output_root):
    output_root = Path(output_root)
    current = make_plan(data_root, output_root)
    path = output_root / 'trial.json'
    if path.exists():
        state = read_json(path)
        if state['plan'] != current:
            raise ValueError('Frozen trial settings, source, data or evidence changed. Use a new output folder.')
    else:
        state = dict(plan=current, status='planned', results=[], sessions=[], set_aside=[])
        write_state(path, state)
    items = {p['project_id']: p for p in current['projects']}
    recovered = {}
    for manifest_path in sorted((output_root / 'projects').glob('*/run.json')):
        m = read_json(manifest_path)
        pid, folder = m['project_id'], manifest_path.parent
        if pid not in items:
            raise ValueError(f'Unexpected project attempt {folder}')
        item = items[pid]
        expected = dict(model_id=MODEL_ID, prompt_version=PROMPT_VERSION, seed=SEED, evaluation_split='validation',
                        input_sha256=item['input_sha256'], prompt_sha256=item['prompt_sha256'],
                        generation={**SAMPLING, 'max_new_tokens': item['max_new_tokens'],
                                    'max_time': item['max_seconds']})
        if any(m.get(k) != v for k, v in expected.items()):
            raise ValueError(f'Attempt identity differs from the frozen trial: {folder}')
        if m.get('model_revision') not in (None, MODEL_REVISION):
            raise ValueError('Attempt model revision differs')
        has_output = (folder / 'raw_response.txt').is_file()
        if m['status'] in {'prepared', 'loading', 'generating'} and not has_output:
            # Interrupted before any output: set aside, retry once.
            if pid in state.get('set_aside', []):
                raise ValueError(f'{pid} was interrupted twice before output; manual review required')
            folder.rename(folder.with_name('interrupted-' + folder.name))
            state.setdefault('set_aside', []).append(pid)
            continue
        if pid in recovered:
            raise ValueError(f'Duplicate attempts for {pid}; manual review required')
        if m['status'] == 'completed':
            if not m.get('ended_with_eos') or digest(folder / 'raw_response.txt') != m['response_sha256']:
                raise ValueError('Completed response integrity check failed')
            if m.get('reference_sha256') != item['reference_sha256']:
                raise ValueError('Scoring reference differs from frozen plan')
            validate_schedule(read_json(folder / 'schedule.json'), pid)
            if not (folder / 'metrics.json').is_file():
                raise ValueError('Completed trial metrics missing')
        row = summary_row(folder)
        if row['status'] in {'prepared', 'loading', 'generating'}:
            row.update(status='interrupted', error='Session ended after output began; not retried.')
        recovered[pid] = row
    state['results'] = [recovered[p['project_id']] for p in current['projects'] if p['project_id'] in recovered]
    if len(state['results']) == len(current['projects']):
        state['status'] = ('completed' if all(r['status'] == 'completed' for r in state['results'])
                           else 'completed_with_failures')
    write_state(path, state)
    write_json(output_root / 'summary.json', summarize(state))
    return state


def run_trial(data_root, output_root, *, session_seconds, engine=None, preflight=True):
    if not 900 <= session_seconds <= MAX_SESSION_SECONDS:
        raise ValueError(f'Session budget must be 900..{MAX_SESSION_SECONDS} seconds')
    data_root, output_root = Path(data_root), Path(output_root)
    state = open_trial(data_root, output_root)
    evidence = read_json(output_root / 'evidence.json')
    attempted = {r['project_id'] for r in state['results']}
    pending = [p for p in state['plan']['projects'] if p['project_id'] not in attempted]
    session = dict(started_at=datetime.now(timezone.utc).isoformat(), budget_seconds=session_seconds,
                   attempted_this_session=[], status='starting')
    state['sessions'].append(session)
    stopping = {'flag': False}

    def on_term(signum, frame):
        stopping['flag'] = True
        print('SIGTERM received: finishing the project in flight, starting no new one.', flush=True)
    previous = signal.signal(signal.SIGTERM, on_term)
    started = time.monotonic()
    engine = engine or GemmaEngine()
    try:
        eligible = [p for p in pending if p['max_seconds'] + 300 <= session_seconds]
        if eligible:
            engine.load()
            session['engine'] = engine.metadata
        for item in pending:
            remaining = session_seconds - (time.monotonic() - started)
            if stopping['flag']:
                break
            if item['max_seconds'] + 30 > remaining:
                continue
            print(f'RAG VALIDATION {len(state["results"]) + 1}/{VALIDATION_SIZE}: {item["project_id"]} '
                  f'({item["activity_count"]} activities, {len(item["evidence_ids"])} passages)', flush=True)
            if digest(data_root / item['input']) != item['input_sha256']:
                raise ValueError('Input changed during trial')
            record = read_json(data_root / item['input'])
            messages = build_messages(record, evidence['projects'][item['project_id']]['passages'])
            folder = run_project(item, data_root, output_root, messages, engine=engine)
            row = summary_row(folder)
            state['results'].append(row)
            session['attempted_this_session'].append(item['project_id'])
            write_state(output_root / 'trial.json', state)
            write_json(output_root / 'summary.json', summarize(state))
            print(json.dumps(row), flush=True)
            if preflight and len(session['attempted_this_session']) == 1:
                raw = folder / 'raw_response.txt'
                if not raw.is_file() or not raw.read_text(encoding='utf-8').strip():
                    session.update(status='preflight_failed', error='First attempt left no model output')
                    raise SystemExit(PREFLIGHT_EXIT)
                print('PREFLIGHT PASSED: first attempt produced model output; continuing.', flush=True)
        session['status'] = 'stopped_by_sigterm' if stopping['flag'] else 'finished'
        done = len(state['results']) == VALIDATION_SIZE
        state['status'] = (('completed' if all(r['status'] == 'completed' for r in state['results'])
                            else 'completed_with_failures') if done else 'paused')
    except BaseException as error:
        if session['status'] != 'preflight_failed':
            session.update(status='failed', error=f'{type(error).__name__}: {error}')
        state['status'] = 'interrupted_session'
        raise
    finally:
        signal.signal(signal.SIGTERM, previous)
        session['elapsed_seconds'] = time.monotonic() - started
        write_state(output_root / 'trial.json', state)
        write_json(output_root / 'summary.json', summarize(state))
        print(json.dumps(summarize(state), indent=2), flush=True)
        print('TRIAL_DIRECTORY=' + str(output_root), flush=True)
    return state


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--data-root', required=True, type=Path)
    parser.add_argument('--output-dir', required=True, type=Path)
    parser.add_argument('--build-evidence', action='store_true', help='retrieve and freeze evidence, then stop')
    parser.add_argument('--device', default='cuda')
    parser.add_argument('--session-seconds', type=int, default=10800)
    parser.add_argument('--plan-only', action='store_true')
    parser.add_argument('--no-preflight', action='store_true')
    args = parser.parse_args()
    if args.build_evidence:
        build_evidence(args.data_root, args.output_dir, device=args.device)
    elif args.plan_only:
        state = open_trial(args.data_root, args.output_dir)
        done = {r['project_id'] for r in state['results']}
        pending = [p['project_id'] for p in state['plan']['projects'] if p['project_id'] not in done]
        view = dict(status=state['status'], total=VALIDATION_SIZE, attempted=len(done), pending=pending,
                    largest_required_session_seconds=max((p['max_seconds'] + 300 for p in state['plan']['projects']
                                                          if p['project_id'] in pending), default=0))
        write_json(args.output_dir / 'pending-plan.json', view)
        print(json.dumps(view, indent=2))
    else:
        run_trial(args.data_root, args.output_dir, session_seconds=args.session_seconds,
                  preflight=not args.no_preflight)


if __name__ == '__main__':
    main()
