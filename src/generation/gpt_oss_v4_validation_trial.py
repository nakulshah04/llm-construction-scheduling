"""One frozen GPT-OSS/v4-estimates/seed-42 pass over all named validation projects.

Runs in bounded sessions. Completed and failed attempts are both retained;
restarting never silently retries a failed generation or opens the test set.
"""
import argparse
from collections import Counter
import hashlib
import json
import math
from pathlib import Path
import time

from src.generation.baseline import PROMPTS, prepare_messages, read_json, write_json
from src.generation.schema import project_input, validate_schedule
from src.generation.live_gpt_oss_v4_validation import MODEL_ID, MODEL_REVISION, run
from src.generation.gpt_oss_repair import RepairEngine, PROMPT_VERSION, PREFILL_CHUNK_SIZE, EOT
from src.generation.gpt_oss_smoke import summary_row
from src.generation.live_gpt_oss import REASONING_EFFORT, PROMPT_DATE, QUANTIZATION


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def write_state(path, value):
    temporary=path.with_suffix('.tmp')
    write_json(temporary,value)
    temporary.replace(path)


def make_plan(data_root):
    data_root=Path(data_root)
    split=read_json(data_root/'splits.json')
    allowed=set(split['splits']['validation'])
    if len(allowed)!=23:
        raise ValueError('Expected the agreed 23-project validation split')
    hashes={r['path']:r['sha256'] for r in split['files']}
    items=[]
    for path in sorted((data_root/'validation/inputs').glob('*.json')):
        record=read_json(path)
        relative=path.relative_to(data_root).as_posix()
        if record.get('split')!='validation' or record.get('access')!='model_input' or record['project_id'] not in allowed:
            raise ValueError('Unexpected validation input')
        if digest(path)!=hashes[relative]:
            raise ValueError('Validation input checksum mismatch')
        visible=project_input(record)
        count=len(visible['activities'])
        tokens=min(65536,512+160*count)
        seconds=min(10800,max(900,60+math.ceil(tokens/6)))
        prompt=json.dumps(prepare_messages(record,PROMPT_VERSION),ensure_ascii=False,sort_keys=True).encode()
        reference=relative.replace('/inputs/','/references/').replace('_input.json','_reference.json')
        items.append(dict(project_id=record['project_id'],activity_count=count,input=relative,
            input_sha256=hashes[relative],reference=reference,reference_sha256=hashes[reference],
            prompt_sha256=hashlib.sha256(prompt).hexdigest(),max_new_tokens=tokens,max_seconds=seconds))
    if len(items)!=23 or {p['project_id'] for p in items}!=allowed:
        raise ValueError('Validation membership is incomplete or duplicated')
    # Size order uses input counts only, never answers; every project stays in plan.
    items.sort(key=lambda p:(p['activity_count'],p['project_id']))
    source_root=Path(__file__).resolve().parents[1]
    return dict(schema='gpt-oss-v4-validation-trial/1',model_id=MODEL_ID,model_revision=MODEL_REVISION,
        prompt_version=PROMPT_VERSION,system_prompt_sha256=hashlib.sha256(PROMPTS[PROMPT_VERSION].encode()).hexdigest(),
        seed=42,split='validation',variant='named',repetitions=1,
        quantization=QUANTIZATION, reasoning_effort=REASONING_EFFORT, prompt_date=PROMPT_DATE,
        sampling=dict(do_sample=True,temperature=0.7,top_p=0.8,top_k=20,repetition_penalty=1.0),
        prefill_chunk_size=PREFILL_CHUNK_SIZE, suppress_tokens=[EOT], cache_implementation='dynamic',
        input_token_limit=12000, enable_thinking=None, attention_implementation='eager', experts_implementation='eager',
        kernel_policy='native_pytorch_no_remote_kernels',
        policy='One attempt per project; failures/interrupted attempts retained, no automatic retry or repair.',
        source_hashes={p.relative_to(source_root).as_posix():digest(p) for p in sorted(source_root.rglob('*.py'))},
        projects=items)


def open_trial(data_root, output_root):
    output_root=Path(output_root)
    current=make_plan(data_root)
    output_root.mkdir(parents=True,exist_ok=True)
    path=output_root/'trial.json'
    if path.exists():
        state=read_json(path)
        if state['plan']!=current:
            raise ValueError('Frozen trial settings, source, or data changed. Use a new experiment folder.')
    else:
        state=dict(plan=current,status='planned',results=[],sessions=[])
        write_state(path,state)
    # Recover saved run.json files even if a session died before updating trial.json.
    items={p['project_id']:p for p in current['projects']}
    recovered={}
    for manifest_path in sorted((output_root/'projects').glob('*/run.json')):
        m=read_json(manifest_path)
        pid=m['project_id']
        if pid not in items or pid in recovered:
            raise ValueError('Unexpected or duplicate project attempts; manual review required')
        item=items[pid]
        expected=dict(project_id=pid,model_id=MODEL_ID,prompt_version=PROMPT_VERSION,seed=42,
            evaluation_split='validation',input_sha256=item['input_sha256'],prompt_sha256=item['prompt_sha256'],
            reasoning_effort=REASONING_EFFORT,prompt_date=PROMPT_DATE,quantization=QUANTIZATION)
        if any(m.get(k)!=v for k,v in expected.items()):
            raise ValueError('Attempt identity differs from the frozen trial')
        if m.get('model_revision') not in (None,MODEL_REVISION):
            raise ValueError('Attempt model revision differs')
        if m.get('raw_harmony_sha256') is not None:
            if digest(manifest_path.parent/'raw_harmony.txt')!=m['raw_harmony_sha256']:
                raise ValueError('Native response integrity check failed')
        if m.get('status') in {'completed','generating','incomplete_generation','token_limit','timed_out'} or 'generation_overrides' in m:
            overrides=m.get('generation_overrides',{})
            if any(overrides.get(k)!=current[k] for k in ('prefill_chunk_size','suppress_tokens','cache_implementation')):
                raise ValueError('Attempt repair settings differ from frozen trial')
        gen=m.get('generation',{})
        if gen!={**current['sampling'],'max_new_tokens':item['max_new_tokens'],'max_time':item['max_seconds']}:
            raise ValueError('Attempt generation settings differ')
        if m['status']=='completed':
            folder=manifest_path.parent
            if not m.get('ended_with_eos') or digest(folder/'raw_response.txt')!=m['response_sha256']:
                raise ValueError('Completed response integrity check failed')
            if m.get('reference_sha256')!=item['reference_sha256']:
                raise ValueError('Scoring reference differs from frozen manifest')
            validate_schedule(read_json(folder/'schedule.json'),pid)
            if not (folder/'metrics.json').is_file():
                raise ValueError('Completed trial metrics missing')
        row=summary_row(manifest_path.parent)
        if row['status'] in {'prepared','loading','generating'}:
            row.update(status='interrupted',error='Prior session ended before a terminal run status; not retried automatically.')
        recovered[pid]=row
    previous={r['project_id'] for r in state['results']}
    if previous-recovered.keys():
        raise ValueError('Previously recorded trial artifacts are missing')
    state['results']=[recovered[p['project_id']] for p in current['projects'] if p['project_id'] in recovered]
    if len(state['results'])==len(current['projects']):
        state['status']='completed' if all(r['status']=='completed' for r in state['results']) else 'completed_with_failures'
    write_state(path,state)
    write_json(output_root/'summary.json',summarize(state))
    return state


def summarize(state):
    total=len(state['plan']['projects'])
    rows=state['results']
    good=[r for r in rows if r['status']=='completed']
    scores=[]
    for row in good:
        scores.append(read_json(Path(row['run_directory'])/'metrics.json')['reference_evaluation'])
    edges=[s['typed_edges_ignoring_lag'] for s in scores]
    matched=sum(s['matched_count'] for s in edges)
    denominator=sum(s['predicted_count']+s['reference_count'] for s in edges)
    pairs=sum(s['duration_pair_count'] for s in scores)
    references=sum(s['duration_reference_count'] for s in scores)
    return dict(total_projects=total,attempted=len(rows),completed=len(good),
        failed_or_interrupted=len(rows)-len(good),pending=total-len(rows),
        status_counts=dict(Counter(r['status'] for r in rows)),completion_rate=len(good)/total,
        macro_dependency_f1_attempted_failures_zero=(sum((r.get('dependency_f1',0) or 0)
            if r['status']=='completed' else 0 for r in rows)/len(rows) if rows else None),
        successful_only=dict(project_count=len(good),micro_dependency_f1=(2*matched/denominator if denominator else None),
            duration_pair_count=pairs,duration_reference_count=references,
            duration_mae_days=(sum((s['duration_mae_days'] or 0)*s['duration_pair_count'] for s in scores)/pairs if pairs else None),
            duration_prediction_coverage=(pairs/references if references else None)),
        note='Partial until pending=0. Successful-only metrics exclude failed projects; always report completion and failure counts. One seed does not measure repeated-run reliability.')


def run_trial(data_root, output_root, *, session_seconds=10800, engine=None):
    if not 900<=session_seconds<=10800:
        raise ValueError('Session budget must be 900..10800 seconds')
    output_root=Path(output_root)
    state=open_trial(data_root,output_root)
    attempted={r['project_id'] for r in state['results']}
    pending=[p for p in state['plan']['projects'] if p['project_id'] not in attempted]
    session=dict(budget_seconds=session_seconds,attempted_this_session=[],status='starting')
    state['sessions'].append(session)
    started=time.monotonic()
    engine=engine or RepairEngine()
    try:
        # Avoid loading weights if no pending project can fit in this session.
        eligible=[p for p in pending if p['max_seconds']+300<=session_seconds]
        if eligible:
            engine.load()
            session['engine']=engine.metadata
        for item in pending:
            remaining=session_seconds-(time.monotonic()-started)
            if item['max_seconds']+30>remaining or not eligible:
                continue
            print(f"VALIDATION {len(state['results'])+1}/23: {item['project_id']} ({item['activity_count']} activities)",flush=True)
            input_path=Path(data_root)/item['input']
            if digest(input_path)!=item['input_sha256']:
                raise ValueError('Input changed during trial')
            # Persist session metadata before work, then recover any fatal saved attempt.
            write_state(output_root/'trial.json',state)
            try:
                folder=run(input_path,output_root/'projects',Path(data_root)/item['reference'],
                    engine=engine,prompt_version=PROMPT_VERSION,seed=42,evaluation_split='validation',
                    max_new_tokens=item['max_new_tokens'],max_seconds=item['max_seconds'],raise_on_error=False)
            except BaseException:
                state['results']=open_trial(data_root,output_root)['results']
                if any(r['project_id']==item['project_id'] for r in state['results']):
                    session['attempted_this_session'].append(item['project_id'])
                raise
            row=summary_row(folder)
            if row['status']=='completed' and read_json(folder/'run.json')['reference_sha256']!=item['reference_sha256']:
                raise ValueError('Reference changed during trial')
            state['results'].append(row)
            session['attempted_this_session'].append(item['project_id'])
            write_state(output_root/'trial.json',state)
            write_json(output_root/'summary.json',summarize(state))
            print({k:row.get(k) for k in ('project_id','status','dependency_f1','duration_mae_days','duration_prediction_coverage','generation_latency_seconds')},flush=True)
        session['status']='finished'
        state['status']=('completed' if all(r['status']=='completed' for r in state['results']) else 'completed_with_failures') if len(state['results'])==23 else 'paused_at_budget'
    except BaseException as error:
        session.update(status='failed',error=f'{type(error).__name__}: {error}')
        state['status']='interrupted_session'
        raise
    finally:
        session['elapsed_seconds']=time.monotonic()-started
        write_state(output_root/'trial.json',state)
        write_json(output_root/'summary.json',summarize(state))
        print(json.dumps(summarize(state),indent=2),flush=True)
        print('TRIAL_DIRECTORY='+str(output_root),flush=True)
    return output_root


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data-root',required=True,type=Path)
    parser.add_argument('--output-dir',required=True,type=Path)
    parser.add_argument('--session-seconds',type=int,default=10800)
    parser.add_argument('--plan-only',action='store_true')
    args=parser.parse_args()
    if args.plan_only:
        state=open_trial(args.data_root,args.output_dir)
        done={r['project_id'] for r in state['results']}
        pending=[p for p in state['plan']['projects'] if p['project_id'] not in done]
        view=dict(status=state['status'],total=23,attempted=len(done),pending=pending,
            total_activities=sum(p['activity_count'] for p in state['plan']['projects']),
            largest_required_session_seconds=max((p['max_seconds']+300 for p in pending),default=0))
        write_json(args.output_dir/'pending-plan.json',view)
        print(json.dumps(view,indent=2))
    else:
        run_trial(args.data_root,args.output_dir,session_seconds=args.session_seconds)
