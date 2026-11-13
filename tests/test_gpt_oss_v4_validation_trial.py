import contextlib
import hashlib
import io
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from test_development import fixture
from test_gpt_oss import GptFake
from src.generation.baseline import write_json
from src.generation.live_gpt_oss_v4_validation import run
from src.generation.gpt_oss_v4_validation_trial import make_plan, open_trial, run_trial, summarize


class FakeEngine(GptFake):
    def __init__(self,bad=False):
        super().__init__(bad=bad)
        self.metadata['generation_overrides'] = dict(prefill_chunk_size=512,
            suppress_tokens=[199999],cache_implementation='dynamic')


class GptOssV4ValidationTrialTests(unittest.TestCase):
    def dataset(self,root):
        (root/'validation/inputs').mkdir(parents=True)
        (root/'validation/references').mkdir()
        ids=[f'p{i:02}' for i in range(23)]
        files=[]
        for i,pid in enumerate(ids):
            record=fixture(pid,i+1)
            record['split']='validation'
            ref=dict(project_id=pid,record_type='reference_schedule',access='scoring_only',dataset='ghent_dslib',
                data=dict(activities=[dict(a,duration_days=1,resources=[]) for a in record['data']['activities']],relations=[]))
            for kind,content in [('input',record),('reference',ref)]:
                path=root/f'validation/{kind}s/{pid}_{kind}.json'
                write_json(path,content)
                files.append(dict(path=path.relative_to(root).as_posix(),sha256=hashlib.sha256(path.read_bytes()).hexdigest()))
        write_json(root/'splits.json',dict(splits={'validation':ids},files=files))

    def test_full_split_and_resume_without_repeating_calls(self):
        with tempfile.TemporaryDirectory() as t,contextlib.redirect_stdout(io.StringIO()):
            root=Path(t);self.dataset(root)
            engine=FakeEngine()
            run_trial(root,root/'runs',engine=engine)
            self.assertEqual(engine.calls,23)
            state=open_trial(root,root/'runs')
            self.assertEqual(summarize(state)['completed'],23)
            self.assertEqual(summarize(state)['pending'],0)
            again=FakeEngine()
            run_trial(root,root/'runs',engine=again)
            self.assertEqual((again.calls,again.loads),(0,0))
            first=Path(state['results'][0]['run_directory'])
            (first/'raw_response.txt').write_text('tampered')
            with self.assertRaisesRegex(ValueError,'integrity'):
                open_trial(root,root/'runs')

    def test_failures_stay_in_denominator_and_are_not_automatically_retried(self):
        with tempfile.TemporaryDirectory() as t,contextlib.redirect_stdout(io.StringIO()):
            root=Path(t);self.dataset(root)
            run_trial(root,root/'runs',engine=FakeEngine(bad=True))
            state=open_trial(root,root/'runs');summary=summarize(state)
            self.assertEqual(summary['failed_or_interrupted'],23)
            self.assertEqual(summary['completion_rate'],0)
            self.assertEqual(summary['macro_dependency_f1_attempted_failures_zero'],0)
            # Partially written metrics must never make a failed attempt look successful.
            state['results'][0]['dependency_f1']=1.0
            self.assertEqual(summarize(state)['macro_dependency_f1_attempted_failures_zero'],0)
            engine=FakeEngine();run_trial(root,root/'runs',engine=engine)
            self.assertEqual(engine.calls,0)

    def test_frozen_plan_and_data_mismatch_rejected_before_gpu(self):
        with tempfile.TemporaryDirectory() as t:
            root=Path(t);self.dataset(root);open_trial(root,root/'runs')
            with patch.dict('src.generation.gpt_oss_v4_validation_trial.PROMPTS',{'v4-estimates':'changed'}):
                with self.assertRaisesRegex(ValueError,'Frozen'):
                    open_trial(root,root/'runs')
            path=next((root/'validation/inputs').glob('*.json'))
            path.write_text(path.read_text()+' ')
            with self.assertRaisesRegex(ValueError,'checksum'):
                make_plan(root)

    def test_explicit_validation_gate_does_not_unlock_test(self):
        with tempfile.TemporaryDirectory() as t,contextlib.redirect_stdout(io.StringIO()):
            root=Path(t);record=fixture('p');record['split']='test'
            write_json(root/'input.json',record)
            for split in ('train','validation','test'):
                with self.assertRaises(ValueError):
                    run(root/'input.json',root/'runs',engine=FakeEngine(),evaluation_split=split)

    def test_budget_does_not_load_or_start_work_that_cannot_fit(self):
        with tempfile.TemporaryDirectory() as t,contextlib.redirect_stdout(io.StringIO()):
            root=Path(t);self.dataset(root);engine=FakeEngine()
            run_trial(root,root/'runs',engine=engine,session_seconds=900)
            self.assertEqual((engine.calls,engine.loads),(0,0))
            self.assertEqual(summarize(open_trial(root,root/'runs'))['pending'],23)

    def test_larger_projects_receive_larger_but_bounded_allowances(self):
        with tempfile.TemporaryDirectory() as t:
            root=Path(t);self.dataset(root)
            split=json.loads((root/'splits.json').read_text())
            path=root/'validation/inputs/p22_input.json'
            record=fixture('p22',348);record['split']='validation';write_json(path,record)
            for row in split['files']:
                if row['path']=='validation/inputs/p22_input.json':
                    row['sha256']=hashlib.sha256(path.read_bytes()).hexdigest()
            write_json(root/'splits.json',split)
            item=make_plan(root)['projects'][-1]
            self.assertEqual(item['max_new_tokens'],56192)
            self.assertGreater(item['max_seconds'],1800)
            self.assertLessEqual(item['max_seconds']+300,10800)

    def test_native_evidence_and_reasoning_identity_on_resume(self):
        with tempfile.TemporaryDirectory() as t,contextlib.redirect_stdout(io.StringIO()):
            root=Path(t);self.dataset(root)
            run_trial(root,root/'runs',engine=FakeEngine())
            state=open_trial(root,root/'runs')
            folder=Path(state['results'][0]['run_directory'])
            path=folder/'run.json'; original=json.loads(path.read_text())
            changed=dict(original,reasoning_effort='high');write_json(path,changed)
            with self.assertRaisesRegex(ValueError,'identity'):open_trial(root,root/'runs')
            raw=folder/'raw_harmony.txt';raw.write_text('native evidence')
            changed=dict(original,raw_harmony_sha256=hashlib.sha256(raw.read_bytes()).hexdigest())
            write_json(path,changed);open_trial(root,root/'runs')
            raw.write_text('tampered')
            with self.assertRaisesRegex(ValueError,'Native response integrity'):open_trial(root,root/'runs')

    def test_fatal_failure_updates_summary_before_exception_escapes(self):
        class Crash(FakeEngine):
            def generate(self,*args):raise RuntimeError('simulated OOM')
        with tempfile.TemporaryDirectory() as t,contextlib.redirect_stdout(io.StringIO()):
            root=Path(t);self.dataset(root)
            with self.assertRaisesRegex(RuntimeError,'OOM'):run_trial(root,root/'runs',engine=Crash())
            summary=json.loads((root/'runs/summary.json').read_text())
            self.assertEqual((summary['attempted'],summary['failed_or_interrupted'],summary['pending']),(1,1,22))
            state=json.loads((root/'runs/trial.json').read_text())
            self.assertEqual(state['sessions'][-1]['attempted_this_session'],['p00'])
            again=FakeEngine();run_trial(root,root/'runs',engine=again)
            self.assertEqual(again.calls,22)

    def test_v4_identity_and_repair_settings_frozen(self):
        with tempfile.TemporaryDirectory() as t,contextlib.redirect_stdout(io.StringIO()):
            root=Path(t);self.dataset(root);run_trial(root,root/'runs',engine=FakeEngine())
            state=open_trial(root,root/'runs')
            self.assertEqual(state['plan']['prompt_version'],'v4-estimates')
            path=Path(state['results'][0]['run_directory'])/'run.json'
            manifest=json.loads(path.read_text());manifest['generation_overrides']['prefill_chunk_size']=1024
            write_json(path,manifest)
            with self.assertRaisesRegex(ValueError,'repair settings'):open_trial(root,root/'runs')
