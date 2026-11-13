import contextlib
import io
import json
from pathlib import Path
import tempfile
import subprocess
import sys
import unittest
from unittest.mock import patch

from test_development import fixture, FakeEngine
from src.generation.baseline import write_json
from src.generation.live_qwen import run
from src.generation.dev_batch import run_batch
from src.generation.progress import stream_process


class TimeoutEngine(FakeEngine):
    def generate(self, messages, settings, seed, run_dir):
        self.calls += 1
        return '{"unfinished":', {'input_tokens':10,'output_tokens':100,
            'generation_latency_seconds':settings['max_time']+0.1, 'ended_with_eos':False}


class ResumeTests(unittest.TestCase):
    def test_prompt_experiments_cannot_reuse_previous_version(self):
        with tempfile.TemporaryDirectory() as temp, contextlib.redirect_stdout(io.StringIO()):
            root=Path(temp); self.dataset(root)
            original=run_batch(root,root/'v2',engine=FakeEngine(),project_ids=['p3','p4'])
            blocked=FakeEngine()
            with self.assertRaisesRegex(ValueError,'does not match'):
                run_batch(root,root/'v3',engine=blocked,prompt_version='v3',
                          project_ids=['p3','p4'],resume_from=original)
            self.assertEqual(blocked.calls,0)
            self.assertEqual(blocked.loads,0)
            engine=FakeEngine()
            new=run_batch(root,root/'v3',engine=engine,prompt_version='v3',project_ids=['p3','p4'])
            self.assertEqual(engine.calls,2)
            self.assertEqual(json.loads((new/'batch.json').read_text())['prompt_version'],'v3')
            rerun=FakeEngine()
            run_batch(root,root/'v3-resume',engine=rerun,prompt_version='v3',
                      project_ids=['p3','p4'],resume_from=new)
            self.assertEqual(rerun.calls,0)
            for ids in ([],['p3','p3'],['outside']):
                with self.assertRaises(ValueError):
                    run_batch(root,root/'bad',engine=FakeEngine(),project_ids=ids)

    def test_setup_timeout_stops_process_and_preserves_log(self):
        with tempfile.TemporaryDirectory() as temp, contextlib.redirect_stdout(io.StringIO()):
            log=Path(temp)/'setup.log'
            with self.assertRaises(subprocess.TimeoutExpired):
                stream_process([sys.executable,'-u','-c','import time; print("started",flush=True); time.sleep(10)'],
                               log,heartbeat_seconds=0.05,timeout_seconds=0.2)
            self.assertTrue(log.exists())

    def dataset(self, root):
        (root/'train/inputs').mkdir(parents=True)
        (root/'train/references').mkdir()
        ids = [f'p{i}' for i in range(5)]
        write_json(root/'splits.json',{'splits':{'train':ids}})
        for i, pid in enumerate(ids):
            record=fixture(pid,i+1)
            write_json(root/f'train/inputs/{pid}_input.json',record)
            write_json(root/f'train/references/{pid}_reference.json',{
                'project_id':pid,'record_type':'reference_schedule','access':'scoring_only','dataset':'ghent_dslib',
                'data':{'activities':[dict(a,duration_days=1,resources=[]) for a in record['data']['activities']],
                        'relations':[]}})

    def test_timeout_is_not_a_json_failure_and_never_scores_reference(self):
        with tempfile.TemporaryDirectory() as temp, contextlib.redirect_stdout(io.StringIO()):
            root=Path(temp); write_json(root/'input.json',fixture('p'))
            result=run(root/'input.json',root/'runs',root/'does-not-exist.json',
                       engine=TimeoutEngine(),max_seconds=900,raise_on_error=False)
            self.assertEqual(json.loads((result/'run.json').read_text())['status'],'timed_out')
            self.assertFalse((result/'metrics.json').exists())
            self.assertEqual((result/'raw_response.txt').read_text(),'{"unfinished":')

    def test_skip_when_full_project_allowance_will_not_fit(self):
        with tempfile.TemporaryDirectory() as temp, contextlib.redirect_stdout(io.StringIO()):
            root=Path(temp); self.dataset(root); engine=FakeEngine()
            with patch('src.generation.dev_batch.time.monotonic',side_effect=[0,200,201]):
                output=run_batch(root,root/'runs',engine=engine,budget_seconds=1000,per_project_seconds=900)
            summary=json.loads((output/'batch.json').read_text())
            self.assertEqual(summary['status'],'budget_exhausted')
            self.assertEqual(engine.calls,0)
            self.assertEqual(len(summary['unfinished_projects']),5)

    def test_retry_only_failed_and_unattempted_and_find_later_successes(self):
        with tempfile.TemporaryDirectory() as temp, contextlib.redirect_stdout(io.StringIO()):
            root=Path(temp); self.dataset(root)
            original=run_batch(root,root/'original',engine=FakeEngine())
            manifest=json.loads((original/'batch.json').read_text())
            manifest['results']=manifest['results'][:4]
            manifest['results'][3]['status']='failed'
            manifest['status']='budget_exhausted'
            write_json(original/'batch.json',manifest)
            engine=FakeEngine()
            resumed=run_batch(root,root/'resumed',engine=engine,resume_from=original)
            self.assertEqual(engine.calls,2)
            self.assertEqual(engine.loads,1)
            summary=json.loads((resumed/'batch.json').read_text())
            self.assertEqual(summary['unfinished_projects'],[])
            engine2=FakeEngine()
            run_batch(root,root/'resumed',engine=engine2,resume_from=original)
            self.assertEqual(engine2.calls,0)
            # Prompt changes cannot reuse the previous prompt's responses.
            with patch('src.generation.dev_batch.prepare_messages',return_value=[{'role':'user','content':'changed'}]):
                with self.assertRaisesRegex(ValueError,'mismatched'):
                    run_batch(root,root/'resumed',engine=FakeEngine(),resume_from=original)
