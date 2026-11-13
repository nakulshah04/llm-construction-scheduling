import contextlib
import io
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

from src.generation.baseline import prepare_messages, write_json
from src.generation.live_qwen import run, MODEL_REVISION
from src.generation.dev_batch import run_batch, select_projects
from src.generation.progress import stream_process


def fixture(project_id, count=1):
    return {'template':'collected-input/2', 'record_type':'project_input',
            'access':'model_input', 'dataset':'ghent_dslib', 'split':'train',
            'project_id':project_id, 'data':{'activities':[
                {'id':str(i), 'name':f'Task {i}', 'duration_days':99999} for i in range(count)],
                'relations':[{'hidden':'ANSWER'}], 'project_context':{'scope_summary':'Context reaches model'}}}


class FakeEngine:
    def __init__(self, bad=False):
        self.loaded = False
        self.loads = 0
        self.calls = 0
        self.metadata = {'model_revision':MODEL_REVISION}
        self.bad = bad

    def load(self):
        if not self.loaded:
            self.loads += 1
            self.loaded = True

    def generate(self, messages, settings, seed, run_dir):
        self.calls += 1
        assert 'ANSWER' not in json.dumps(messages)
        assert '99999' not in json.dumps(messages)
        visible = json.loads(messages[1]['content'])
        rows = [dict(id=a['id'],name=a['name'],duration_days=None,resources=None) for a in visible['activities']]
        result = json.dumps(dict(project_id=visible['project_id'],activities=rows,dependencies=[]))
        return ('invalid' if self.bad else result), {'input_tokens':50,'output_tokens':100,
            'generation_latency_seconds':0.1,'ended_with_eos':True}


class DevelopmentTests(unittest.TestCase):
    def test_v2_preserves_context_without_answers(self):
        for version in ('v1','v2','v3'):
            messages = prepare_messages(fixture('p'), version)
            self.assertIn('Context reaches model', messages[1]['content'])
            self.assertNotIn('ANSWER', str(messages))
            self.assertNotIn('99999', str(messages))
        self.assertNotEqual(prepare_messages(fixture('p'),'v1')[0], prepare_messages(fixture('p'),'v2')[0])

    def test_live_failure_keeps_usage_and_raw_output(self):
        with tempfile.TemporaryDirectory() as root, contextlib.redirect_stdout(io.StringIO()):
            root = Path(root)
            write_json(root/'input.json', fixture('p'))
            destination = run(root/'input.json', root/'runs', engine=FakeEngine(bad=True),
                              prompt_version='v2', raise_on_error=False)
            record = json.loads((destination/'run.json').read_text())
            self.assertEqual(record['status'], 'failed')
            self.assertEqual(record['llm_calls_this_run'], 1)
            self.assertEqual(record['output_tokens'], 100)
            self.assertEqual((destination/'raw_response.txt').read_text(), 'invalid')

    def test_batch_loads_once_selects_train_and_saves_each_result(self):
        with tempfile.TemporaryDirectory() as root, contextlib.redirect_stdout(io.StringIO()):
            root = Path(root)
            (root/'train/inputs').mkdir(parents=True)
            (root/'train/references').mkdir()
            ids = [f'p{i}' for i in range(5)]
            write_json(root/'splits.json', {'splits':{'train':ids}})
            for i, project_id in enumerate(ids):
                raw = fixture(project_id, i+1)
                write_json(root/f'train/inputs/{project_id}_input.json', raw)
                reference = {'project_id':project_id,'record_type':'reference_schedule',
                    'access':'scoring_only','dataset':'ghent_dslib',
                    'data':{'activities':[dict(a, duration_days=1, resources=[]) for a in raw['data']['activities']], 'relations':[]}}
                write_json(root/f'train/references/{project_id}_reference.json', reference)
            self.assertEqual(len(select_projects(root)), 5)
            engine = FakeEngine()
            destination = run_batch(root, root/'runs', engine=engine)
            manifest = json.loads((destination/'batch.json').read_text())
            self.assertEqual(engine.loads, 1)
            self.assertEqual(engine.calls, 5)
            self.assertEqual(manifest['status'], 'completed')
            self.assertEqual(len(manifest['results']), 5)
            self.assertEqual(manifest['unfinished_projects'], [])
            # A resume must perform zero generations for intact completed results.
            second_engine = FakeEngine()
            resumed = run_batch(root,root/'resumes',engine=second_engine,resume_from=destination)
            summary = json.loads((resumed/'batch.json').read_text())
            self.assertEqual(second_engine.calls,0)
            self.assertEqual(second_engine.loads,0)
            self.assertEqual(len(summary['results']),5)
            # A completed status without intact artifacts must not silently trigger reruns.
            first_run = Path(manifest['results'][0]['run_directory'])
            (first_run/'raw_response.txt').write_text('tampered')
            with self.assertRaisesRegex(ValueError,'checksum'):
                run_batch(root,root/'resumes',engine=FakeEngine(),resume_from=destination)
            invalid = fixture('outside')
            write_json(root/'train/inputs/outside_input.json', invalid)
            with self.assertRaisesRegex(ValueError, 'manifest'):
                select_projects(root)

    def test_subprocess_output_and_errors_are_visible_and_logged(self):
        with tempfile.TemporaryDirectory() as root:
            log = Path(root)/'process.log'
            capture = io.StringIO()
            with contextlib.redirect_stdout(capture):
                stream_process([sys.executable,'-u','-c','import sys; print("visible"); print("stderr",file=sys.stderr)'], log)
            self.assertIn('visible',capture.getvalue())
            self.assertIn('stderr',log.read_text())
            with contextlib.redirect_stdout(io.StringIO()), self.assertRaises(subprocess.CalledProcessError):
                stream_process([sys.executable,'-c','raise SystemExit(7)'], log)
