import contextlib
import hashlib
import io
import json
from pathlib import Path
import tempfile
import unittest

from test_development import FakeEngine, fixture
from src.generation.baseline import write_json
from src.generation.live_gemma import run, MODEL_ID, MODEL_REVISION, check_template, NON_THINKING_SUFFIX
from src.generation.gemma_smoke import open_smoke, run_smoke


class GemmaFake(FakeEngine):
    def __init__(self, bad=False, eos=True):
        super().__init__(bad)
        self.metadata = {'model_revision':MODEL_REVISION}
        self.eos = eos

    def generate(self, *args):
        text, usage = super().generate(*args)
        usage['ended_with_eos'] = self.eos
        return text, usage


class GemmaTests(unittest.TestCase):
    def test_train_only_before_loading(self):
        for split in ('validation', 'test'):
            with tempfile.TemporaryDirectory() as t:
                root = Path(t); record = fixture('p'); record['split'] = split
                write_json(root/'input.json',record)
                engine = GemmaFake()
                with self.assertRaises(ValueError):
                    run(root/'input.json', root/'runs', engine=engine, evaluation_split=split)
                self.assertEqual(engine.loads,0)
                self.assertFalse((root/'runs').exists())

    def test_identity_prompt_and_invalid_output_preserved_without_reference(self):
        with tempfile.TemporaryDirectory() as t, contextlib.redirect_stdout(io.StringIO()):
            root = Path(t); write_json(root/'input.json',fixture('p'))
            folder = run(root/'input.json', root/'runs', root/'missing-reference.json',
                         engine=GemmaFake(bad=True),raise_on_error=False)
            m = json.loads((folder/'run.json').read_text())
            self.assertEqual((m['model_id'],m['model_label'],m['model_revision']), (MODEL_ID,MODEL_ID,MODEL_REVISION))
            self.assertEqual((m['prompt_version'],m['status'],m['llm_calls_this_run']),('v3','failed',1))
            self.assertIn('JSONDecodeError',m['error'])
            self.assertEqual((folder/'raw_response.txt').read_text(),'invalid')
            self.assertNotIn('reference_sha256',m)
            self.assertEqual(m['generation']['temperature'],0.7)

    def test_incomplete_response_is_not_scored(self):
        with tempfile.TemporaryDirectory() as t, contextlib.redirect_stdout(io.StringIO()):
            root = Path(t); write_json(root/'input.json',fixture('p'))
            folder = run(root/'input.json',root/'runs',root/'missing.json',engine=GemmaFake(eos=False))
            m = json.loads((folder/'run.json').read_text())
            self.assertEqual(m['status'],'incomplete_generation')
            self.assertFalse((folder/'metrics.json').exists())

    def test_template_requires_empty_thought_prefix(self):
        class Tokenizer:
            chat_template = 'test'
            def apply_chat_template(self, messages, **kwargs):
                assert kwargs == dict(tokenize=False, add_generation_prompt=True, enable_thinking=False)
                return self.output
        tok = Tokenizer()
        tok.output = 'system\nuser\n'+NON_THINKING_SUFFIX
        self.assertTrue(check_template(tok)['non_thinking_prefix_verified'])
        for output in ('model\n', '<|think|>'+NON_THINKING_SUFFIX):
            tok.output = output
            with self.assertRaises(ValueError): check_template(tok)

    def dataset(self, root):
        ids=[]; files=[]
        for i,count in enumerate((7,12,18,24,29)):
            pid=f'p{i}'; ids.append(pid)
            record=fixture(pid,count)
            reference=dict(project_id=pid, record_type='reference_schedule',access='scoring_only',dataset='ghent_dslib',
                data=dict(activities=[dict(a,duration_days=1,resources=[]) for a in record['data']['activities']],relations=[]))
            for kind,obj in [('input',record),('reference',reference)]:
                path=root/f'train/{kind}s/{pid}_{kind}.json'
                path.parent.mkdir(parents=True,exist_ok=True); write_json(path,obj)
                files.append(dict(path=path.relative_to(root).as_posix(),sha256=hashlib.sha256(path.read_bytes()).hexdigest()))
        write_json(root/'splits.json',dict(splits={'train':ids},files=files))

    def test_two_projects_one_load_resume_zero_calls_and_tamper_rejected(self):
        with tempfile.TemporaryDirectory() as t,contextlib.redirect_stdout(io.StringIO()):
            root=Path(t); self.dataset(root); engine=GemmaFake()
            state=run_smoke(root,root/'runs',engine)
            self.assertEqual((engine.loads,engine.calls),(1,2))
            self.assertEqual([r['project_id'] for r in state['results']],['p0','p3'])
            self.assertEqual(state['status'],'completed')
            again=GemmaFake(); run_smoke(root,root/'runs',again)
            self.assertEqual((again.loads,again.calls),(0,0))
            path=Path(state['results'][0]['run_directory'])/'raw_response.txt'
            path.write_text('changed')
            with self.assertRaisesRegex(ValueError,'integrity'): open_smoke(root,root/'runs')

    def test_stop_on_failure_and_frozen_plan_rejected(self):
        with tempfile.TemporaryDirectory() as t,contextlib.redirect_stdout(io.StringIO()):
            root=Path(t); self.dataset(root); engine=GemmaFake(bad=True)
            state=run_smoke(root,root/'runs',engine)
            self.assertEqual(engine.calls,1)
            self.assertEqual(len(state['pending']),1)
            again=GemmaFake(); state=run_smoke(root,root/'runs',again)
            self.assertEqual(again.calls,1)  # only the previously unattempted second project
            self.assertEqual(state['status'],'completed_with_failures')
            path=root/'runs/smoke.json'; obj=json.loads(path.read_text())
            obj['plan']['seed']=99; write_json(path,obj)
            with self.assertRaisesRegex(ValueError,'Frozen'): open_smoke(root,root/'runs')
