import contextlib
import io
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import test_gemma
from test_gpt_oss import GptFake
from test_development import fixture
from src.generation.baseline import write_json, prepare_messages, PROMPTS
from src.generation.gpt_oss_repair import RepairEngine, PROMPT_VERSION, PREFILL_CHUNK_SIZE, EOT
from src.generation.live_gpt_oss_repair import run
from src.generation.gpt_oss_repair_smoke import run_smoke, open_smoke


class RepairFake(GptFake):
    def __init__(self, *, nulls=False, fatal=False, probe_fails=False):
        super().__init__()
        self.nulls=nulls;self.fatal=fatal;self.probe_fails=probe_fails
        self.probes=0

    def memory_probe(self):
        self.probes+=1
        self.load()
        if self.probe_fails:raise RuntimeError('synthetic memory failure')
        return dict(status='passed')

    def generate(self,*args):
        if self.fatal:raise RuntimeError('simulated CUDA OOM')
        raw,usage=super().generate(*args)
        data=json.loads(raw)
        if not self.nulls:
            for row in data['activities']:row['duration_days']=2
        return json.dumps(data),usage


class RepairTests(unittest.TestCase):
    def test_prompt_is_separate_and_inputs_still_hide_labels(self):
        self.assertIn('use null when there is no defensible estimate',PROMPTS['v3'])
        self.assertNotEqual(PROMPTS[PROMPT_VERSION],PROMPTS['v3'])
        messages=prepare_messages(fixture('p'),PROMPT_VERSION)
        self.assertNotIn('ANSWER',str(messages));self.assertNotIn('99999',str(messages))
        self.assertIn('Missing exact quantities',messages[0]['content'])

    def test_explicit_engine_controls_without_model_load(self):
        engine=RepairEngine()
        engine.metadata={'generation_overrides':{'eos_token_id':[200002,200012,199999]}}
        with patch('src.generation.live_gpt_oss.GptOssEngine.load'):
            engine.load()
        self.assertEqual(engine.metadata['generation_overrides']['prefill_chunk_size'],512)
        self.assertEqual(engine.metadata['generation_overrides']['suppress_tokens'],[EOT])
        self.assertEqual(engine.metadata['generation_overrides']['cache_implementation'],'dynamic')

    def test_test_and_validation_splits_stay_locked(self):
        with tempfile.TemporaryDirectory() as t:
            root=Path(t)
            for split in ('test','validation'):
                record=fixture('p');record['split']=split;write_json(root/'input.json',record)
                engine=RepairFake()
                with self.assertRaises(ValueError):run(root/'input.json',root/'runs',engine=engine,evaluation_split=split)
                self.assertEqual(engine.loads,0)

    def test_resume_does_not_repeat_smoke_or_memory_probe(self):
        with tempfile.TemporaryDirectory() as t,contextlib.redirect_stdout(io.StringIO()):
            root=Path(t);test_gemma.GemmaTests().dataset(root)
            engine=RepairFake();state=run_smoke(root,root/'runs',engine)
            self.assertEqual((engine.calls,engine.probes),(2,1))
            again=RepairFake();run_smoke(root,root/'runs',again)
            self.assertEqual((again.calls,again.probes,again.loads),(0,0,0))
            self.assertEqual(state['plan']['prompt_version'],PROMPT_VERSION)

    def test_null_duration_output_stops_pilot_early(self):
        with tempfile.TemporaryDirectory() as t,contextlib.redirect_stdout(io.StringIO()):
            root=Path(t);test_gemma.GemmaTests().dataset(root)
            engine=RepairFake(nulls=True);state=run_smoke(root,root/'runs',engine)
            self.assertEqual(engine.calls,1)
            self.assertEqual(len(state['pending']),1)

    def test_fatal_exception_reconciles_saved_attempt(self):
        with tempfile.TemporaryDirectory() as t,contextlib.redirect_stdout(io.StringIO()):
            root=Path(t);test_gemma.GemmaTests().dataset(root)
            with self.assertRaisesRegex(RuntimeError,'OOM'):
                run_smoke(root,root/'runs',RepairFake(fatal=True))
            state=json.loads((root/'runs/smoke.json').read_text())
            self.assertEqual((len(state['results']),len(state['pending'])),(1,1))
            self.assertEqual(state['results'][0]['status'],'failed')

    def test_failed_memory_probe_never_attempts_dataset_projects(self):
        with tempfile.TemporaryDirectory() as t,contextlib.redirect_stdout(io.StringIO()):
            root=Path(t);test_gemma.GemmaTests().dataset(root);engine=RepairFake(probe_fails=True)
            with self.assertRaisesRegex(RuntimeError,'memory failure'):run_smoke(root,root/'runs',engine)
            self.assertEqual(engine.calls,0)
            state=open_smoke(root,root/'runs')
            self.assertEqual(len(state['pending']),2)
            self.assertEqual(json.loads((root/'runs/memory-probe.json').read_text())['status'],'failed')
