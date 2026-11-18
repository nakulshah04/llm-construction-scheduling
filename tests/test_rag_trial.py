"""End-to-end dry run of the configuration (b) trial on the real split package, fake model.

Skipped unless RAG_TEST_DATA_ROOT points at a split package (``07_test-train``). It
builds evidence with fake retrieval models, freezes the plan, runs all 23 validation
projects through the real prompt, scoring and summary code with a fake engine, then
checks resume, the preflight stop, the interrupted-attempt rule and the test-split guard.
"""
import json
import os
import shutil
import tempfile
import unittest
from pathlib import Path

from src.generation import rag_validation_trial as trial
from src.generation.live_gemma import MODEL_REVISION
from src.retrieval.corpus import load_corpus
from src.retrieval.hybrid import HybridRetriever
from test_rag import FakeEmbedder, FakeReranker

DATA = os.environ.get('RAG_TEST_DATA_ROOT')


def counter():
    count = lambda text: len(text) // 4 + 1
    prompt_tokens = lambda messages: sum(count(m['content']) for m in messages) + 20
    return count, prompt_tokens


class FakeEngine:
    def __init__(self, empty_first=False):
        self.metadata, self.calls, self.empty_first = {}, [], empty_first

    def load(self):
        self.metadata = dict(model_revision=MODEL_REVISION, gpu='fake')

    def generate(self, messages, settings, seed, run_dir):
        visible = json.loads((Path(run_dir) / 'input.json').read_text(encoding='utf-8'))
        self.calls.append(visible['project_id'])
        assert 'Retrieved passages' in messages[1]['content']
        if self.empty_first and len(self.calls) == 1:
            return '', dict(input_tokens=10, output_tokens=0, generation_latency_seconds=0.1, ended_with_eos=True)
        ids = [a['id'] for a in visible['activities']]
        schedule = dict(project_id=visible['project_id'],
                        activities=[dict(id=a['id'], name=a['name'], duration_days=2.0, resources=None)
                                    for a in visible['activities']],
                        dependencies=[dict(predecessor=a, successor=b, type='FS', lag_days=0.0)
                                      for a, b in zip(ids, ids[1:])])
        return json.dumps(schedule), dict(input_tokens=100, output_tokens=50, generation_latency_seconds=0.1,
                                          ended_with_eos=True)


@unittest.skipUnless(DATA, 'set RAG_TEST_DATA_ROOT to a split package to run the end-to-end dry run')
class TrialDryRun(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp())
        passages, _ = load_corpus(DATA)
        self.retriever = HybridRetriever(passages, FakeEmbedder(), FakeReranker())

    def tearDown(self):
        shutil.rmtree(self.tmp, ignore_errors=True)

    def build(self, out):
        return trial.build_evidence(DATA, out, retriever=self.retriever, counter=counter())

    def test_full_dry_run_resume_and_guards(self):
        out = self.tmp / 'run'
        path = self.build(out)
        evidence = json.loads(path.read_text(encoding='utf-8'))
        self.assertEqual(len(evidence['projects']), 23)
        validation = set(json.loads((Path(DATA) / 'splits.json').read_text(encoding='utf-8-sig'))['splits']['validation'])
        for pid, item in evidence['projects'].items():
            self.assertTrue(item['passages'])
            self.assertLessEqual(item['used_tokens'], item['budget_tokens'])
            for p in item['passages']:   # no validation project's schedule can ever be evidence
                self.assertFalse(any(p['chunk_id'].startswith('hist_' + v.split('_', 1)[1]) for v in validation))
        frozen = path.read_bytes()
        self.build(out)                  # a second build never rewrites frozen evidence
        self.assertEqual(path.read_bytes(), frozen)

        engine = FakeEngine()
        state = trial.run_trial(DATA, out, session_seconds=57600, engine=engine)
        self.assertEqual(state['status'], 'completed')
        self.assertEqual(len(engine.calls), 23)
        self.assertEqual(len(set(engine.calls)), 23)
        summary = json.loads((out / 'summary.json').read_text(encoding='utf-8'))
        self.assertEqual((summary['completed'], summary['pending']), (23, 0))
        order = [p['activity_count'] for p in state['plan']['projects']]
        self.assertEqual(order, sorted(order))
        self.assertFalse(any('/test/' in p['input'] or '/test/' in p['reference'] for p in state['plan']['projects']))

        again = FakeEngine()             # resume: nothing left, the model is not even loaded
        trial.run_trial(DATA, out, session_seconds=57600, engine=again)
        self.assertEqual(again.calls, [])
        self.assertEqual(again.metadata, {})

    def test_preflight_stops_on_empty_output(self):
        out = self.tmp / 'pre'
        self.build(out)
        with self.assertRaises(SystemExit) as stop:
            trial.run_trial(DATA, out, session_seconds=57600, engine=FakeEngine(empty_first=True))
        self.assertEqual(stop.exception.code, trial.PREFLIGHT_EXIT)

    def test_interrupted_attempt_without_output_is_retried_once(self):
        out = self.tmp / 'int'
        self.build(out)
        state = trial.open_trial(DATA, out)
        first = state['plan']['projects'][0]
        folder = out / 'projects' / '20260101T000000Z-deadbeef'
        folder.mkdir(parents=True)
        (folder / 'run.json').write_text(json.dumps(dict(
            project_id=first['project_id'], status='generating', model_id=trial.MODEL_ID,
            prompt_version=trial.PROMPT_VERSION, seed=42, evaluation_split='validation',
            input_sha256=first['input_sha256'], prompt_sha256=first['prompt_sha256'],
            generation={**trial.SAMPLING, 'max_new_tokens': first['max_new_tokens'], 'max_time': first['max_seconds']})),
            encoding='utf-8')
        state = trial.open_trial(DATA, out)
        self.assertEqual(state['set_aside'], [first['project_id']])
        self.assertTrue((out / 'projects' / 'interrupted-20260101T000000Z-deadbeef').is_dir())
        self.assertEqual(state['results'], [])

    def test_test_inputs_are_refused(self):
        out = self.tmp / 'guard'
        self.build(out)
        state = trial.open_trial(DATA, out)
        item = dict(state['plan']['projects'][0])
        test_inputs = sorted((Path(DATA) / 'test/inputs').glob('*.json'))
        item['input'] = test_inputs[0].relative_to(DATA).as_posix()
        with self.assertRaises(ValueError):
            trial.run_project(item, DATA, out, [], engine=FakeEngine())


if __name__ == '__main__':
    unittest.main()
