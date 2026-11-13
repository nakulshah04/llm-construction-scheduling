import contextlib
import io
import json
from pathlib import Path
import tempfile
import unittest

from test_development import FakeEngine, fixture
import test_gemma
from src.generation.baseline import write_json
from src.generation.live_gpt_oss import (run, MODEL_ID, MODEL_REVISION, QUANTIZATION,
    extract_final, START, END, MESSAGE, CHANNEL, RETURN, CALL, EOT)
from src.generation.gpt_oss_smoke import run_smoke, open_smoke


class GptFake(FakeEngine):
    def __init__(self,bad=False,eos=True,format_error=False):
        super().__init__(bad)
        self.metadata={'model_revision':MODEL_REVISION}
        self.eos=eos
        self.format_error=format_error

    def generate(self,*args):
        text,usage=super().generate(*args)
        usage['ended_with_eos']=self.eos
        if self.format_error: usage['response_format_error']='Malformed Harmony header'
        return text,usage


class GptOssTests(unittest.TestCase):
    def test_final_channel_only_and_token_counts(self):
        decode=lambda ids:''.join({1:'analysis',2:'assistant',3:'final',4:'private synthetic text',5:'{"ok":true}'}[t] for t in ids)
        tokens=[CHANNEL,1,MESSAGE,4,END,START,2,CHANNEL,3,MESSAGE,5,RETURN]
        final,counts=extract_final(tokens,decode)
        self.assertEqual(final,'{"ok":true}')
        self.assertEqual(counts,dict(reasoning_tokens=1,final_answer_tokens=1))
        self.assertEqual(extract_final([CHANNEL,3,MESSAGE,5,RETURN],decode)[0],final)

    def test_partial_tool_other_role_multiple_final_and_malformed_rejected(self):
        decode=lambda ids:''.join({1:'analysis',2:'assistant',3:'final',4:'text',5:'{}',6:'user',7:'assistant to=python'}[t] for t in ids)
        final=[CHANNEL,3,MESSAGE,5,RETURN]
        cases=[final[:-1],final[:-1]+[CALL],final[:-1]+[EOT],
            [CHANNEL,1,MESSAGE,4,END],final+final,
            [CHANNEL,1,MESSAGE,4,END,START,6,CHANNEL,3,MESSAGE,5,RETURN],
            [CHANNEL,1,MESSAGE,4,END,START,7,CHANNEL,3,MESSAGE,5,RETURN],
            [CHANNEL,1,CHANNEL,3,MESSAGE,5,RETURN],[5,RETURN]]
        for tokens in cases:
            with self.subTest(tokens=tokens),self.assertRaises(ValueError): extract_final(tokens,decode)

    def test_train_only_rejects_validation_and_test_before_load(self):
        for split in ('validation','test'):
            with tempfile.TemporaryDirectory() as t:
                root=Path(t); record=fixture('p'); record['split']=split
                write_json(root/'input.json',record); engine=GptFake()
                with self.assertRaises(ValueError): run(root/'input.json',root/'runs',engine=engine,evaluation_split=split)
                self.assertEqual(engine.loads,0)

    def test_manifest_differences_and_usage_preserved_on_invalid_json(self):
        with tempfile.TemporaryDirectory() as t,contextlib.redirect_stdout(io.StringIO()):
            root=Path(t); write_json(root/'input.json',fixture('p'))
            folder=run(root/'input.json',root/'runs',root/'missing-reference.json',engine=GptFake(bad=True),raise_on_error=False)
            m=json.loads((folder/'run.json').read_text())
            self.assertEqual((m['model_id'],m['model_revision']),(MODEL_ID,MODEL_REVISION))
            self.assertEqual(m['quantization'],QUANTIZATION)
            self.assertEqual(m['reasoning_effort'],'low')
            self.assertIsNone(m['enable_thinking'])
            self.assertEqual((m['status'],m['output_tokens']),('failed',100))
            self.assertIn('JSONDecodeError',m['error'])
            self.assertEqual((folder/'raw_response.txt').read_text(),'invalid')
            self.assertNotIn('reference_sha256',m)

    def test_no_scoring_for_incomplete_or_malformed_harmony_even_with_json_body(self):
        for engine,expected in [(GptFake(eos=False),'incomplete_generation'),(GptFake(format_error=True),'failed')]:
            with tempfile.TemporaryDirectory() as t,contextlib.redirect_stdout(io.StringIO()):
                root=Path(t); write_json(root/'input.json',fixture('p'))
                folder=run(root/'input.json',root/'runs',root/'missing.json',engine=engine,raise_on_error=False)
                self.assertEqual(json.loads((folder/'run.json').read_text())['status'],expected)
                self.assertFalse((folder/'metrics.json').exists())

    def test_smoke_loads_once_and_resume_does_not_repeat_or_load(self):
        with tempfile.TemporaryDirectory() as t,contextlib.redirect_stdout(io.StringIO()):
            root=Path(t); test_gemma.GemmaTests().dataset(root); engine=GptFake()
            state=run_smoke(root,root/'runs',engine)
            self.assertEqual((engine.loads,engine.calls),(1,2))
            self.assertEqual([p['max_new_tokens'] for p in state['plan']['projects']],[4096,8192])
            again=GptFake(); run_smoke(root,root/'runs',again)
            self.assertEqual((again.loads,again.calls),(0,0))
            path=Path(state['results'][0]['run_directory'])/'raw_response.txt'; path.write_text('tampered')
            with self.assertRaisesRegex(ValueError,'integrity'): open_smoke(root,root/'runs')

    def test_stop_after_failure_and_detect_reasoning_setting_mismatch(self):
        with tempfile.TemporaryDirectory() as t,contextlib.redirect_stdout(io.StringIO()):
            root=Path(t); test_gemma.GemmaTests().dataset(root); engine=GptFake(bad=True)
            state=run_smoke(root,root/'runs',engine)
            self.assertEqual((engine.calls,len(state['pending'])),(1,1))
            path=Path(state['results'][0]['run_directory'])/'run.json'
            m=json.loads(path.read_text()); m['reasoning_effort']='high'; write_json(path,m)
            with self.assertRaisesRegex(ValueError,'identity'): open_smoke(root,root/'runs')
