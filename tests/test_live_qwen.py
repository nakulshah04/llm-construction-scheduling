import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from src.generation.live_qwen import parse_response, finish, run


class LiveQwenTests(unittest.TestCase):
    def test_json_wrappers_without_repair(self):
        self.assertEqual(parse_response('```json\n{"ok":true}\n```'), {"ok": True})
        for text in ('Explanation {"ok":true}', '{"ok":true} trailing', '{"ok":'):
            with self.assertRaises(ValueError):
                parse_response(text)

    def test_invalid_output_preserved_before_reference_access(self):
        with tempfile.TemporaryDirectory() as root:
            folder = Path(root)
            (folder/'input.json').write_text(json.dumps({"project_id":"test", "activities":[]}))
            with self.assertRaises(ValueError):
                finish(folder, 'not JSON', folder/'reference-must-not-be-read.json')
            self.assertEqual((folder/'raw_response.txt').read_text(), 'not JSON')

    def test_test_inputs_rejected_before_model_loading(self):
        with patch('src.generation.live_qwen.read_json', return_value={"split":"test", "access":"model_input"}):
            with self.assertRaisesRegex(ValueError, 'training inputs'):
                run('test.json', 'unused')

    def test_missing_activities_reported(self):
        with tempfile.TemporaryDirectory() as root:
            folder = Path(root)
            (folder/'input.json').write_text(json.dumps({"project_id":"p", "activities":[{"id":"a","name":"A"}]}))
            finish(folder, json.dumps({"project_id":"p", "activities":[], "dependencies":[]}))
            metrics = json.loads((folder/'metrics.json').read_text())
            self.assertEqual(metrics['input_activity_coverage']['missing_ids'], ['a'])
