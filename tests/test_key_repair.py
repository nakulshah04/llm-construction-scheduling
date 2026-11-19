import json
import tempfile
import unittest
from pathlib import Path

from src.experiments.config import load_config
from src.experiments.pipeline import chain_fake, parse_schedule, repair_dependency_keys
from src.experiments.runner import load_project_file, run_experiment
from src.generation.baseline import read_json
from src.generation.llm import FakeLLM
from src.generation.schema import project_input

ROOT = Path(__file__).resolve().parents[1]
CONFIG = ROOT / "configs" / "experiments" / "a_single.json"


def edge(**keys):
    return dict({"successor": "A2", "type": "FS", "lag_days": 0.0}, **keys)


def garbled(messages, key="prede서cessor"):
    """chain_fake's schedule with the first dependency's predecessor key garbled the way Gemma does it."""
    data = json.loads(chain_fake(messages))
    first = data["dependencies"][0]
    first[key] = first.pop("predecessor")
    return json.dumps(data, ensure_ascii=False)


class KeyRepairTests(unittest.TestCase):
    def test_repairs_the_observed_forms_and_records_them(self):
        for key in ("prede서", "prede서cessor", "predezecessor"):
            data = {"dependencies": [edge(predecessor="A0"), edge(**{key: "A1"})]}
            notes = repair_dependency_keys(data)
            self.assertEqual(data["dependencies"][1], edge(predecessor="A1"))
            self.assertEqual(notes, [f"dependency 1: garbled key {key!r} read as 'predecessor'"])

    def test_leaves_everything_else_for_the_schema_check(self):
        cases = [edge(**{"pr서": "A1"}),                          # fewer than 4 ASCII characters
                 edge(**{"source": "A1"}),                        # not the start of the missing key
                 edge(**{"predexyzcessor": "A1"}),                # stray run longer than 2 characters
                 edge(**{"prXedecessor": "A1"}),                  # stray character before the 5th
                 {"prede서": "A1", "type": "FS", "lag_days": 0},    # two keys missing
                 edge(predecessor="A1", note="x"),                # nothing missing
                 edge(**{"prede서": "A1", "extra": 1})]           # two unknown keys
        for case in cases:
            data = {"dependencies": [dict(case)]}
            self.assertEqual(repair_dependency_keys(data), [])
            self.assertEqual(data["dependencies"][0], case)
        self.assertEqual(repair_dependency_keys({"dependencies": "none"}), [])
        self.assertEqual(repair_dependency_keys([]), [])

    def test_parse_schedule_without_garbling_adds_no_note(self):
        visible = project_input(load_project_file(ROOT / "examples/synthetic_project.json")[0]["record"])
        messages = [{"role": "user", "content": json.dumps(visible)}]
        raw = chain_fake(messages)
        notes = []
        self.assertTrue(parse_schedule(raw, json.loads(raw)["project_id"], notes)["dependencies"])
        self.assertEqual(notes, [])

    def test_two_argument_callers_stay_strict(self):
        visible = project_input(load_project_file(ROOT / "examples/synthetic_project.json")[0]["record"])
        messages = [{"role": "user", "content": json.dumps(visible)}]
        clean = chain_fake(messages)
        self.assertTrue(parse_schedule(clean, visible["project_id"])["dependencies"])
        with self.assertRaisesRegex(ValueError, "Each dependency requires"):
            parse_schedule(garbled(messages), visible["project_id"])

    def test_runner_completes_a_garbled_project_and_keeps_the_note(self):
        project = load_project_file(ROOT / "examples/synthetic_project.json", ROOT / "examples/synthetic_reference.json")
        with tempfile.TemporaryDirectory() as tmp:
            run_experiment(load_config(CONFIG), project, FakeLLM(garbled), tmp, model="fake", split="file", verbose=False)
            row = read_json(Path(tmp) / "project-results.json")[0]
            self.assertEqual(row["status"], "completed")
            notes = read_json(Path(tmp) / "projects" / row["project_id"] / "run.json")["notes"]
            self.assertEqual(notes, ["dependency 0: garbled key 'prede서cessor' read as 'predecessor'"])
            with tempfile.TemporaryDirectory() as clean:
                run_experiment(load_config(CONFIG), project, FakeLLM(chain_fake), clean, model="fake", split="file", verbose=False)
                self.assertEqual(read_json(Path(clean) / "project-results.json")[0]["dependency_f1"], row["dependency_f1"])

    def test_a_still_broken_key_still_fails(self):
        project = load_project_file(ROOT / "examples/synthetic_project.json", ROOT / "examples/synthetic_reference.json")
        with tempfile.TemporaryDirectory() as tmp:
            run_experiment(load_config(CONFIG), project, FakeLLM(lambda m: garbled(m, "source")), tmp,
                           model="fake", split="file", verbose=False)
            row = read_json(Path(tmp) / "project-results.json")[0]
            self.assertEqual(row["status"], "failed")
            self.assertIn("Each dependency requires", row["error"])


if __name__ == "__main__":
    unittest.main()
