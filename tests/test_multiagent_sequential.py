import json
import tempfile
import unittest
from pathlib import Path

from src.agents.fakes import role_of, sequential_fake
from src.agents.roles import assemble, parse_dependencies, parse_durations, parse_resources
from src.experiments.config import load_config
from src.experiments.runner import load_project_file, run_experiment
from src.generation.baseline import read_json
from src.generation.llm import FakeLLM

try:
    import langgraph  # noqa: F401
    HAVE_LANGGRAPH = True
except ImportError:
    HAVE_LANGGRAPH = False

ROOT = Path(__file__).resolve().parents[1]
CONFIG = ROOT / "configs/experiments/c1_multiagent_sequential.json"
CTX = {"ids": {"A", "B", "C"}}
VISIBLE = {"project_id": "p", "activities": [{"id": i, "name": f"act {i}"} for i in "ABC"]}


def edge(p, s, t="FS", lag=0.0):
    return {"predecessor": p, "successor": s, "type": t, "lag_days": lag}


class RoleParserTests(unittest.TestCase):
    def test_dependency_parser_rejects_bad_edges(self):
        self.assertEqual(len(parse_dependencies({"dependencies": [edge("A", "B")]}, CTX)), 1)
        for bad in ({"dependencies": [edge("A", "Z")]}, {"dependencies": [edge("A", "B", "XX")]},
                    {"dependencies": [edge("A", "B", lag="1")]}, {"deps": []}):
            with self.assertRaises(ValueError):
                parse_dependencies(bad, CTX)

    def test_duration_and_resource_parsers(self):
        self.assertEqual(parse_durations({"durations": [{"id": "A", "duration_days": 2}, {"id": "Z", "duration_days": 1}]}, CTX), {"A": 2})
        with self.assertRaises(ValueError):
            parse_durations({"durations": [{"id": "A", "duration_days": -1}]}, CTX)
        ok = parse_resources({"resources": [{"id": "A", "resources": [{"name": "crew", "qty": 2}]}, {"id": "B", "resources": None}]}, CTX)
        self.assertEqual(ok["B"], None)
        with self.assertRaises(ValueError):
            parse_resources({"resources": [{"id": "A", "resources": [{"name": "x", "qty": 1}, {"name": "x", "qty": 2}]}]}, CTX)

    def test_assemble_nulls_missing_and_records_notes(self):
        schedule, notes = assemble(VISIBLE, [edge("A", "B"), edge("A", "B")], {"A": 1.0}, {}, dedupe=True)
        self.assertEqual(len(schedule["dependencies"]), 1)
        self.assertEqual(schedule["activities"][1]["duration_days"], None)
        self.assertTrue(any("duplicate" in n for n in notes))
        self.assertTrue(any("duration missing for B" in n for n in notes))


@unittest.skipUnless(HAVE_LANGGRAPH, "langgraph not installed (pip install -r requirements.txt)")
class SequentialPipelineTests(unittest.TestCase):
    def run_config(self, llm, config=None):
        out = tempfile.mkdtemp()
        project = load_project_file(ROOT / "examples/synthetic_project.json", ROOT / "examples/synthetic_reference.json")
        run_experiment(config or load_config(CONFIG), project, llm, out, model="fake", split="file", verbose=False)
        return Path(out), read_json(Path(out) / "project-results.json")[0]

    def test_three_agents_run_in_order_and_cost_is_counted(self):
        llm = FakeLLM(sequential_fake)
        out, row = self.run_config(llm)
        self.assertEqual(row["status"], "completed")
        self.assertEqual(row["llm_calls"], 3)
        self.assertEqual([role_of(m) for m in llm.calls], ["dependency", "duration", "resource"])
        calls = sorted((out / "projects/synthetic-demo-only/calls").glob("*/call.json"))
        self.assertEqual([read_json(c)["role"] for c in calls], ["dependency", "duration", "resource"])
        user = json.loads(llm.calls[1][-1]["content"])
        self.assertIn("dependencies", user)   # duration agent sees the accepted dependency graph

    def test_invalid_agent_output_fails_without_repair(self):
        def bad(messages):
            return json.dumps({"dependencies": [edge("A", "Z")]}) if role_of(messages) == "dependency" else sequential_fake(messages)
        _, row = self.run_config(FakeLLM(bad))
        self.assertEqual(row["status"], "failed")
        self.assertIn("dependency agent", row["error"])
        self.assertEqual(row["llm_calls"], 1)

    def test_incomplete_generation_is_reported_not_parsed(self):
        class Cut(FakeLLM):
            def generate(self, messages, settings, seed, run_dir=None):
                text, usage = super().generate(messages, settings, seed, run_dir)
                return text, dict(usage, ended_with_eos=False, output_tokens=settings["max_new_tokens"])
        _, row = self.run_config(Cut(sequential_fake))
        self.assertEqual(row["status"], "token_limit")

    def test_duplicate_edges_fail_unless_dedupe_enabled(self):
        def dup(messages):
            if role_of(messages) == "dependency":
                return json.dumps({"dependencies": [edge("A", "B"), edge("A", "B")]})
            return sequential_fake(messages)
        _, row = self.run_config(FakeLLM(dup))
        self.assertEqual(row["status"], "failed")
        config = load_config(CONFIG)
        config["params"]["dedupe_exact_duplicates"] = True
        _, row = self.run_config(FakeLLM(dup), config)
        self.assertEqual(row["status"], "completed")
        self.assertEqual(row["predicted_dependencies"], 1)


if __name__ == "__main__":
    unittest.main()
