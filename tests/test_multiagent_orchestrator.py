import json
import tempfile
import unittest
from pathlib import Path

from src.agents.checks import duplicate_edges, find_cycle, isolated_activities, missing_ids
from src.agents.fakes import role_of, sequential_fake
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
CONFIG = ROOT / "configs/experiments/c2_multiagent_orchestrator.json"


def edge(p, s, t="FS", lag=0.0):
    return {"predecessor": p, "successor": s, "type": t, "lag_days": lag}


def dep_reply(*edges):
    return json.dumps({"dependencies": list(edges)})


def scripted(dependency_replies, other=sequential_fake):
    """Dependency agent answers from a list (last repeats); other roles use the default fake."""
    queue = list(dependency_replies)

    def respond(messages):
        if role_of(messages) == "dependency":
            return queue.pop(0) if len(queue) > 1 else queue[0]
        return other(messages)
    return respond


class CheckTests(unittest.TestCase):
    def test_cycle_duplicates_isolated_missing(self):
        self.assertEqual(find_cycle([edge("A", "B"), edge("B", "C"), edge("C", "A")])[0], "A")
        self.assertIsNone(find_cycle([edge("A", "B"), edge("B", "C")]))
        self.assertIsNotNone(find_cycle([edge("A", "A")]))
        self.assertEqual(duplicate_edges([edge("A", "B"), edge("A", "B"), edge("A", "B", "SS")]), [("A", "B", "FS")])
        self.assertEqual(isolated_activities(["A", "B", "C"], [edge("A", "B")]), ["C"])
        self.assertEqual(missing_ids(["A", "B"], {"A": 1}), ["B"])


@unittest.skipUnless(HAVE_LANGGRAPH, "langgraph not installed (pip install -r requirements.txt)")
class OrchestratorTests(unittest.TestCase):
    def run_config(self, llm, **params):
        config = load_config(CONFIG)
        config["params"].update(params)
        out = tempfile.mkdtemp()
        project = load_project_file(ROOT / "examples/synthetic_project.json", ROOT / "examples/synthetic_reference.json")
        run_experiment(config, project, llm, out, model="fake", split="file", verbose=False)
        return Path(out), read_json(Path(out) / "project-results.json")[0]

    def test_clean_draft_needs_no_revision(self):
        _, row = self.run_config(FakeLLM(sequential_fake))
        self.assertEqual((row["status"], row["llm_calls"], row["repair_rounds"]), ("completed", 3, 0))

    def test_cycle_triggers_targeted_revision_of_dependency_worker_only(self):
        llm = FakeLLM(scripted([dep_reply(edge("A", "B"), edge("B", "C"), edge("C", "A")), dep_reply(edge("A", "B"), edge("B", "C"))]))
        out, row = self.run_config(llm)
        self.assertEqual((row["status"], row["repair_rounds"], row["llm_calls"]), ("completed", 1, 4))
        revision = [m for m in llm.calls if "revision_request" in m[-1]["content"]]
        self.assertEqual(len(revision), 1)
        self.assertEqual(role_of(revision[0]), "dependency")
        request = json.loads(revision[0][-1]["content"])["revision_request"]
        self.assertIn("directed cycle A -> B -> C -> A", request["issues"][0])
        self.assertEqual(len(request["previous_output"]), 3)
        roles = [read_json(c)["role"] for c in sorted((out / "projects/synthetic-demo-only/calls").glob("*/call.json"))]
        self.assertEqual(roles, ["dependency", "duration", "resource", "dependency_revision"])

    def test_unparseable_worker_output_is_revised(self):
        replies = ["this is not json", dep_reply(edge("A", "B"))]
        _, row = self.run_config(FakeLLM(scripted(replies)))
        self.assertEqual((row["status"], row["repair_rounds"]), ("completed", 1))

    def test_unfixed_hard_issue_fails_after_max_rounds(self):
        cyc = dep_reply(edge("A", "B"), edge("B", "A"))
        llm = FakeLLM(scripted([cyc]))
        _, row = self.run_config(llm, max_rounds=2)
        self.assertEqual(row["status"], "failed")
        self.assertIn("Unresolved after revisions", row["error"])
        self.assertEqual(row["llm_calls"], 5)   # 3 drafts + 2 revisions

    def test_soft_issue_is_revised_then_accepted_with_a_note(self):
        _, row = self.run_config(FakeLLM(scripted([dep_reply()])), max_rounds=1)
        self.assertEqual(row["status"], "completed")
        self.assertEqual(row["repair_rounds"], 1)
        self.assertEqual(row["n_violations"], 1)
        self.assertEqual(row["predicted_dependencies"], 0)

    def test_max_rounds_zero_disables_revisions(self):
        _, row = self.run_config(FakeLLM(scripted([dep_reply(edge("A", "B"), edge("B", "A"))])), max_rounds=0)
        self.assertEqual((row["status"], row["llm_calls"]), ("failed", 3))

    def test_incomplete_generation_stops_the_project(self):
        class Cut(FakeLLM):
            def generate(self, messages, settings, seed, run_dir=None):
                text, usage = super().generate(messages, settings, seed, run_dir)
                return text, dict(usage, ended_with_eos=False, output_tokens=settings["max_new_tokens"])
        _, row = self.run_config(Cut(sequential_fake))
        self.assertEqual(row["status"], "token_limit")


if __name__ == "__main__":
    unittest.main()
