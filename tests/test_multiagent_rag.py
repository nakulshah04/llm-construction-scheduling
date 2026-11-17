import json
import tempfile
import unittest
from pathlib import Path

from src.agents.evidence import AGENT_NOTE, EvidenceLLM, base_role, visible_for
from src.agents.fakes import role_of
from src.experiments.config import load_config
from src.experiments.runner import load_project_file, run_experiment
from src.generation.baseline import read_json, write_json
from src.generation.llm import FakeLLM, RecordingLLM
from src.retrieval.corpus import load_corpus
from tests.test_retrieval import make_root

try:
    import langgraph  # noqa: F401
    HAVE_LANGGRAPH = True
except ImportError:
    HAVE_LANGGRAPH = False

ROOT = Path(__file__).resolve().parents[1]
SPEC = {"manual_k": 2, "history_k": 1, "fewshot_n": 2, "max_evidence_chars": 8000}


def user(**sections):
    return json.dumps(sections)


PROJECT = {"project_id": "synthetic-demo-only", "project_context": {"scope_summary": "footing works"},
           "activities": [{"id": "A", "name": "Excavate footing"}, {"id": "B", "name": "Place footing concrete"}]}


class EvidenceWrapperTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.passages = load_corpus(make_root(self.tmp.name))
        self.fake = FakeLLM(lambda m: "{}")
        self.recorder = RecordingLLM(self.fake, self.tmp.name + "/run")

    def tearDown(self):
        self.tmp.cleanup()

    def test_roles_get_evidence_per_policy_and_it_is_recorded(self):
        wrapper = EvidenceLLM(self.recorder, self.passages, SPEC)
        wrapper.generate([{"role": "system", "content": "ROLE: dependency\nbase"}, {"role": "user", "content": user(project=PROJECT)}], {}, 1, role="dependency")
        system = self.fake.calls[0][0]["content"]
        self.assertTrue(system.startswith("ROLE: dependency"))          # role marker stays first
        self.assertIn("Retrieved evidence", system)
        self.assertIn(AGENT_NOTE.strip().splitlines()[0], system)
        self.assertTrue(all(r["role"] == "dependency" and r["why"] == "fewshot-similar-schedule" for r in wrapper.rows))
        self.assertIn("Retrieved evidence", self.recorder.records[0]["messages"][0]["content"])  # logged with evidence
        wrapper.generate([{"role": "system", "content": "ROLE: link\nbase"}, {"role": "user", "content": user(project=PROJECT)}], {}, 1, role="link")
        self.assertNotIn("Retrieved evidence", self.fake.calls[1][0]["content"])     # link policy = none

    def test_revision_roles_use_the_base_role_policy_and_group_queries_use_group_activities(self):
        self.assertEqual(base_role("dependency_revision"), "dependency")
        group_user = user(project={"project_id": "p", "activities": [{"id": "Z", "name": "ignored whole-project activity"}]},
                          group={"label": "g", "activities": [{"id": "A", "name": "Excavate footing"}]})
        visible = visible_for([{"role": "system", "content": ""}, {"role": "user", "content": group_user}])
        self.assertEqual([a["id"] for a in visible["activities"]], ["A"])
        wrapper = EvidenceLLM(self.recorder, self.passages, SPEC)
        wrapper.generate([{"role": "system", "content": "ROLE: group\nx"}, {"role": "user", "content": group_user}], {}, 1, role="group")
        self.assertTrue(wrapper.rows)

    def test_totals_and_records_are_delegated(self):
        wrapper = EvidenceLLM(self.recorder, self.passages, SPEC, {"dependency": "none"})
        wrapper.generate([{"role": "system", "content": "s"}, {"role": "user", "content": user(project=PROJECT)}], {}, 1, role="dependency")
        self.assertEqual(wrapper.totals()["llm_calls"], 1)
        self.assertEqual(len(wrapper.records), 1)


@unittest.skipUnless(HAVE_LANGGRAPH, "langgraph not installed (pip install -r requirements.txt)")
class MultiAgentRagPipelineTests(unittest.TestCase):
    def run_config(self, name, n=50):
        config = load_config(ROOT / f"configs/experiments/{name}.json")
        corpus = tempfile.mkdtemp()
        config["retrieval"]["data_root"] = str(make_root(corpus))
        path = Path(tempfile.mkdtemp()) / "p.json"
        write_json(path, {"project_id": "demo", "activities": [{"id": f"A{i:03d}", "name": "Excavate footing" if i % 2 else f"activity {i}", "wbs": f"G{i // 25}"} for i in range(n)]})
        config["params"].update({"target_group_size": 25, "max_group_size": 25} if "hier" in name else {})
        out = tempfile.mkdtemp()
        llm = FakeLLM(__import__("src.experiments.approaches.multiagent_rag", fromlist=["rag_fake"]).rag_fake)
        run_experiment(config, load_project_file(path), llm, out, model="fake", split="file", verbose=False)
        return Path(out), read_json(Path(out) / "project-results.json")[0], llm

    def test_all_three_bases_complete_with_evidence_recorded(self):
        for name, calls in (("d1_rag_sequential", 3), ("d2_rag_orchestrator", 3), ("d3_rag_hierarchical", 3)):
            with self.subTest(name):
                out, row, llm = self.run_config(name)
                self.assertEqual((row["status"], row["llm_calls"]), ("completed", calls))
                self.assertGreater(row["retrieved_count"], 0)
                evidence = read_json(out / "projects/demo/evidence.json")
                self.assertTrue({"role", "chunk_id", "why"} <= set(evidence[0]))
                with_evidence = [m for m in llm.calls if "Retrieved evidence" in m[0]["content"]]
                self.assertGreaterEqual(len(with_evidence), 1)
                self.assertTrue(all(m[0]["content"].startswith("ROLE:") for m in llm.calls))

    def test_misconfiguration_is_rejected(self):
        from src.experiments.pipeline import build_pipeline
        with self.assertRaises(ValueError):
            build_pipeline({"approach": "multiagent_rag", "params": {"base": "debate"}, "retrieval": {}})
        with self.assertRaises(ValueError):
            build_pipeline({"approach": "multiagent_rag", "params": {"base": "sequential"}, "retrieval": None})


if __name__ == "__main__":
    unittest.main()
