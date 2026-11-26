import json
import tempfile
import unittest
from pathlib import Path

from src.experiments.config import load_config
from src.experiments.pipeline import FAKE_RESPONDERS, chain_fake
from src.experiments.runner import load_project_file, load_projects, run_experiment
from src.generation.baseline import read_json
from src.generation.llm import FakeLLM, RecordingLLM

ROOT = Path(__file__).resolve().parents[1]
CONFIG = ROOT / "configs" / "experiments" / "a_single.json"


def project():
    return load_project_file(ROOT / "examples/synthetic_project.json", ROOT / "examples/synthetic_reference.json")


class RunnerTests(unittest.TestCase):
    def run_a(self, out, responder=chain_fake):
        return run_experiment(load_config(CONFIG), project(), FakeLLM(responder), out, model="fake", split="file", verbose=False)

    def test_single_config_end_to_end_writes_all_artifacts(self):
        with tempfile.TemporaryDirectory() as tmp:
            self.run_a(tmp)
            for name in ("trial.json", "summary.json", "project-results.json"):
                self.assertTrue((Path(tmp) / name).is_file(), name)
            row = read_json(Path(tmp) / "project-results.json")[0]
            self.assertEqual((row["status"], row["llm_calls"]), ("completed", 1))
            self.assertIsNotNone(row["dependency_f1"])
            run_dir = Path(tmp) / "projects" / "synthetic-demo-only"
            for name in ("run.json", "raw_response.txt", "schedule.json", "metrics.json", "evidence.json", "calls/001/call.json"):
                self.assertTrue((run_dir / name).is_file(), name)
            self.assertEqual(read_json(Path(tmp) / "summary.json")["completed"], 1)

    def test_trial_records_code_version(self):
        with tempfile.TemporaryDirectory() as tmp:
            self.run_a(tmp)
            git = read_json(Path(tmp) / "trial.json")["plan"]["git"]
            self.assertTrue(git is None or (len(git["commit"]) == 40 and isinstance(git["dirty"], bool)))

    def test_malformed_output_is_a_failed_project_not_a_crash(self):
        with tempfile.TemporaryDirectory() as tmp:
            self.run_a(tmp, lambda messages: "not json")
            row = read_json(Path(tmp) / "project-results.json")[0]
            self.assertEqual(row["status"], "failed")
            self.assertIn("JSONDecodeError", row["error"])
            self.assertEqual((Path(tmp) / "projects/synthetic-demo-only/raw_response.txt").read_text(), "not json")
            self.assertEqual(read_json(Path(tmp) / "summary.json")["completed"], 0)

    def test_resume_skips_completed_and_refuses_changed_settings(self):
        with tempfile.TemporaryDirectory() as tmp:
            self.run_a(tmp)
            llm = FakeLLM(chain_fake)
            run_experiment(load_config(CONFIG), project(), llm, tmp, model="fake", split="file", verbose=False)
            self.assertEqual(llm.calls, [])  # nothing re-generated
            with self.assertRaisesRegex(ValueError, "Frozen"):
                run_experiment(load_config(CONFIG), project(), FakeLLM(chain_fake), tmp, model="fake", split="file", seed=7, verbose=False)

    def test_resume_tries_unattempted_projects_before_retrying_failures(self):
        from unittest import mock
        from src.experiments import runner
        base = project()[0]
        items = [dict(base, project_id=name) for name in ("p1", "p2", "p3")]
        order, interrupt = [], [True]

        def fake_run_project(item, pipeline, llm, config, seed, root):
            order.append(item["project_id"])
            if item["project_id"] == "p2" and interrupt[0]:
                raise KeyboardInterrupt
            return {"project_id": item["project_id"],
                    "status": "failed" if item["project_id"] == "p1" and interrupt[0] else "completed"}

        with tempfile.TemporaryDirectory() as tmp, mock.patch.object(runner, "run_project", fake_run_project):
            with self.assertRaises(KeyboardInterrupt):
                run_experiment(load_config(CONFIG), items, FakeLLM(chain_fake), tmp, model="fake", split="file", verbose=False)
            order.clear()
            interrupt[0] = False
            run_experiment(load_config(CONFIG), items, FakeLLM(chain_fake), tmp, model="fake", split="file", verbose=False)
        self.assertEqual(order, ["p2", "p3", "p1"])

    def test_cuda_oom_is_a_failed_project_not_a_crash(self):
        def oom(messages):
            raise RuntimeError("CUDA out of memory. Tried to allocate 12.91 GiB")
        with tempfile.TemporaryDirectory() as tmp:
            self.run_a(tmp, oom)
            row = read_json(Path(tmp) / "project-results.json")[0]
            self.assertEqual(row["status"], "failed")
            self.assertIn("OutOfMemoryError", row["error"])

    def test_other_runtime_errors_still_propagate(self):
        def broken(messages):
            raise RuntimeError("driver crashed")
        with tempfile.TemporaryDirectory() as tmp:
            with self.assertRaises(RuntimeError):
                self.run_a(tmp, broken)

    def test_test_split_is_blocked_by_default(self):
        with self.assertRaisesRegex(ValueError, "frozen"):
            load_projects(ROOT, "test")

    def test_recording_llm_totals(self):
        with tempfile.TemporaryDirectory() as tmp:
            rec = RecordingLLM(FakeLLM(["a", "bb"]), tmp)
            rec.generate([{"role": "user", "content": "x"}], {}, 1, role="r1")
            rec.generate([{"role": "user", "content": "y"}], {}, 1, role="r2")
            totals = rec.totals()
            self.assertEqual(totals["llm_calls"], 2)
            self.assertEqual([r["role"] for r in rec.records], ["r1", "r2"])

    def test_every_registered_approach_has_a_fake_responder(self):
        from src.experiments.pipeline import PIPELINES
        self.assertEqual(set(PIPELINES), set(FAKE_RESPONDERS))
        self.assertIn("single", PIPELINES)


if __name__ == "__main__":
    unittest.main()
