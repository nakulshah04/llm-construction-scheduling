import copy
import json
from pathlib import Path
import tempfile
import unittest

from src.evaluation.metrics import evaluate, graph_checks, set_scores
from src.generation.baseline import prepare_messages, read_json, run
from src.generation.schema import project_input, validate_schedule


ROOT = Path(__file__).resolve().parents[1]
EXAMPLES = ROOT / "examples"


class BaselineTests(unittest.TestCase):
    def setUp(self):
        self.project = read_json(EXAMPLES / "synthetic_project.json")
        self.reference = read_json(EXAMPLES / "synthetic_reference.json")
        self.prediction = read_json(EXAMPLES / "synthetic_response.json")

    def test_answer_fields_never_reach_prompt(self):
        self.project["reference"] = self.reference
        self.project["dependencies"] = [{"secret": "gold dependency"}]
        self.project["activities"][0].update(duration_days=12345, resources=["gold resource"],
                                            metadata={"answer": "hidden nested label"})
        user_message = json.loads(prepare_messages(self.project)[1]["content"])
        self.assertEqual(set(user_message), {"project_id", "activities"})
        self.assertEqual(user_message["activities"][0],
                         {"id": "A", "name": "Excavate footing", "wbs": "Foundation"})

    def test_input_ids_are_unique(self):
        self.project["activities"].append(self.project["activities"][0])
        with self.assertRaisesRegex(ValueError, "Duplicate"):
            project_input(self.project)

    def test_synthetic_errors_have_known_scores(self):
        metrics = evaluate(self.prediction, self.reference)
        self.assertEqual(metrics["activities"]["f1"], 1)
        self.assertAlmostEqual(metrics["typed_edges_ignoring_lag"]["f1"], 2/3)
        self.assertAlmostEqual(metrics["duration_mae_days"], 1/3)
        self.assertAlmostEqual(metrics["duration_smape_percent"], 200/21)
        self.assertAlmostEqual(metrics["resource_exact_set_accuracy"], 2/3)

    def test_missing_durations_have_explicit_coverage(self):
        for row in self.prediction["activities"]:
            row["duration_days"] = None
        metrics = evaluate(self.prediction, self.reference)
        self.assertIsNone(metrics["duration_mae_days"])
        self.assertEqual(metrics["duration_prediction_coverage"], 0)
        self.assertEqual(metrics["duration_reference_count"], 3)

    def test_zero_duration_smape_is_zero(self):
        for row in self.reference["activities"]:
            row["duration_days"] = 0
        metrics = evaluate(self.reference, self.reference)
        self.assertEqual(metrics["duration_smape_percent"], 0)

    def test_empty_and_missing_activity_metrics(self):
        self.assertEqual(set_scores(set(), set())["f1"], 1)
        self.prediction["activities"] = []
        self.prediction["dependencies"] = []
        metrics = evaluate(self.prediction, self.reference)
        self.assertEqual(metrics["activities"]["recall"], 0)
        self.assertEqual(metrics["resource_exact_set_accuracy"], 0)
        self.assertEqual(metrics["duration_prediction_coverage"], 0)

    def test_invalid_schema_values_are_rejected(self):
        for duration in (-1, True, float("nan"), float("inf"), "2"):
            with self.subTest(duration=duration):
                invalid = copy.deepcopy(self.reference)
                invalid["activities"][0]["duration_days"] = duration
                with self.assertRaises(ValueError):
                    validate_schedule(invalid)
        self.reference["dependencies"][0]["type"] = []
        with self.assertRaises(ValueError):
            validate_schedule(self.reference)

    def test_unknown_endpoint_and_wrong_project_are_rejected(self):
        with self.assertRaisesRegex(ValueError, "project_id"):
            validate_schedule(self.reference, "different-project")
        self.reference["dependencies"][0]["successor"] = "missing"
        with self.assertRaisesRegex(ValueError, "endpoint"):
            validate_schedule(self.reference)

    def test_cycles_are_reported_without_repair(self):
        self.assertFalse(graph_checks(self.reference)["has_directed_cycle"])
        self.reference["dependencies"].append(
            {"predecessor": "C", "successor": "A", "type": "FS", "lag_days": 0})
        self.assertTrue(graph_checks(self.reference)["has_directed_cycle"])
        self.assertEqual(len(self.reference["dependencies"]), 3)

    def test_replay_preserves_artifacts_and_does_not_claim_live_calls(self):
        with tempfile.TemporaryDirectory() as directory:
            args = dict(response_path=EXAMPLES / "synthetic_response.json",
                        reference_path=EXAMPLES / "synthetic_reference.json",
                        model_label="synthetic-fixture")
            first = run(EXAMPLES / "synthetic_project.json", directory, **args)
            second = run(EXAMPLES / "synthetic_project.json", directory, **args)
            self.assertNotEqual(first, second)
            manifest = read_json(first / "run.json")
            self.assertEqual(manifest["status"], "replayed")
            self.assertEqual(manifest["llm_calls_this_run"], 0)
            self.assertIsNone(manifest["generation_latency_seconds"])
            self.assertEqual((first / "raw_response.txt").read_text(encoding="utf-8"),
                             (EXAMPLES / "synthetic_response.json").read_text(encoding="utf-8"))
            self.assertTrue((first / "metrics.json").is_file())

    def test_invalid_json_keeps_raw_reply_and_failure_record(self):
        with tempfile.TemporaryDirectory() as directory:
            source = Path(directory) / "invalid.txt"
            source.write_text("not JSON", encoding="utf-8")
            output = Path(directory) / "runs"
            with self.assertRaisesRegex(ValueError, "artifacts retained"):
                run(EXAMPLES / "synthetic_project.json", output, response_path=source)
            saved = next(output.iterdir())
            self.assertEqual(read_json(saved / "run.json")["status"], "failed")
            self.assertEqual((saved / "raw_response.txt").read_text(), "not JSON")

    def test_prepare_does_not_read_reference(self):
        with tempfile.TemporaryDirectory() as directory:
            with self.assertRaisesRegex(ValueError, "only used"):
                run(EXAMPLES / "synthetic_project.json", directory,
                    reference_path=Path(directory) / "nonexistent.json")
            saved = run(EXAMPLES / "synthetic_project.json", directory)
            self.assertEqual(read_json(saved / "run.json")["status"], "prepared")
            self.assertFalse((saved / "schedule.json").exists())


if __name__ == "__main__":
    unittest.main()
