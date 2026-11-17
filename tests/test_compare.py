import json
import tempfile
import unittest
from pathlib import Path

from src.evaluation.compare import describe, load_rows, paired
from src.evaluation.consistency import consistency, pair_scores


def row(pid, status="completed", f1=0.5, pred=10, ref=10):
    return {"project_id": pid, "status": status, "dependency_f1": f1 if status == "completed" else None,
            "predicted_dependencies": pred, "reference_dependencies": ref, "has_directed_cycle": False, "input_tokens": 5}


def write_run(root, name, rows, schedules=None):
    folder = Path(root) / name
    folder.mkdir()
    (folder / "project-results.json").write_text(json.dumps(rows))
    for pid, sched in (schedules or {}).items():
        (folder / "projects" / pid).mkdir(parents=True)
        (folder / "projects" / pid / "schedule.json").write_text(json.dumps(sched))
    return folder


def sched(pid, edges, dur=1.0):
    return {"project_id": pid, "activities": [{"id": i, "name": i, "duration_days": dur, "resources": None} for i in "ABC"],
            "dependencies": [{"predecessor": a, "successor": b, "type": "FS", "lag_days": 0} for a, b in edges]}


class CompareTests(unittest.TestCase):
    def test_describe_counts_failures_and_empty(self):
        rows = {"p1": row("p1", f1=0.4), "p2": row("p2", status="failed"), "p3": row("p3", f1=0.0, pred=0, ref=8)}
        d = describe(rows)
        self.assertEqual((d["n"], d["completed"], d["failed"], d["empty_predictions"]), (3, 2, 1, 1))
        self.assertAlmostEqual(d["macro_f1_failures_zero"], 0.4 / 3)

    def test_paired_delta_and_wins(self):
        base = {"p1": row("p1", f1=0.2), "p2": row("p2", f1=0.2), "p3": row("p3", status="failed")}
        other = {"p1": row("p1", f1=0.4), "p2": row("p2", f1=0.2), "p3": row("p3", f1=0.3)}
        p = paired(base, other, bootstrap=200)
        self.assertEqual((p["wins"], p["ties"], p["losses"]), (2, 1, 0))
        self.assertAlmostEqual(p["mean_f1_delta"], (0.2 + 0 + 0.3) / 3)

    def test_load_rows_falls_back_to_trial_json(self):
        with tempfile.TemporaryDirectory() as tmp:
            (Path(tmp) / "trial.json").write_text(json.dumps({"results": [row("p1")]}))
            self.assertIn("p1", load_rows(tmp))

    def test_consistency_identical_and_disjoint(self):
        self.assertEqual(pair_scores(sched("p", [("A", "B")]), sched("p", [("A", "B")])), (1.0, 1.0))
        self.assertEqual(pair_scores(sched("p", [("A", "B")]), sched("p", [("B", "C")]))[0], 0.0)
        with tempfile.TemporaryDirectory() as tmp:
            r1 = write_run(tmp, "s1", [row("p")], {"p": sched("p", [("A", "B")], 2.0)})
            r2 = write_run(tmp, "s2", [row("p")], {"p": sched("p", [("A", "B"), ("B", "C")], 4.0)})
            result = consistency([r1, r2])
            self.assertAlmostEqual(result["p"]["mean_edge_jaccard"], 0.5)
            self.assertGreater(result["p"]["duration_cv"], 0)


if __name__ == "__main__":
    unittest.main()
