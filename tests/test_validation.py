import json
import tempfile
import unittest
from pathlib import Path

from src.agents.fakes import role_of
from src.experiments.config import load_config
from src.experiments.pipeline import chain_fake
from src.experiments.runner import load_project_file, run_experiment
from src.generation.baseline import read_json
from src.generation.llm import FakeLLM
from src.validation import cpsat
from src.validation.checks import capacity_of, validate
from src.validation.repair import apply_patch, parse_patch

try:
    import langgraph  # noqa: F401
    HAVE_LANGGRAPH = True
except ImportError:
    HAVE_LANGGRAPH = False

ROOT = Path(__file__).resolve().parents[1]


def act(i, dur=1.0, resources=None):
    return {"id": i, "name": f"act {i}", "duration_days": dur, "resources": resources}


def edge(p, s, t="FS", lag=0.0):
    return {"predecessor": p, "successor": s, "type": t, "lag_days": lag}


def sched(acts, deps):
    return {"project_id": "synthetic-demo-only", "activities": acts, "dependencies": deps}


def kinds(result):
    return {v["kind"] for v in result["violations"]}


class CheckTests(unittest.TestCase):
    def test_clean_schedule_has_no_violations(self):
        r = validate(sched([act("A"), act("B")], [edge("A", "B")]))
        self.assertEqual((r["violations"], r["timing"]["status"], r["timing"]["makespan_days"]), ([], "ok", 2.0))

    def test_cycle_and_self_loop_are_hard(self):
        r = validate(sched([act("A"), act("B"), act("C")], [edge("A", "B"), edge("B", "C"), edge("C", "A"), edge("B", "B")]))
        self.assertEqual(kinds(r), {"cycle", "self_loop", "temporal_infeasible"})
        cycle = next(v for v in r["violations"] if v["kind"] == "cycle")
        self.assertTrue(cycle["hard"])
        self.assertEqual(set(cycle["ids"]), {"A", "B", "C"})

    def test_positive_loop_is_temporally_infeasible_but_zero_loop_is_only_a_cycle(self):
        r = validate(sched([act("A"), act("B")], [edge("A", "B"), edge("B", "A")]))
        self.assertEqual(kinds(r), {"cycle", "temporal_infeasible"})
        r = validate(sched([act("A"), act("B")], [edge("A", "B", "SS"), edge("B", "A", "SS")]))
        self.assertEqual(kinds(r), {"cycle"})                                   # simultaneous start satisfies both links

    def test_missing_durations_is_soft(self):
        r = validate(sched([act("A", None), act("B")], [edge("A", "B")]))
        self.assertEqual(kinds(r), {"missing_durations"})
        self.assertFalse(r["violations"][0]["hard"])

    def test_capacity_parsing_handles_messy_availability(self):
        self.assertEqual([capacity_of(x) for x in (1, "1 ", "6 people", "4 #4", 2.5, "n/a", None)], [1.0, 1.0, 6.0, 4.0, 2.5, None, None])

    def test_resource_checks_use_pool_and_quantities(self):
        visible = {"resource_pool": [{"name": "crane", "type": "Renewable", "availability": "2 units"}]}
        crane = lambda q: [{"name": "crane", "qty": q}]
        r = validate(sched([act("A", 2.0, crane(3)), act("B", 2.0, crane(2))], []), visible)
        self.assertEqual(kinds(r), {"demand_exceeds_capacity", "peak_over_capacity"})
        r = validate(sched([act("A", 2.0, crane(2)), act("B", 2.0, crane(1))], [edge("A", "B")]), visible)
        self.assertEqual(r["violations"], [])                                  # sequential use stays within capacity
        r = validate(sched([act("A", 2.0, [{"name": "welder", "qty": 1}])], []), visible)
        self.assertEqual(kinds(r), {"unknown_resource"})
        self.assertEqual(validate(sched([act("A", 2.0, crane(9))], []), None)["violations"], [])   # no pool: nothing to check


class PatchTests(unittest.TestCase):
    base = sched([act("A"), act("B"), act("C")], [edge("A", "B"), edge("B", "C"), edge("C", "A")])
    ids = {"ids": {"A", "B", "C"}}

    def patch(self, **over):
        return {**{"remove_dependencies": [], "add_dependencies": [], "set_durations": [], "set_resources": []}, **over}

    def test_apply_patch_fixes_cycle_and_reports_ignored_operations(self):
        patch = parse_patch(self.patch(remove_dependencies=[{"predecessor": "C", "successor": "A", "type": "FS"}, {"predecessor": "X", "successor": "Y", "type": "FS"}],
                                       add_dependencies=[edge("A", "C", "SS", 1.0), edge("A", "B")], set_durations=[{"id": "A", "duration_days": 4}]), self.ids)
        new, notes = apply_patch(self.base, patch)
        self.assertEqual(validate(new)["violations"], [])
        self.assertEqual(new["activities"][0]["duration_days"], 4)
        self.assertTrue(any("missing dependency" in n for n in notes))
        self.assertTrue(any("existing dependency" in n for n in notes))
        self.assertEqual(len(self.base["dependencies"]), 3)                   # input schedule not mutated

    def test_patch_parser_rejects_bad_shapes(self):
        for bad in ({"remove_dependencies": []}, self.patch(add_dependencies=[edge("A", "Z")]), self.patch(add_dependencies=[edge("A", "B", "XX")]),
                    self.patch(set_durations=[{"id": "A", "duration_days": -2}]), self.patch(set_durations=[{"id": "Z", "duration_days": 1}])):
            with self.assertRaises(ValueError):
                parse_patch(bad, self.ids)


@unittest.skipUnless(cpsat.available(), "ortools not installed (pip install -r requirements.txt)")
class CpSatTests(unittest.TestCase):
    def test_resource_constraint_forces_serialization(self):
        # two parallel 3-day jobs needing the same single unit: makespan 6, not 3
        status, value = cpsat.solve_rcpsp({"a": 3, "b": 3}, [], {"a": {"r": 1}, "b": {"r": 1}}, {"r": 1})
        self.assertEqual((status, value), ("optimal", 6.0))
        status, value = cpsat.solve_rcpsp({"a": 3, "b": 3}, [], {"a": {"r": 1}, "b": {"r": 1}}, {"r": 2})
        self.assertEqual(value, 3.0)

    def test_generalized_relations_and_schedule_wrapper(self):
        s = sched([act("A", 2.0), act("B", 2.0)], [edge("A", "B", "SS", 1.0)])
        self.assertEqual(cpsat.schedule_makespan(s, None)["makespan_days"], 3.0)
        self.assertEqual(cpsat.schedule_makespan(sched([act("A", None)], []), None)["status"], "missing_durations")

    def test_matches_psplib_optimal_makespans(self):
        path = ROOT / "data/raw/collected-input/03_validation/psplib-j30_cases.jsonl"
        if not path.is_file():
            self.skipTest("PSPLIB data not present")
        with open(path) as handle:
            cases = [json.loads(next(handle))["data"] for _ in range(3)]
        for d in cases:
            names = [f"r{k}" for k in range(len(d["capacities"]))]
            relations = [(j["id"], s, "FS", 0) for j in d["jobs"] for s in j["successors"]]
            demands = {j["id"]: dict(zip(names, j["demand"])) for j in d["jobs"]}
            status, value = cpsat.solve_rcpsp({j["id"]: j["duration"] for j in d["jobs"]}, relations, demands,
                                              dict(zip(names, d["capacities"])), horizon=d["horizon"], time_limit=30, workers=4)
            self.assertEqual((status, value), ("optimal", float(d["optimal_makespan"])), d["case_id"])


@unittest.skipUnless(HAVE_LANGGRAPH, "langgraph not installed (pip install -r requirements.txt)")
class ValidatedPipelineTests(unittest.TestCase):
    def run_config(self, llm, **params):
        config = load_config(ROOT / "configs/experiments/e4_single_validated_repair.json")
        config["params"].update(params)
        out = tempfile.mkdtemp()
        project = load_project_file(ROOT / "examples/synthetic_project.json", ROOT / "examples/synthetic_reference.json")
        run_experiment(config, project, llm, out, model="fake", split="file", verbose=False)
        return Path(out), read_json(Path(out) / "project-results.json")[0]

    @staticmethod
    def cyclic_then(repair_reply):
        cyclic = json.dumps({"project_id": "synthetic-demo-only", "activities": [
            {"id": i, "name": n, "duration_days": 1.0, "resources": None} for i, n in (("A", "Excavate footing"), ("B", "Place footing concrete"), ("C", "Cure footing concrete"))],
            "dependencies": [edge("A", "B"), edge("B", "C"), edge("C", "A")]})

        def respond(messages):
            return repair_reply(messages) if role_of(messages) == "repair" else cyclic
        return respond

    def test_repair_mode_removes_the_cycle_and_records_everything(self):
        from src.agents.fakes import repair_fake
        out, row = self.run_config(FakeLLM(self.cyclic_then(repair_fake)))
        self.assertEqual((row["status"], row["repair_rounds"], row["llm_calls"]), ("completed", 1, 2))
        self.assertFalse(row["has_directed_cycle"])
        info = read_json(out / "projects/synthetic-demo-only/validation.json")
        self.assertEqual(info["initial"]["kinds"], ["cycle", "temporal_infeasible"])
        self.assertEqual(info["final"]["hard"], 0)
        self.assertTrue(any("repair removed" in n for n in info["patch_notes"]))

    def test_detect_mode_records_violation_without_extra_calls(self):
        out, row = self.run_config(FakeLLM(self.cyclic_then(lambda m: "{}")), mode="detect")
        self.assertEqual((row["status"], row["llm_calls"], row["repair_rounds"]), ("completed", 1, 0))
        self.assertTrue(row["has_directed_cycle"])
        self.assertEqual(row["n_violations"], 2)      # the cycle, and the positive-length loop it implies

    def test_invalid_patch_stops_repair_and_keeps_the_schedule(self):
        out, row = self.run_config(FakeLLM(self.cyclic_then(lambda m: "not json")))
        self.assertEqual((row["status"], row["repair_rounds"]), ("completed", 1))
        self.assertTrue(row["has_directed_cycle"])
        self.assertTrue(any("invalid patch" in n for n in read_json(out / "projects/synthetic-demo-only/run.json")["notes"]))

    def test_round_limit_is_respected(self):
        noop = lambda m: json.dumps({"remove_dependencies": [], "add_dependencies": [], "set_durations": [], "set_resources": []})
        _, row = self.run_config(FakeLLM(self.cyclic_then(noop)), max_rounds=2)
        self.assertEqual((row["repair_rounds"], row["llm_calls"]), (2, 3))

    def test_clean_schedule_costs_no_repair_call(self):
        _, row = self.run_config(FakeLLM(chain_fake))
        self.assertEqual((row["llm_calls"], row["repair_rounds"], row["n_violations"]), (1, 0, 0))

    def test_failed_base_is_passed_through(self):
        _, row = self.run_config(FakeLLM(lambda m: "not json"))
        self.assertEqual(row["status"], "failed")

    def test_format_failure_is_reasked_with_the_error_and_recovered(self):
        state = {"n": 0}

        def respond(messages):
            state["n"] += 1
            return "{not json" if state["n"] == 1 else chain_fake(messages[:2])
        llm = FakeLLM(respond)
        _, row = self.run_config(llm)
        self.assertEqual((row["status"], row["llm_calls"]), ("completed", 2))
        self.assertIn("could not be used", llm.calls[1][-1]["content"])
        self.assertEqual(llm.calls[1][-2]["content"], "{not json")

    def test_format_retries_zero_keeps_the_failure(self):
        _, row = self.run_config(FakeLLM(lambda m: "not json"), format_retries=0)
        self.assertEqual((row["status"], row["llm_calls"]), ("failed", 1))

    def test_format_retries_are_bounded(self):
        _, row = self.run_config(FakeLLM(lambda m: "not json"), format_retries=2)
        self.assertEqual((row["status"], row["llm_calls"]), ("failed", 3))

    def test_misconfiguration(self):
        from src.experiments.pipeline import build_pipeline
        with self.assertRaises(ValueError):
            build_pipeline({"approach": "validated", "params": {"base_approach": "nope"}})
        with self.assertRaises(ValueError):
            build_pipeline({"approach": "validated", "params": {"base_approach": "single", "mode": "fix"}})


if __name__ == "__main__":
    unittest.main()
