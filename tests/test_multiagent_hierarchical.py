import json
import tempfile
import unittest
from pathlib import Path

from src.agents.fakes import hierarchical_fake, role_of
from src.agents.hier_roles import parse_group
from src.agents.partition import partition, split_balanced, top_ancestor
from src.experiments.config import load_config
from src.experiments.runner import run_experiment
from src.generation.baseline import read_json, write_json
from src.generation.llm import FakeLLM

try:
    import langgraph  # noqa: F401
    HAVE_LANGGRAPH = True
except ImportError:
    HAVE_LANGGRAPH = False

ROOT = Path(__file__).resolve().parents[1]
CONFIG = ROOT / "configs/experiments/c3_multiagent_hierarchical.json"


def visible(n, groups=None, wbs=None):
    acts = [{"id": f"A{i:03d}", "name": f"activity {i}"} for i in range(n)]
    for i, a in enumerate(acts):
        if wbs:
            a["wbs"] = wbs(i)
    return {"project_id": "p", "activities": acts, "wbs_groups": groups or []}


class PartitionTests(unittest.TestCase):
    def test_flat_group_is_split_evenly_and_covers_everything(self):
        bins, notes = partition(visible(100, wbs=lambda i: "G01"), target=30, max_size=45)
        self.assertEqual([len(b["ids"]) for b in bins], [34, 34, 32])
        self.assertTrue(any("split into 3" in n for n in notes))

    def test_small_groups_are_packed_up_to_target(self):
        bins, _ = partition(visible(40, wbs=lambda i: f"G{i // 4:02d}"), target=12, max_size=45)
        self.assertEqual([len(b["ids"]) for b in bins], [12, 12, 12, 4])
        self.assertLessEqual(max(len(b["ids"]) for b in bins), 12)

    def test_siblings_under_one_parent_stay_adjacent(self):
        groups = [{"id": "R1", "name": "Zone 1"}, {"id": "R2", "name": "Zone 2"},
                  {"id": "G1", "name": "walls", "parent": "R1"}, {"id": "G2", "name": "walls", "parent": "R2"},
                  {"id": "G3", "name": "roof", "parent": "R1"}]
        order = {0: "G1", 1: "G2", 2: "G3"}
        bins, _ = partition(visible(3, groups, wbs=lambda i: order[i]), target=1, max_size=5)
        self.assertEqual([b["ids"] for b in bins], [["A000"], ["A002"], ["A001"]])   # G1, G3 (same parent) before G2

    def test_unassigned_activities_form_an_ungrouped_bin(self):
        bins, _ = partition(visible(5), target=30)
        self.assertEqual(len(bins), 1)
        self.assertIn("ungrouped", bins[0]["label"])

    def test_helpers(self):
        self.assertEqual(split_balanced(list(range(10)), 4), [[0, 1, 2, 3], [4, 5, 6, 7], [8, 9]])
        self.assertEqual(top_ancestor("c", {"c": "b", "b": "a"}), "a")
        self.assertIn(top_ancestor("x", {"x": "y", "y": "x"}), {"x", "y"})   # parent loops terminate


class GroupParserTests(unittest.TestCase):
    ctx = {"ids": {"A", "B"}, "group_ids": {"A", "B"}}

    def payload(self, **over):
        base = {"dependencies": [{"predecessor": "A", "successor": "B", "type": "FS", "lag_days": 0}],
                "durations": [{"id": "A", "duration_days": 1}, {"id": "B", "duration_days": None}],
                "resources": [{"id": "A", "resources": None}, {"id": "B", "resources": []}]}
        return {**base, **over}

    def test_valid_and_invalid_group_outputs(self):
        self.assertEqual(len(parse_group(self.payload(), self.ctx)["dependencies"]), 1)
        outside = [{"predecessor": "A", "successor": "Z", "type": "FS", "lag_days": 0}]
        with self.assertRaises(ValueError):
            parse_group(self.payload(dependencies=outside), {"ids": {"A", "B", "Z"}, "group_ids": {"A", "B"}})
        dup = self.payload()["dependencies"] * 2
        with self.assertRaisesRegex(ValueError, "duplicate"):
            parse_group(self.payload(dependencies=dup), self.ctx)
        with self.assertRaises(ValueError):
            parse_group({"dependencies": []}, self.ctx)


@unittest.skipUnless(HAVE_LANGGRAPH, "langgraph not installed (pip install -r requirements.txt)")
class HierarchicalPipelineTests(unittest.TestCase):
    def project_file(self, n=50):
        path = Path(tempfile.mkdtemp()) / "project.json"
        write_json(path, {"project_id": "hier-demo", "activities": [{"id": f"A{i:03d}", "name": f"activity {i}", "wbs": f"G{i // 25}"} for i in range(n)]})
        return path

    def run_config(self, llm, n=50, **params):
        from src.experiments.runner import load_project_file
        config = load_config(CONFIG)
        config["params"].update(params)
        out = tempfile.mkdtemp()
        run_experiment(config, load_project_file(self.project_file(n)), llm, out, model="fake", split="file", verbose=False)
        return Path(out), read_json(Path(out) / "project-results.json")[0]

    def test_map_then_link_call_pattern_and_edges(self):
        llm = FakeLLM(hierarchical_fake)
        out, row = self.run_config(llm, target_group_size=25, max_group_size=25)
        self.assertEqual(row["status"], "completed")
        self.assertEqual([role_of(m) for m in llm.calls], ["group", "group", "link"])
        self.assertEqual(row["llm_calls"], 3)
        schedule = read_json(out / "projects/hier-demo/schedule.json")
        self.assertEqual(len(schedule["dependencies"]), 24 + 24 + 1)       # two in-group chains + one cross-group link
        link_user = json.loads(llm.calls[-1][-1]["content"])
        self.assertEqual(len(link_user["groups"]), 2)
        self.assertEqual(link_user["groups"][0]["exits"], ["A024"])

    def test_single_bin_skips_the_linker(self):
        llm = FakeLLM(hierarchical_fake)
        _, row = self.run_config(llm, n=10)
        self.assertEqual(row["llm_calls"], 1)

    def test_group_edge_leaving_its_group_fails_the_project(self):
        def bad(messages):
            if role_of(messages) == "group":
                data = json.loads(messages[-1]["content"])
                first = data["group"]["activities"][0]["id"]
                return json.dumps({"dependencies": [{"predecessor": first, "successor": "A049" if first != "A049" else "A000", "type": "FS", "lag_days": 0}],
                                   "durations": [], "resources": []})
            return hierarchical_fake(messages)
        _, row = self.run_config(FakeLLM(bad), target_group_size=25, max_group_size=25)
        self.assertEqual(row["status"], "failed")
        self.assertIn("group agent", row["error"])

    def test_cross_group_duplicate_is_dropped_with_note_and_cycle_is_flagged(self):
        def respond(messages):
            if role_of(messages) == "link":
                # repeats an in-group edge and closes a loop across the two groups
                return json.dumps({"dependencies": [
                    {"predecessor": "A000", "successor": "A001", "type": "FS", "lag_days": 0},
                    {"predecessor": "A024", "successor": "A025", "type": "FS", "lag_days": 0},
                    {"predecessor": "A049", "successor": "A000", "type": "FS", "lag_days": 0}]})
            return hierarchical_fake(messages)
        out, row = self.run_config(FakeLLM(respond), target_group_size=25, max_group_size=25)
        self.assertEqual(row["status"], "completed")
        self.assertTrue(row["has_directed_cycle"])
        self.assertEqual(row["n_violations"], 1)
        notes = read_json(out / "projects/hier-demo/run.json")["notes"]
        self.assertTrue(any("dropped duplicate" in n for n in notes))

    def test_link_can_be_disabled(self):
        llm = FakeLLM(hierarchical_fake)
        _, row = self.run_config(llm, target_group_size=25, max_group_size=25, link=False)
        self.assertEqual(row["llm_calls"], 2)


if __name__ == "__main__":
    unittest.main()
