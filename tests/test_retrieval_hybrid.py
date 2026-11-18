"""Config b4 (hybrid retrieval) with small deterministic fakes for the embedder and reranker (no torch, no models)."""
import json
import re
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from src.experiments.config import load_config
from src.experiments.pipeline import chain_fake
from src.experiments.runner import load_project_file, run_experiment
from src.generation.baseline import read_json
from src.generation.llm import FakeLLM
from src.retrieval.corpus import Passage, load_corpus
from src.retrieval.hybrid import (HybridRetriever, WINDOW_CHARS, activity_queries, rrf, source_chunk, split_history,
                                  split_text, to_windows)
from src.retrieval.retriever import build_retriever

ROOT = Path(__file__).resolve().parents[1]


def words(text):
    return set(re.findall(r"[a-z]+", text.lower()))


class FakeEmbedder:
    """Bag-of-words 'vectors' ranked by Jaccard similarity."""

    def encode(self, texts, query=False):
        return [words(t) for t in texts]

    def top(self, query_vectors, passage_vectors, k):
        out = []
        for q in query_vectors:
            sims = [len(q & p) / (len(q | p) or 1) for p in passage_vectors]
            out.append(sorted(range(len(sims)), key=lambda i: (-sims[i], i))[:k])
        return out


class FakeReranker:
    def score(self, pairs):
        return [float(len(words(q) & words(p))) for q, p in pairs]


MANUAL = ("Formwork for concrete footings is erected after excavation and before the reinforcement is placed. "
          "Concrete is poured once the reinforcement has been inspected, then cured for several days before backfill. ") * 12
SHORT_MANUAL = "Chapter 3 page header"


def history_text(names):
    lines = [f"- {n} | 2 d | after: {names[i - 1]} (FS)" if i else f"- {n} | 2 d | after: start" for i, n in enumerate(names)]
    return "Project: house\nSubtype: residential\n" + "\n".join(lines)


def passages():
    long_history = [f"Footing activity number {i} with concrete" for i in range(60)]
    return [Passage("m1", "manual", title="Concrete", section="Footings", text=MANUAL),
            Passage("m2", "manual", title="Header", text=SHORT_MANUAL),
            Passage("hist_T1_000", "historical_schedule", project_id="ghent_T1",
                    text=history_text(["Excavate footing", "Place footing concrete", "Cure footing concrete"])),
            Passage("hist_T2_000", "historical_schedule", project_id="ghent_T2", text=history_text(long_history)),
            Passage("hist_OWN_000", "historical_schedule", project_id="ghent_OWN",
                    text=history_text(["Excavate footing", "Place footing concrete", "Cure footing concrete"]))]


VISIBLE = {"project_id": "ghent_OWN",
           "wbs_groups": [{"id": "F", "name": "Foundations"}, {"id": "W", "name": "Walls"}],
           "activities": [{"id": "A", "name": "Excavate footing", "wbs": "F"},
                          {"id": "B", "name": "Place footing concrete", "wbs": "F"},
                          {"id": "C", "name": "Build masonry wall", "wbs": "W"}]}


class WindowTests(unittest.TestCase):
    def test_manual_windows_are_bounded_and_overlap(self):
        parts = split_text(MANUAL)
        self.assertGreater(len(parts), 1)
        self.assertTrue(all(len(p) <= WINDOW_CHARS for p in parts))
        self.assertEqual(split_text("short text"), ["short text"])

    def test_history_windows_keep_header_and_cut_between_lines(self):
        text = history_text([f"Activity {i} with a fairly long descriptive name" for i in range(80)])
        parts = split_history(text)
        self.assertGreater(len(parts), 1)
        for part in parts:
            self.assertTrue(part.startswith("Project: house\nSubtype: residential\n"))
            self.assertTrue(all(line.startswith("- ") for line in part.splitlines()[2:]))
        body = [line for part in parts for line in part.splitlines()[2:]]
        self.assertEqual(body, [line for line in text.splitlines() if line.startswith("- ")])

    def test_short_manuals_are_dropped_and_ids_point_to_their_chunk(self):
        windows = to_windows(passages())
        self.assertNotIn("m2", {source_chunk(w) for w in windows})
        self.assertTrue(all("#" in w.chunk_id for w in windows))
        self.assertEqual({source_chunk(w) for w in windows}, {"m1", "hist_T1_000", "hist_T2_000", "hist_OWN_000"})

    def test_rrf_prefers_items_ranked_by_both_lists(self):
        self.assertEqual(rrf([[1, 2, 3], [3, 1]], 60)[:2], [1, 3])

    def test_queries_name_the_work_package(self):
        self.assertEqual(activity_queries(VISIBLE)[0], ("F", "Excavate footing. Work package: Foundations."))
        self.assertEqual(activity_queries({"activities": [{"id": "A", "name": " Dig "}]}), [(None, "Dig")])


class RetrieverTests(unittest.TestCase):
    def setUp(self):
        self.retriever = HybridRetriever(passages(), FakeEmbedder(), FakeReranker())

    def test_own_project_history_is_never_retrieved(self):
        hits = self.retriever.retrieve(VISIBLE)
        self.assertTrue(hits)
        self.assertNotIn("ghent_OWN", {h.passage.project_id for h in hits})
        self.assertIn("hist_T1_000", {source_chunk(h.passage) for h in hits})

    def test_at_most_two_windows_per_chunk_and_deterministic(self):
        hits = self.retriever.retrieve(VISIBLE)
        counts = {}
        for h in hits:
            counts[source_chunk(h.passage)] = counts.get(source_chunk(h.passage), 0) + 1
        self.assertLessEqual(max(counts.values()), 2)
        again = HybridRetriever(passages(), FakeEmbedder(), FakeReranker()).retrieve(VISIBLE)
        self.assertEqual([h.passage.chunk_id for h in hits], [h.passage.chunk_id for h in again])

    def test_groups_take_turns(self):
        hits = self.retriever.retrieve(VISIBLE)
        whys = [h.why for h in hits]
        self.assertEqual(whys[0], "hybrid-wbs:F")
        self.assertIn("hybrid-wbs:W", whys[:2])

    def test_hit_cap(self):
        capped = HybridRetriever(passages(), FakeEmbedder(), FakeReranker(), {"max_hits": 1})
        self.assertEqual(len(capped.retrieve(VISIBLE)), 1)


class ConfigTests(unittest.TestCase):
    def test_b4_end_to_end_with_fakes_records_evidence(self):
        with tempfile.TemporaryDirectory() as tmp, tempfile.TemporaryDirectory() as out:
            root = Path(tmp)
            (root / "retrieval").mkdir()
            (root / "splits.json").write_text(json.dumps({"splits": {"train": ["ghent_T1"], "validation": [], "test": []}}))
            manual = {"record_id": "m1", "access": "retrieval_corpus", "configs": ["b"],
                      "data": {"chunk_id": "m1", "kind": "manual", "title": "Concrete", "section": "Footings", "text": MANUAL}}
            hist = {"record_id": "h1", "access": "retrieval_corpus", "configs": ["b"],
                    "data": {"chunk_id": "hist_T1_000", "kind": "historical_schedule", "project_id": "ghent_T1",
                             "text": history_text(["Excavate footing", "Place footing concrete"])}}
            (root / "retrieval" / "manuals_chunks.jsonl").write_text(json.dumps(manual))
            (root / "retrieval" / "history_chunks_train.jsonl").write_text(json.dumps(hist))
            config = load_config(ROOT / "configs/experiments/b4_rag_hybrid.json")
            config["retrieval"]["data_root"] = str(root)
            fake = lambda corpus, spec: HybridRetriever(corpus, FakeEmbedder(), FakeReranker())
            with mock.patch("src.retrieval.hybrid.build_hybrid", fake):
                self.assertIsInstance(build_retriever(config["retrieval"], load_corpus(root)), HybridRetriever)
                llm = FakeLLM(chain_fake)
                project = load_project_file(ROOT / "examples/synthetic_project.json", ROOT / "examples/synthetic_reference.json")
                run_experiment(config, project, llm, out, model="fake", split="file", verbose=False)
            row = read_json(Path(out) / "project-results.json")[0]
            self.assertEqual(row["status"], "completed")
            self.assertGreater(row["retrieved_count"], 0)
            evidence = read_json(Path(out) / "projects/synthetic-demo-only/evidence.json")
            self.assertTrue(all(e["why"].startswith("hybrid-wbs:") for e in evidence))
            self.assertIn("Retrieved evidence", llm.calls[0][0]["content"])


if __name__ == "__main__":
    unittest.main()
