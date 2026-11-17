import json
import tempfile
import unittest
from pathlib import Path

from src.experiments.config import load_config
from src.experiments.prompts import evidence_block, rag_messages, rag_system_prompt
from src.experiments.runner import load_project_file, run_experiment
from src.generation.baseline import read_json
from src.generation.llm import FakeLLM
from src.experiments.pipeline import chain_fake
from src.retrieval.bm25 import BM25Index, tokenize
from src.retrieval.corpus import Passage, assert_leakage_safe, is_garbled, load_corpus
from src.retrieval.eval import ndcg_at_k, recall_at_k, reciprocal_rank
from src.retrieval.retriever import FewShotRetriever, Bm25Retriever, build_retriever, history_activity_names

ROOT = Path(__file__).resolve().parents[1]


def chunk(record_id, chunk_id, kind, text, project_id=None, access="retrieval_corpus", configs=("b", "d", "e")):
    return {"record_id": record_id, "access": access, "configs": list(configs),
            "data": {"chunk_id": chunk_id, "kind": kind, "project_id": project_id, "title": "T", "section": "S",
                     "subtype": None, "n_activities": None, "text": text}}


def history(pid, names):
    lines = [f"- {n} | 2 d | after: {names[i - 1]} (FS)" if i else f"- {n} | 2 d | after: start" for i, n in enumerate(names)]
    return "Project scope: demo\n" + "\n".join(lines)


def make_root(tmp, history_projects=("ghent_T1", "ghent_T2"), train=("ghent_T1", "ghent_T2")):
    root = Path(tmp)
    (root / "retrieval").mkdir()
    (root / "splits.json").write_text(json.dumps({"splits": {"train": list(train), "validation": ["ghent_V1"], "test": []}}))
    manuals = [chunk("m1", "01-01_0001", "manual", "Concrete formwork crew productivity per square metre of slab"),
               chunk("m2", "01-01_0002", "manual", "Excavation of footing trench volume and duration estimates"),
               chunk("m3", "01-01_0003", "manual", "P r e p a r e d b y S e a b ee s f o r u s e i n c o n s t r u c t i o n")]
    hist = [chunk(f"h{i}", f"hist_{p}_000", "historical_schedule",
                  history(p, ["Excavate footing", "Place footing concrete", "Cure footing concrete"] if p == "ghent_T1"
                          else ["Install windows", "Paint walls", "Fit doors"]), project_id=p)
            for i, p in enumerate(history_projects)]
    (root / "retrieval" / "manuals_chunks.jsonl").write_text("\n".join(json.dumps(r) for r in manuals))
    (root / "retrieval" / "history_chunks_train.jsonl").write_text("\n".join(json.dumps(r) for r in hist))
    return root


VISIBLE = {"project_id": "synthetic-demo-only", "activities": [
    {"id": "A", "name": "Excavate footing", "wbs": "F"}, {"id": "B", "name": "Place footing concrete", "wbs": "F"},
    {"id": "C", "name": "Cure footing concrete", "wbs": "F"}]}


class CorpusTests(unittest.TestCase):
    def test_garbled_manual_chunks_are_dropped(self):
        self.assertTrue(is_garbled("P r e p a r e d b y S e a b ee s"))
        with tempfile.TemporaryDirectory() as tmp:
            ids = {p.chunk_id for p in load_corpus(make_root(tmp))}
            self.assertNotIn("01-01_0003", ids)
            self.assertIn("01-01_0001", ids)

    def test_non_train_history_is_rejected_as_leakage(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = make_root(tmp, history_projects=("ghent_T1", "ghent_V1"))
            with self.assertRaisesRegex(ValueError, "leakage"):
                load_corpus(root)
        with self.assertRaises(ValueError):
            assert_leakage_safe([Passage("x", "historical_schedule", project_id="ghent_V1")], {"ghent_T1"})

    def test_non_corpus_records_are_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = make_root(tmp)
            bad = chunk("h9", "hist_ghent_T1_009", "historical_schedule", "x", "ghent_T1", access="scoring_only")
            (root / "retrieval" / "history_chunks_train.jsonl").write_text(json.dumps(bad))
            with self.assertRaisesRegex(ValueError, "approved"):
                load_corpus(root)

    @unittest.skipUnless((ROOT / "data/raw/collected-input/07_test-train/retrieval").is_dir(), "dataset not present")
    def test_real_corpus_is_train_only(self):
        passages = load_corpus(ROOT / "data/raw/collected-input/07_test-train")
        train = set(json.loads((ROOT / "data/raw/collected-input/07_test-train/splits.json").read_text(encoding="utf-8-sig"))["splits"]["train"])
        self.assertTrue({p.project_id for p in passages if p.kind == "historical_schedule"} <= train)


class RetrieverTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.passages = load_corpus(make_root(self.tmp.name))

    def tearDown(self):
        self.tmp.cleanup()

    def test_bm25_ranks_relevant_manual_first(self):
        index = BM25Index([p for p in self.passages if p.kind == "manual"])
        self.assertEqual(index.search("footing excavation duration", 1)[0][0].chunk_id, "01-01_0002")
        self.assertIn("footing", tokenize("Footings"))

    def test_fewshot_returns_most_similar_and_excludes_self(self):
        hit = FewShotRetriever(self.passages, n=1).retrieve(VISIBLE)[0]
        self.assertEqual(hit.passage.project_id, "ghent_T1")
        own = dict(VISIBLE, project_id="ghent_T1")
        # own schedule is excluded and the other train project shares no activity names, so nothing is returned
        self.assertEqual(FewShotRetriever(self.passages, n=2).retrieve(own), [])
        mixed = dict(VISIBLE, project_id="ghent_T1", activities=VISIBLE["activities"] + [{"id": "D", "name": "Install windows"}])
        self.assertEqual([h.passage.project_id for h in FewShotRetriever(self.passages, n=2).retrieve(mixed)], ["ghent_T2"])
        self.assertEqual(history_activity_names(hit.passage)[0], "Excavate footing")

    def test_bm25_retriever_splits_manual_and_history(self):
        hits = Bm25Retriever(self.passages, manual_k=1, history_k=1).retrieve(VISIBLE)
        self.assertEqual({h.why for h in hits}, {"bm25-manual", "bm25-history"})

    def test_build_retriever_combines_without_duplicates(self):
        hits = build_retriever({"method": "both", "manual_k": 2, "history_k": 1, "fewshot_n": 1}, self.passages).retrieve(VISIBLE)
        ids = [h.passage.chunk_id for h in hits]
        self.assertEqual(len(ids), len(set(ids)))
        with self.assertRaises(ValueError):
            build_retriever({"method": "dense"}, self.passages)


class PromptAndPipelineTests(unittest.TestCase):
    def test_rag_prompt_allows_evidence_and_respects_budget(self):
        self.assertIn("Retrieved reference passages", rag_system_prompt("v3"))
        self.assertNotIn("no\nretrieval", rag_system_prompt("v3"))
        with tempfile.TemporaryDirectory() as tmp:
            hits = FewShotRetriever(load_corpus(make_root(tmp)), n=2).retrieve(VISIBLE)
        messages, used = rag_messages(VISIBLE, "v3", hits, 10000)
        self.assertIn("Retrieved evidence", messages[0]["content"])
        self.assertEqual(len(used), len(hits))
        self.assertGreaterEqual(len(used), 1)
        _, none_used = rag_messages(VISIBLE, "v3", hits, 0)
        self.assertEqual(none_used, [])
        text, kept = evidence_block(hits, 120)
        self.assertLessEqual(len(text), 120)

    def test_rag_pipeline_end_to_end_records_evidence(self):
        with tempfile.TemporaryDirectory() as tmp, tempfile.TemporaryDirectory() as out:
            root = make_root(tmp)
            config = load_config(ROOT / "configs/experiments/b3_rag_both.json")
            config["retrieval"]["data_root"] = str(root)
            llm = FakeLLM(chain_fake)
            project = load_project_file(ROOT / "examples/synthetic_project.json", ROOT / "examples/synthetic_reference.json")
            run_experiment(config, project, llm, out, model="fake", split="file", verbose=False)
            row = read_json(Path(out) / "project-results.json")[0]
            self.assertEqual(row["status"], "completed")
            self.assertGreater(row["retrieved_count"], 0)
            evidence = read_json(Path(out) / "projects/synthetic-demo-only/evidence.json")
            self.assertEqual(len(evidence), row["retrieved_count"])
            self.assertIn("Retrieved evidence", llm.calls[0][0]["content"])

    def test_rag_config_requires_retrieval_section(self):
        from src.experiments.approaches.rag import get_retriever
        with self.assertRaises(ValueError):
            get_retriever({"retrieval": None})


class MetricTests(unittest.TestCase):
    def test_rank_metrics(self):
        ranked, relevant = ["a", "b", "c", "d"], {"b", "d"}
        self.assertEqual(recall_at_k(ranked, relevant, 2), 0.5)
        self.assertEqual(reciprocal_rank(ranked, relevant), 0.5)
        self.assertAlmostEqual(ndcg_at_k(ranked, relevant, 4), (1 / 1.5849625 + 1 / 2.3219281) / (1 + 1 / 1.5849625), places=4)
        self.assertEqual(ndcg_at_k(["b", "d"], relevant, 2), 1.0)
        self.assertIsNone(recall_at_k(ranked, set(), 2))


if __name__ == "__main__":
    unittest.main()
