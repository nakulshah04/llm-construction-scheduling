"""Retrievers used by configs b/d/e. All return a list of `Hit` (passage, score, why).

Protocol: retriever.retrieve(visible_project) -> list[Hit]. `visible_project` is the
allowlisted model input (never a reference). The querying project is always excluded
from history so training-project development runs cannot see their own schedule.
"""
import re
from dataclasses import dataclass

from src.retrieval.bm25 import BM25Index, tokenize
from src.retrieval.corpus import Passage


@dataclass(frozen=True)
class Hit:
    passage: Passage
    score: float
    why: str


def project_query(visible, max_activities=40):
    """Text query from scope/context plus activity names (names, never IDs or answers)."""
    ctx, proj = visible.get("project_context") or {}, visible.get("project") or {}
    parts = [ctx.get("scope_summary"), ctx.get("structural_description"), proj.get("subtype"), proj.get("sector"),
             proj.get("building")]
    parts += [a["name"] for a in visible["activities"][:max_activities]]
    return " . ".join(str(p) for p in parts if p)


def history_activity_names(passage):
    """Activity names listed in a historical-schedule chunk ('- name | dur | after: ...')."""
    return [m.group(1).strip() for m in re.finditer(r"^- (.+?) \|", passage.text, re.M)]


class Bm25Retriever:
    """Top manual passages and top history passages by BM25 over the project query."""

    def __init__(self, passages, manual_k=3, history_k=2):
        self.manual_k, self.history_k = manual_k, history_k
        self.manuals = BM25Index([p for p in passages if p.kind == "manual"])
        self.history = BM25Index([p for p in passages if p.kind == "historical_schedule"])

    def retrieve(self, visible):
        query, own = project_query(visible), visible["project_id"]
        hits = [Hit(p, s, "bm25-manual") for p, s in self.manuals.search(query, self.manual_k)]
        hits += [Hit(p, s, "bm25-history") for p, s in
                 self.history.search(query, self.history_k, keep=lambda p: p.project_id != own)]
        return hits


class FewShotRetriever:
    """Most similar TRAIN schedules by activity-name overlap, at most one chunk per project.

    Rationale (arXiv 2409.11147): exemplars chosen by structural similarity help graph
    outputs more than text similarity. Each example shows names, durations and predecessors.
    """

    def __init__(self, passages, n=2):
        self.n = n
        history = [p for p in passages if p.kind == "historical_schedule"]
        self.index = BM25Index(history)

    def retrieve(self, visible):
        own = visible["project_id"]
        query = " . ".join(a["name"] for a in visible["activities"])
        ranked = self.index.search(query, k=len(self.index.passages), keep=lambda p: p.project_id != own)
        hits, seen = [], set()
        for passage, score in ranked:
            if passage.project_id in seen:
                continue
            seen.add(passage.project_id)
            hits.append(Hit(passage, score, "fewshot-similar-schedule"))
            if len(hits) == self.n:
                break
        return hits


class CombinedRetriever:
    def __init__(self, *retrievers):
        self.retrievers = retrievers

    def retrieve(self, visible):
        hits, seen = [], set()
        for r in self.retrievers:
            for hit in r.retrieve(visible):
                if hit.passage.chunk_id not in seen:
                    seen.add(hit.passage.chunk_id)
                    hits.append(hit)
        return hits


def build_retriever(spec, passages):
    """spec example: {"method": "bm25"|"fewshot"|"both"|"hybrid", "manual_k": 3, "history_k": 2, "fewshot_n": 2}"""
    method = spec.get("method")
    if method == "hybrid":   # imported here so b1 to b3 never need torch or the BGE models
        from src.retrieval.hybrid import build_hybrid
        return build_hybrid(passages, spec)
    bm25 = lambda: Bm25Retriever(passages, spec.get("manual_k", 3), spec.get("history_k", 0))
    few = lambda: FewShotRetriever(passages, spec.get("fewshot_n", 2))
    if method == "bm25":
        return bm25()
    if method == "fewshot":
        return few()
    if method == "both":
        return CombinedRetriever(bm25(), few())
    raise ValueError(f"Unknown retrieval method {method!r}")
