"""Hybrid retrieval: BM25 + dense candidates, reciprocal rank fusion, cross-encoder rerank.

This is the retrieval design the proposal names (dense semantic search with lexical
matching, followed by reranking). The embedder and reranker are injected, so tests
can use small deterministic fakes and production uses ``src.retrieval.neural``.
"""
from src.retrieval.lexical import BM25

SETTINGS = dict(lexical_k=50, dense_k=50, rrf_k=60, rerank_k=30, final_k=10)


def rrf(rankings, k=SETTINGS['rrf_k']):
    """Reciprocal rank fusion of several ranked index lists; ties broken by index."""
    fused = {}
    for ranking in rankings:
        for rank, index in enumerate(ranking):
            fused[index] = fused.get(index, 0.0) + 1.0 / (k + rank + 1)
    return [i for i, _ in sorted(fused.items(), key=lambda x: (-x[1], x[0]))]


class HybridRetriever:
    def __init__(self, passages, embedder, reranker, settings=None):
        self.passages = passages
        self.settings = dict(SETTINGS, **(settings or {}))
        self.embedder, self.reranker = embedder, reranker
        self.lexical = BM25([p['text'] for p in passages])
        self.vectors = embedder.encode([p['text'] for p in passages], query=False)

    def search(self, queries, allowed=None):
        """For each query, return [(passage_index, rerank_score)] best first.

        ``allowed(passage) -> bool`` filters candidates before fusion (used to keep a
        project's own past schedule out of its own evidence).
        """
        s = self.settings
        query_vectors = self.embedder.encode(list(queries), query=True)
        widen = 4 if allowed else 1
        dense = self.embedder.top(query_vectors, self.vectors, s['dense_k'] * widen)
        candidates = []
        for number, query in enumerate(queries):
            lexical = self.lexical.top(query, s['lexical_k'] * widen)
            ranked = [i for i in rrf([lexical, dense[number]], s['rrf_k'])
                      if allowed is None or allowed(self.passages[i])][:s['rerank_k']]
            candidates.append(ranked)
        pairs = [(q, self.passages[i]['text']) for q, ranked in zip(queries, candidates) for i in ranked]
        scores = iter(self.reranker.score(pairs)) if pairs else iter(())
        results = []
        for ranked in candidates:
            scored = [(i, next(scores)) for i in ranked]
            scored.sort(key=lambda x: (-x[1], x[0]))
            results.append(scored[:s['final_k']])
        return results
