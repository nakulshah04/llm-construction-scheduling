"""Config b4: hybrid retrieval (BM25 + dense embeddings, fused, then cross-encoder reranked).

The proposal's retrieval design. It uses the same leakage-safe corpus as b1 to b3 (`load_corpus`),
cut into windows of about 1,000 characters so the prompt gets the relevant part of a long chunk:
manual windows overlap by 150 characters; past-schedule windows repeat the schedule header and are
cut only between activity lines. Manual chunks under 30 words (page headers) are dropped.

Every activity is one query (`<name>. Work package: <WBS group name>.`). For each query, BM25 and
dense candidates are fused by reciprocal rank and the top 30 are reranked. Inside each WBS group,
windows are ranked by summed reciprocal rank over that group's activities and taken round-robin
across groups (largest first), at most two windows per source chunk. The ranked list goes to the
shared `evidence_block`, which packs it into the same character budget as b1 to b3, so the configs
differ only in what is retrieved.

The embedder and reranker are injected (`src.retrieval.neural` in production, fakes in tests).
"""
from collections import defaultdict
from dataclasses import replace

from src.retrieval.bm25 import BM25Index

WINDOW_CHARS = 1000
OVERLAP_CHARS = 150
MIN_MANUAL_WORDS = 30
SETTINGS = dict(lexical_k=50, dense_k=50, rrf_k=60, rerank_k=30, final_k=10, max_windows_per_chunk=2, max_hits=40)


def split_text(text, size=WINDOW_CHARS, overlap=OVERLAP_CHARS):
    """Cut text into windows of at most `size` characters on whitespace boundaries."""
    text = " ".join(text.split())
    if len(text) <= size:
        return [text] if text else []
    windows, start = [], 0
    while start < len(text):
        end = min(len(text), start + size)
        if end < len(text):
            cut = text.rfind(" ", start + size // 2, end)
            end = cut if cut > start else end
        windows.append(text[start:end].strip())
        if end >= len(text):
            break
        restart = text.find(" ", max(start + 1, end - overlap), end)
        start = restart + 1 if restart != -1 else end
    return [w for w in windows if w]


def split_history(text, size=WINDOW_CHARS):
    """Keep the schedule header on every window and cut only between activity lines ('- ...')."""
    lines = [line.rstrip() for line in text.splitlines() if line.strip()]
    header = "\n".join(line for line in lines if not line.startswith("- "))
    body = [line for line in lines if line.startswith("- ")]
    windows, current = [], []
    for line in body:
        if current and len(header) + 1 + len("\n".join(current + [line])) > size:
            windows.append(current)
            current = [line]
        else:
            current.append(line)
    if current:
        windows.append(current)
    if not windows:
        return [header] if header else []
    return [(header + "\n" if header else "") + "\n".join(group) for group in windows]


def to_windows(passages):
    """Window every passage; window ids are `<chunk_id>#<n>` so results still map to chunk-level labels."""
    out = []
    for p in passages:
        if p.kind == "manual":
            if len(p.text.split()) < MIN_MANUAL_WORDS:
                continue
            parts = split_text(p.text)
        else:
            parts = split_history(p.text)
        out.extend(replace(p, chunk_id=f"{p.chunk_id}#{n}", text=t) for n, t in enumerate(parts))
    return out


def source_chunk(window):
    return window.chunk_id.rsplit("#", 1)[0]


def rrf(rankings, k):
    """Reciprocal rank fusion of ranked index lists; ties broken by index."""
    fused = defaultdict(float)
    for ranking in rankings:
        for rank, index in enumerate(ranking):
            fused[index] += 1.0 / (k + rank + 1)
    return [i for i, _ in sorted(fused.items(), key=lambda x: (-x[1], x[0]))]


def activity_queries(visible):
    """(wbs group, query text) per input activity, in input order."""
    names = {g["id"]: g["name"] for g in visible.get("wbs_groups") or []}
    out = []
    for activity in visible["activities"]:
        group, text = activity.get("wbs"), activity["name"].strip()
        if group in names:
            text = f"{text}. Work package: {names[group]}."
        out.append((group, text))
    return out


class HybridRetriever:
    def __init__(self, passages, embedder, reranker, settings=None):
        from src.retrieval.retriever import Hit   # local import: retriever imports this module lazily
        self.Hit = Hit
        self.settings = dict(SETTINGS, **(settings or {}))
        self.windows = to_windows(passages)
        self.embedder, self.reranker = embedder, reranker
        self.lexical = BM25Index(self.windows)
        self.vectors = embedder.encode([w.text for w in self.windows], query=False)

    def search(self, queries, allowed):
        """Per query, [(window index, rerank score)] best first, only over windows where allowed(i)."""
        s = self.settings
        dense = self.embedder.top(self.embedder.encode(list(queries), query=True), self.vectors, s["dense_k"] * 4)
        candidates = []
        for number, query in enumerate(queries):
            scores = self.lexical.score_all(query)
            lexical = sorted((i for i, v in enumerate(scores) if v > 0 and allowed(i)), key=lambda i: (-scores[i], i))
            dense_ok = [i for i in dense[number] if allowed(i)]
            candidates.append(rrf([lexical[:s["lexical_k"]], dense_ok[:s["dense_k"]]], s["rrf_k"])[:s["rerank_k"]])
        pairs = [(q, self.windows[i].text) for q, ranked in zip(queries, candidates) for i in ranked]
        scores = iter(self.reranker.score(pairs) if pairs else [])
        results = []
        for ranked in candidates:
            scored = sorted(((i, next(scores)) for i in ranked), key=lambda x: (-x[1], x[0]))
            results.append(scored[:s["final_k"]])
        return results

    def select(self, groups, results):
        """Round-robin over WBS groups (largest first); returns [(window index, group score, group)]."""
        s = self.settings
        group_scores, sizes = defaultdict(lambda: defaultdict(float)), defaultdict(int)
        for group, hits in zip(groups, results):
            sizes[group] += 1
            for rank, (index, _) in enumerate(hits):
                group_scores[group][index] += 1.0 / (rank + 1)
        order = sorted(sizes, key=lambda g: (-sizes[g], str(g)))
        queues = {g: sorted(group_scores[g].items(), key=lambda x: (-x[1], x[0])) for g in order}
        chosen, taken, per_chunk = [], set(), defaultdict(int)
        while len(chosen) < s["max_hits"]:
            added = False
            for group in order:
                queue = queues[group]
                while queue:
                    index, score = queue.pop(0)
                    chunk = source_chunk(self.windows[index])
                    if index in taken or per_chunk[chunk] >= s["max_windows_per_chunk"]:
                        continue
                    chosen.append((index, score, group))
                    taken.add(index)
                    per_chunk[chunk] += 1
                    added = True
                    break
                if len(chosen) >= s["max_hits"]:
                    break
            if not added:
                break
        return chosen

    def retrieve(self, visible):
        own = visible["project_id"]
        queries = activity_queries(visible)
        allowed = lambda i: self.windows[i].project_id != own
        results = self.search([q for _, q in queries], allowed)
        chosen = self.select([g for g, _ in queries], results)
        return [self.Hit(self.windows[i], score, f"hybrid-wbs:{group}") for i, score, group in chosen]


def build_hybrid(passages, spec):
    """Production retriever with the pinned BGE models on `spec['device']` (default: cuda when available)."""
    import torch
    from src.retrieval.neural import Embedder, Reranker
    device = spec.get("device") or ("cuda" if torch.cuda.is_available() else "cpu")
    settings = {k: spec[k] for k in SETTINGS if k in spec}
    return HybridRetriever(passages, Embedder(device), Reranker(device), settings)
