"""Retrieval evaluation: Recall@k, MRR, nDCG@k (binary relevance) over eval queries.

The shipped `04_evaluation/retrieval_queries.jsonl` has 40 queries with 8 candidate chunk ids
each but NO relevance labels. Without --labels this reports candidate coverage and the
ranking BM25 gives the candidates (for the labelers); with --labels (jsonl rows
{"query_id": "q001", "relevant": ["01-04_0341", ...]}) it reports the three metrics.

  python -m src.retrieval.eval --data-root data/raw/collected-input/07_test-train \
      --queries data/raw/collected-input/04_evaluation/retrieval_queries.jsonl [--labels labels.jsonl] [--k 5]
"""
import argparse
import json
import math
from pathlib import Path

from src.retrieval.bm25 import BM25Index
from src.retrieval.corpus import load_corpus, read_jsonl


def recall_at_k(ranked, relevant, k):
    return len(set(ranked[:k]) & relevant) / len(relevant) if relevant else None


def reciprocal_rank(ranked, relevant):
    for i, item in enumerate(ranked, 1):
        if item in relevant:
            return 1.0 / i
    return 0.0


def ndcg_at_k(ranked, relevant, k):
    if not relevant:
        return None
    dcg = sum(1 / math.log2(i + 1) for i, item in enumerate(ranked[:k], 1) if item in relevant)
    ideal = sum(1 / math.log2(i + 1) for i in range(1, min(k, len(relevant)) + 1))
    return dcg / ideal


def evaluate_ranking(rankings, labels, k):
    rows = [(recall_at_k(r, labels[q], k), reciprocal_rank(r, labels[q]), ndcg_at_k(r, labels[q], k))
            for q, r in rankings.items() if labels.get(q)]
    if not rows:
        return None
    return {"queries": len(rows), f"recall@{k}": sum(r[0] for r in rows) / len(rows),
            "mrr": sum(r[1] for r in rows) / len(rows), f"ndcg@{k}": sum(r[2] for r in rows) / len(rows)}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data-root", required=True, type=Path)
    parser.add_argument("--queries", required=True, type=Path)
    parser.add_argument("--labels", type=Path)
    parser.add_argument("--k", type=int, default=5)
    args = parser.parse_args(argv)
    passages = load_corpus(args.data_root, drop_garbled=False)
    by_id = {p.chunk_id: p for p in passages}
    queries = [r["data"] for r in read_jsonl(args.queries)]
    candidates = [c for q in queries for c in q["candidates"]]
    covered = sum(c in by_id for c in candidates)
    print(f"{len(queries)} queries; {covered}/{len(candidates)} candidate chunk ids exist in the leakage-safe corpus")
    rankings = {}
    for q in queries:
        pool = BM25Index([by_id[c] for c in q["candidates"] if c in by_id])
        rankings[q["query_id"]] = [p.chunk_id for p, _ in pool.search(q["text"], k=len(q["candidates"]))]
    if args.labels:
        labels = {r["query_id"]: set(r["relevant"]) for r in read_jsonl(args.labels)}
        print(json.dumps(evaluate_ranking(rankings, labels, args.k), indent=2))
    else:
        print("No --labels given: ranking candidates only (no Recall/MRR/nDCG without gold labels).")
        for qid, ranked in list(rankings.items())[:3]:
            print(qid, ranked[:args.k])


if __name__ == "__main__":
    main()
