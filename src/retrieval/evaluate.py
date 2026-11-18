"""Score the hybrid retriever on the labelled questions, or write candidate pools.

    python -m src.retrieval.evaluate --data-root DATA --queries queries.jsonl --qrels qrels.jsonl --report out.json
    python -m src.retrieval.evaluate --data-root DATA --queries queries.jsonl --pools-out pools.jsonl

``--pools-out`` writes this retriever's top chunks per question in the labelling app's
``pools.jsonl`` format, so people also judge what this system actually retrieves.
"""
import argparse
import json
from pathlib import Path

from src.retrieval.corpus import load_corpus, read_jsonl
from src.retrieval.hybrid import HybridRetriever
from src.retrieval.metrics import collapse, evaluate


def rankings_for(retriever, queries):
    hits = retriever.search([q['text'] for q in queries])
    return {q['query_id']: collapse([retriever.passages[i]['passage_id'] for i, _ in row])
            for q, row in zip(queries, hits)}


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--data-root', required=True, type=Path)
    parser.add_argument('--queries', required=True, type=Path)
    parser.add_argument('--qrels', type=Path)
    parser.add_argument('--report', type=Path)
    parser.add_argument('--pools-out', type=Path)
    parser.add_argument('--device', default='cuda')
    args = parser.parse_args()
    if not args.qrels and not args.pools_out:
        parser.error('Give --qrels (to score) or --pools-out (to write candidate pools)')
    from src.retrieval.neural import Embedder, Reranker
    passages, provenance = load_corpus(args.data_root)
    retriever = HybridRetriever(passages, Embedder(args.device), Reranker(args.device))
    queries = read_jsonl(args.queries)
    rankings = rankings_for(retriever, queries)
    if args.pools_out:
        with args.pools_out.open('w', encoding='utf-8', newline='\n') as handle:
            for q in queries:
                handle.write(json.dumps({'query_id': q['query_id'], 'chunk_ids': rankings[q['query_id']]}) + '\n')
        print(f'wrote {len(queries)} pools to {args.pools_out}')
    if args.qrels:
        corpus_chunks = {p['chunk_id'] for p in passages}
        qrels, outside = {}, 0
        for row in read_jsonl(args.qrels):
            if row['chunk_id'] not in corpus_chunks:
                outside += 1   # e.g. a validation project's past schedule, not in the train-only corpus
                continue
            qrels.setdefault(row['query_id'], {})[row['chunk_id']] = row['relevance']
        result = evaluate(rankings, qrels)
        result.update(labels_outside_corpus=outside, corpus=provenance)
        text = json.dumps(result, indent=2)
        print(text)
        if args.report:
            args.report.write_text(text + '\n', encoding='utf-8', newline='\n')


if __name__ == '__main__':
    main()
