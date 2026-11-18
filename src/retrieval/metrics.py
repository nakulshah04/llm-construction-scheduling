"""Retrieval scores at chunk level: Recall@k, MRR and nDCG@k with graded relevance.

Labels come from the labelling app's ``qrels.jsonl`` (relevance 2 = answers it,
1 = partly, 0 = not useful). A chunk counts as relevant when relevance >= 1. Rankings
are over chunk ids; window-level results are collapsed to their first-ranked chunk.
Queries without any relevant labelled chunk are skipped and counted, not scored as 0.
"""
import math


def collapse(passage_ids):
    """Window ids (``chunk#n``) to unique chunk ids, keeping first-seen order."""
    seen, chunks = set(), []
    for pid in passage_ids:
        chunk = pid.split('#', 1)[0]
        if chunk not in seen:
            seen.add(chunk)
            chunks.append(chunk)
    return chunks


def dcg(gains):
    return sum(g / math.log2(rank + 2) for rank, g in enumerate(gains))


def score_query(ranking, labels, k):
    relevant = {c for c, r in labels.items() if r >= 1}
    top = ranking[:k]
    recall = len(relevant & set(top)) / len(relevant)
    first = next((n for n, c in enumerate(ranking, 1) if c in relevant), None)
    gains = [2 ** labels.get(c, 0) - 1 for c in top]
    ideal = sorted((2 ** r - 1 for r in labels.values()), reverse=True)[:k]
    return dict(recall=recall, rr=1 / first if first else 0.0, ndcg=dcg(gains) / dcg(ideal) if dcg(ideal) else 0.0)


def evaluate(rankings, qrels, ks=(5, 10)):
    """rankings: {query_id: [chunk ids best first]}; qrels: {query_id: {chunk_id: relevance}}."""
    scored = [q for q in rankings if any(r >= 1 for r in qrels.get(q, {}).values())]
    result = dict(queries=len(rankings), scored_queries=len(scored),
                  skipped_without_relevant_labels=len(rankings) - len(scored))
    if not scored:
        return result
    result['mrr'] = sum(score_query(rankings[q], qrels[q], max(ks))['rr'] for q in scored) / len(scored)
    for k in ks:
        per = [score_query(rankings[q], qrels[q], k) for q in scored]
        result[f'recall@{k}'] = sum(p['recall'] for p in per) / len(per)
        result[f'ndcg@{k}'] = sum(p['ndcg'] for p in per) / len(per)
    return result
