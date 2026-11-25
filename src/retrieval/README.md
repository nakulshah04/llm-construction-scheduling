# src/retrieval

`corpus.py` loads the leakage-safe corpus (manuals plus TRAIN-project history only; raises on any other project),
`bm25.py` is a pure-python BM25, `retriever.py` has `Bm25Retriever`, `FewShotRetriever` and `build_retriever`,
`hybrid.py` is the b4 retriever (windows, BM25 + dense, reciprocal rank fusion, rerank, WBS round-robin) and
`neural.py` loads its pinned BGE embedder and reranker (torch and transformers are imported only for b4),
`eval.py` computes Recall@k, MRR and nDCG@k when relevance labels are supplied. Never use `02_retrieval/history_chunks.jsonl`.
