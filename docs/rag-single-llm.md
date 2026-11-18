# Configuration (b): single LLM with retrieval

Configuration (b) is configuration (a) plus retrieved passages. It uses the same model and revision (Gemma 4 31B, `842da379`), NF4 loading, sampling (temperature 0.7, top-p 0.8, top-k 20), seed 42, output-token and time caps, project order, 12,000-token input limit, scorer and summary as the Gemma validation trial. The user message is the exact v3 message followed by a block of passages. The v3 system prompt says "no retrieval", so that clause is removed and a short paragraph explains what the passages are; a test checks that nothing else changed.

## Retrieval

The corpus is the split package's `retrieval/manuals_chunks.jsonl` (planning manuals) and `retrieval/history_chunks_train.jsonl` (past schedules of the 90 train projects only). Loading fails if a past schedule comes from a validation or test project, and a project never retrieves its own schedule. Manual chunks under 30 words (page headers) are dropped. Long chunks are cut into windows of about 1,000 characters; past-schedule windows keep their header and cut only between activity lines.

Each activity is one query (`<activity name>. Work package: <WBS group name>.`). Candidates come from BM25 and from dense search with `BAAI/bge-base-en-v1.5`, fused by reciprocal rank, and the top 30 are reranked by `BAAI/bge-reranker-base` (both pinned). Inside each WBS group, passages are ranked by summed reciprocal rank over the group's activities and taken round-robin across groups, largest first, with at most two windows per source chunk, until 3,000 tokens are used (counted with the Gemma tokenizer). The evidence for all 23 validation projects is built once and frozen in `evidence.json`; the trial plan records its hash, so a later session cannot silently change it.

## Running

```
python -m src.generation.rag_validation_trial --data-root DATA --output-dir runs/rag-gemma-v3-seed42 --build-evidence
python -m src.generation.rag_validation_trial --data-root DATA --output-dir runs/rag-gemma-v3-seed42 --session-seconds 21600
```

`DATA` is the split package (`07_test-train`). Rerunning resumes; attempts with model output are never repeated. Differences from the (a) runner: sessions may last up to 16 hours (the PACE limit), the first attempt of a session is a preflight that stops the session with exit code 3 if it left no model output, and an attempt cut off before any output (node lost) is set aside and retried once. The test split is never opened. `pace/` holds the PACE-ICE scripts (`pace/run.sh` lists the commands).

## Retrieval scores

`python -m src.retrieval.evaluate` computes Recall@5/10, MRR and nDCG@5/10 at chunk level from the labelling app's `qrels.jsonl`, once the labels exist. With `--pools-out` it writes this retriever's candidates per question in the app's `pools.jsonl` format, so people also judge what the system actually retrieves.

## Limits

One seed does not measure repeated-run reliability. The output schema is unchanged from (a), so the model does not cite passage ids; which passages each project saw is stored per run (`evidence_ids`) for a later grounding analysis. Torch is the CUDA 12.6 build of 2.14.1 on PACE (the Colab runs of (a) used the CUDA 13.0 build of the same version). The PACE job takes whichever of H100, H200 or A100-80GB frees first and the work log records which; sampled text is not bit-identical across GPU types, so (a) and (b) are compared as distributions over the 23 projects, not token by token.
