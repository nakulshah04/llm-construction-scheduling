# Experiment architecture (configs a to e)

Every configuration answers the same question, "given a project's activities and context, produce a schedule
(dependencies, durations, resources)", and is scored by the same code, so results are directly comparable.
Only the toggled component differs: retrieval, agent decomposition, or constraint validation.

```
                        project input (allowlisted fields only, never references)
                                          |
   a  single LLM ------------------------ 1 call -------------------------------> schedule
   b  + retrieval ---- retrieve -> 1 call with evidence --------------------------> schedule
   c  multi-agent ---- LangGraph: specialists (3 variants below) ----------------> schedule
   d  multi-agent + retrieval: c with per-agent evidence ------------------------> schedule
   e  d (or any base) + validation: check -> (repair patch -> check)* -------------> schedule
                                          |
                  scoring (src/evaluation): typed-edge F1, duration MAE/coverage, cycles, cost
```

| Config | File(s) in `configs/experiments/` | Approach | LLM calls per project |
|---|---|---|---|
| a | `a_single` | one call, v3 prompt (baseline) | 1 |
| b | `b1_rag_bm25`, `b2_rag_fewshot`, `b3_rag_both`, `b4_rag_hybrid` | one call plus retrieved evidence | 1 |
| c | `c1_multiagent_sequential` | dependency, duration, resource specialists in a fixed pipeline | 3 |
| c | `c2_multiagent_orchestrator` | same specialists, an orchestrator sends targeted revision requests | 3 + revisions (default max 2 rounds) |
| c | `c3_multiagent_hierarchical` | split by WBS group, one group agent per bin, one cross-group linker | bins + 1 |
| d | `d1_rag_sequential`, `d2_rag_orchestrator`, `d3_rag_hierarchical` | each c variant with per-agent retrieval | as c |
| e | `e1_validated_detect`, `e2_validated_repair`, `e3_validated_repair_hierarchical`, `e4_single_validated_repair`, `e5_single_validated_repair_soft` | base plus validation (detect only, or repair; e4 and e5 also re-ask on format errors, e5 also repairs soft violations) | base + at most `max_rounds` repair calls + `format_retries` |

## Code map

| Path | Role |
|---|---|
| `src/generation/` | original single-LLM baseline: prompts (`baseline.py`), schema, Ghent adapter, local engines (`live_*.py`), old per-model trial runners. `llm.py` is the new shared LLM interface (`FakeLLM` for tests, `EngineLLM` over the local engines, `RecordingLLM` for per-call logs and cost). |
| `src/experiments/` | config loading, pipeline registry (`pipeline.py`), the shared trial runner (`runner.py`), scoring, CLI (`run.py`), prompt builders. `approaches/*.py` registers one approach each (auto-discovered, so adding an approach never edits a shared file). |
| `src/retrieval/` | leakage-safe corpus, pure-python BM25, few-shot similar-schedule retriever, retrieval metrics. |
| `src/agents/` | agent building blocks (`base.py`), role prompts and parsers (`roles.py`, `hier_roles.py`), structural checks, WBS partitioning, per-agent evidence wrapper, and LangGraph graphs in `graphs/`. |
| `src/validation/` | hard and soft constraint checks, optional OR-Tools CP-SAT resource-constrained makespan, repair loop. |
| `src/evaluation/` | metrics (`metrics.py`, `temporal.py`), `compare.py` (paired comparison with bootstrap CI), `consistency.py` (repeat-run similarity), `plot_baseline.py`. |

## Design decisions

Every approach is a function `run(project, ctx) -> PipelineResult`. `runner.py` handles data loading, artifacts, scoring
and resume, so approaches only differ in how they call the LLM, and calls, tokens and latency are counted the same way
everywhere. All configs use the same split, model revision, sampling settings (temperature 0.7, top_p 0.8, top_k 20) and
the v3 domain instructions. The role prompts split the v3 guidance by responsibility, so multi-agent runs differ from the
baseline in decomposition and not in domain knowledge.

Output that does not parse or validate fails the project, as in the baseline. Whenever a pipeline changes something
(setting a missing duration to null, dropping a duplicate edge proposed by two agents) it adds a line to `notes` in
`run.json`. Two repairs exist for single-call configs. `repair_dependency_keys` in `pipeline.py` renames a dependency key
that Gemma-4-31B NF4 sometimes writes with a stray token (`prede서`, `prede서cessor`, `predezecessor`). It only fires when
exactly one key is missing and exactly one unknown key looks like it, and values are never touched. One such edge used to
fail a whole project (6 of 22 in the first b1 run). The second repair is the format re-ask in config e (`format_retries`,
default 2): if the answer does not parse, the model sees its own output and the error and tries again. Rescoring a saved
raw response with the key repair gives the same result as rerunning it.

Multi-agent configs are not assumed to be better. Published comparisons find single agents winning at equal token
budgets, and task isolation helping on heavy workloads. The baseline's failures concentrate on large projects (on the
PACE gpt-oss run, 7 of 20 completed projects returned no edges, six of them with 48 or more activities), so that is where
decomposition is tested. Config e uses programmatic checks (cycles, lag loops, resource capacity) and feeds the violations
to a repair agent as a small patch, since self-critique without an external signal is weak in the literature.

The multi-agent variants are LangGraph graphs (conditional edges, and `Send` for the orchestrator and hierarchical
variants). LLM calls go through our own interface and not LangChain model wrappers, so the local transformers engines and
call accounting stay as they were. Hierarchical map calls run with `max_concurrency=1`.

## Retrieval details

- Corpus: `07_test-train/retrieval/manuals_chunks.jsonl` and `history_chunks_train.jsonl` only. History is TRAIN projects only;
  `load_corpus` raises if any history chunk belongs to a non-train project. About 480 manual chunks are OCR output with
  letters split apart and are dropped (2,424 passages remain). The querying project's own history is always excluded.
- `bm25`: top manual passages (and optionally top history chunks) for a query built from project scope and activity names.
- `hybrid` (b4, `src/retrieval/hybrid.py`): the same corpus cut into windows of about 1,000 characters (past-schedule
  windows repeat the header and cut only between activity lines; manual chunks under 30 words dropped). One query per
  activity (`name. Work package: group.`); BM25 and dense candidates (`BAAI/bge-base-en-v1.5`) fused by reciprocal rank, top 30
  reranked by `BAAI/bge-reranker-base` (both revisions pinned in `neural.py`); windows ranked per WBS group and taken
  round-robin across groups, at most two per source chunk. Packed by the same `evidence_block` and character budget as b1 to b3.
- `fewshot`: most similar TRAIN schedules by activity-name overlap, at most one chunk per project, shown with durations
  and predecessors as worked examples.
- Evidence is capped to fit the 12,000-token engine input limit; it is written to `evidence.json` per project (side
  channel, since the schedule schema rejects extra keys). Config d retrieves per agent: dependency/group agents get
  similar schedules, duration/resource agents get manuals plus history, the linker gets none (policy configurable in `params.policy`).

## Validation details

| Violation | Kind | Hard |
|---|---|---|
| directed cycle, self-loop | `cycle`, `self_loop` | yes |
| loop of positive length from durations/lags | `temporal_infeasible` | yes |
| one activity needs more of a pool resource than exists | `demand_exceeds_capacity` | yes |
| resource not in the supplied pool | `unknown_resource` | no |
| earliest-start profile exceeds capacity (leveling needed) | `peak_over_capacity` | no |
| null durations (feasibility unassessable) | `missing_durations` | no |

Capacity checks only apply when a project supplies a resource pool (9 of 23 validation projects) and the schedule uses
those names with quantities. `src/validation/cpsat.py` solves the resource-constrained makespan with generalized
precedence; it reproduces the optimal makespans of PSPLIB j30 instances and is enabled with `params.cpsat`.

## Known limits

- Gemma validation runs exist for configs a to e (see `results/README.md`). Qwen and gpt-oss have only been run for config a.
- Engines reject inputs above 12,000 tokens. The largest validation project (348 activities) is near that limit even for the baseline;
  that failure is recorded as `failed`, never truncated.
- `retrieval_queries.jsonl` has candidate lists but no relevance labels, so Recall@k, MRR and nDCG need a labels file
  (`--labels`); without it `src.retrieval.eval` reports candidate coverage only.
- Evidence-grounding and repeat-run reliability are only partly covered: `consistency.py` measures schedule similarity across
  seeds, and there is no grounding metric yet.
- An LLM-critic or debate/ensemble agent was considered and not built. Hybrid retrieval is config b4.
- Some held-out projects have a twin in train: the activity lists are identical or nearly so (for example C2016-21 and
  C2016-16 share every activity and every link; the C2016-16 to C2016-25 series is spread over all three splits). Judged by
  activity names, 2 validation and 6 test projects have an exact train twin and 3 validation and 5 test projects a close one.
  Any config that sees train schedules (b, d) can copy the answer for these, so report scores with and without them.
