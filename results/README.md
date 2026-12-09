# Results

Saved runs for the five configurations (a to e) on the 23 validation projects. No test-set results are included.
Everything here was produced by the shared runner (`python -m src.experiments.run`) except the older Colab snapshots at the end.

## Short version

- Giving the model retrieved evidence (few-shot similar schedules from the training projects, or manual passages) is the only change that clearly
  helps: macro F1 goes from about 0.17 to 0.28 to 0.33.
- Splitting the work across agents (c) and adding constraint validation (e) do not change F1 beyond run-to-run noise. Validation does remove
  format failures, so more projects finish, but the score stays the same.
- Roughly half of the retrieval gain comes from five validation projects that have a near-identical project in the training set. Without them
  retrieval still helps (about +0.04 to +0.09), but only `b2` and `d2` are clearly above zero.
- Gemma and Qwen perform alike; gpt-oss is much worse (about 9 of 23 outputs have no dependencies at all).

## How to read the numbers

- **Macro F1** is the mean typed-dependency F1 over all 23 projects. A project that failed or was never attempted counts as 0. Use this one for comparisons.
- **Micro F1** pools edges over completed projects only, so a config that completes fewer projects can look better. Always read it next to the completed count.
- **Completed, failed, empty.** Failed means the output could not be parsed or was cut off. Empty means the run completed but predicted no dependencies.
- **Noise.** Re-running the same seed gives slightly different output (GPU sampling), and seeds differ by up to about 0.02 macro F1. Differences smaller than that mean nothing.
- **Twin projects.** C2016-21, C2016-41, C2014-05, C2016-14 and C2015-04 have a near-identical project in the training set, which retrieval configs can copy.
  The "no twins" column drops them and averages the remaining 18.

## Headline table: Gemma-4-31B-it, validation, prompt v3

Macro F1 per seed. All runs use the same model, prompt and sampling settings; only the named component differs.

| Config | What it is | Seed 42 | Seed 43 | Seed 44 | Mean | Seed 42, no twins |
|---|---|---:|---:|---:|---:|---:|
| a_single | single LLM, no retrieval | 0.163 | 0.170 | 0.181 | 0.172 | 0.186 |
| b1 | + BM25 manual and history passages | 0.239 | 0.294 | 0.309 | 0.281 | 0.199 |
| b2 | + few-shot similar train schedules | 0.319 | 0.319 | 0.317 | 0.318 | 0.266 |
| b3 | + both of the above | 0.297 | 0.316 | 0.313 | 0.309 | 0.228 |
| b4 | + hybrid BM25, dense and reranker | 0.300 | 0.309 | 0.313 | 0.307 | 0.243 |
| c1 | multi-agent, sequential | 0.148 | 0.149 | 0.154 | 0.150 | 0.169 |
| c2 | multi-agent, orchestrator | 0.182 | 0.181 | 0.195 | 0.186 | 0.204 |
| c3 | multi-agent, hierarchical | 0.190 | 0.182 | 0.182 | 0.184 | 0.215 |
| d1 | c1 + retrieval | 0.288 | 0.302 | 0.309 | 0.300 | 0.227 |
| d2 | c2 + retrieval | 0.329 | 0.328 | 0.336 | 0.331 | 0.277 |
| d3 | c3 + retrieval | 0.281 | 0.279 | 0.278 | 0.279 | 0.241 |
| e4 | a_single + format re-ask + hard-violation repair | 0.176 | 0.172 | 0.169 | 0.172 | 0.196 |
| e5 | e4 + soft-violation repair | 0.165 | 0.174 | 0.181 | 0.173 | 0.188 |
| e6 | b2 + format re-ask + hard-violation repair | 0.327 | 0.321 | 0.318 | 0.322 | 0.275 |

Qwen and gpt-oss were run for `a_single` only (same prompt, seeds 42 to 44):

| Model | Seed 42 | Seed 43 | Seed 44 | Mean | Completed per seed | Empty per seed |
|---|---:|---:|---:|---:|---|---|
| Gemma | 0.163 | 0.170 | 0.181 | 0.172 | 21, 22, 23 | 0, 0, 0 |
| Qwen | 0.177 | 0.159 | 0.149 | 0.162 | 23, 22, 21 | 1, 1, 2 |
| gpt-oss | 0.053 | 0.049 | 0.039 | 0.047 | 21, 21, 21 | 9, 9, 10 |

## What the results show

- **Retrieval.** Every b and d config is 0.12 to 0.17 above `a_single` on all projects. The best means are `d2` (0.331) and `b2` (0.318). Without the twin
  projects the paired gain over `a_single` is +0.080 (+0.016 to +0.164) for `b2` and +0.096 (+0.021 to +0.188) for `d2` on seed 42. The other retrieval
  configs have intervals that include zero there. `d2` stays above zero on all three seeds without twins.
- **Multi-agent.** `c1` to `c3` are within noise of the baseline. `c1` is lowest because five projects fail on format errors. Agents on top of
  retrieval (`d`) do not clearly beat plain few-shot retrieval (`b2`). Multi-agent runs make about three times as many LLM calls.
- **Validation (e).** `e4`, `e5` and `e6` complete 23 of 23 projects on every seed, but F1 equals their base config (`e4` 0.172 vs 0.172, `e6` 0.322 vs 0.318).
  The repair loop never ran: Gemma's outputs had no hard violations (cycles, impossible timings, over-capacity). The extra completions come from
  one format re-ask and from the garbled-key repair described below. Soft repair (`e5`) adds about 11 LLM calls per seed and no F1.
- **Models.** Qwen is about 0.01 below Gemma (a few format failures). gpt-oss returns an empty dependency list for about 9 of 23 projects on every seed
  and runs out of GPU memory on the 348-activity project.
- **What limits every config.** Models predict only about 50 to 65% of the reference edges. Retrieval raises that; validation cannot.

## Caveats

- **Garbled-key repair.** Gemma sometimes writes a dependency key with a stray token (`prede서cessor`). The runner now renames such a key when
  exactly one key is missing and exactly one unknown key looks like it (`repair_dependency_keys` in `src/experiments/pipeline.py`); each rename is listed
  in the project's `run.json` notes. Runs made before the repair existed (the Gemma `a_single` seeds, and `b1` to `b4` seed 42 as first run) did not have it, so some
  of their failures are this error. Config b seed 42 also has `rescored/` copies with the repair applied.
- **Unfinished runs.** `b1` seed 42 and `d2` seeds 42 and 44 attempted 22 of 23 projects; their scores are lower bounds. Format failures that stayed failed
  (`c1`, `d1`, `d3` and the `c2` seeds) were not retried.
- **Retries.** Resumed runs retry earlier failures after the unattempted projects. Four failed projects completed this way (`b3` seed 43 C2025-17, `d3` seed 44
  C2025-17, Qwen seed 42 C2015-03, gpt-oss seed 43 C2016-14), so those runs had a second sample on them.
- **Hardware.** The Gemma `a_single` seeds ran on H100; later jobs could land on H100, H200 or A100-80GB. The GPU is not stored per project.
  Qwen used PyTorch fallback kernels (`kernel_policy=fallback_allowed` in `trial.json`) because the optimized kernels do not build on PACE.
- **One model for b to e.** Only `a_single` was run on Qwen and gpt-oss.

## Folder guide

Each run is a folder named `<config>-<model>-<split>-s<seed>`, for example `b2_rag_fewshot-gemma-validation-s42`. It holds:

- `trial.json`: frozen settings, config hash, commit and per-project results
- `summary.json`: totals (completion, F1, duration, tokens, latency)
- `project-results.json`: one row per project
- `projects/<project_id>/`: `schedule.json` and `run.json` (status, tokens, notes), plus `evidence.json` for retrieval runs and `validation.json` for config e

Compare runs with `python -m src.evaluation.compare BASELINE_DIR OTHER_DIR ... [--exclude ghent_C2016-21 ...]` and check repeat-run agreement with
`python -m src.evaluation.consistency DIR_S42 DIR_S43 DIR_S44`. See `../docs/running-experiments.md`.
Config definitions are in `../configs/experiments/`. Plots and extra analyses are in `../analyses/`.

Older folders:

| Folder | What it is |
|---|---|
| `qwen-validation-v3-seed42`, `gemma-validation-v3-seed42` | first Colab runs, 22 of 23 projects (see the last section) |
| `gemma-validation-v3-seed42-pace-h100` | `a_single` seed 42 on the older runner, PACE; kept for comparison only |
| `gpt-oss-validation-v4-seed42-low-bf16-chunk512`, `gpt-oss-validation-v4-seed42-pace-h100` | gpt-oss with the separate v4 prompt; not comparable with the v3 runs above |

## Details by config

### a_single on Gemma (seeds 42, 43, 44)

| Run | Completed | Failed | Macro F1 | Micro F1 | Predicted / reference edges |
|---|---:|---:|---:|---:|---:|
| seed 42 | 21 | 2 | 0.163 | 0.155 | 689 / 1166 |
| seed 43 | 22 | 1 | 0.170 | 0.146 | 747 / 1370 |
| seed 44 | 23 | 0 | 0.181 | 0.150 | 754 / 1454 |
| older runner, seed 42 | 20 | 3 | 0.157 | 0.142 | 633 / 1226 |

Micro F1 and edge counts cover completed projects only. The mean pairwise typed-edge Jaccard between the three seeds is 0.61. Failures are format slips
on different projects in each run. gpt-oss `a_single` failures: C2025-17 (out of memory) and C2015-09. Qwen failures are JSON or schema errors
(C2015-09 unknown dependency endpoint, C2015-03 unterminated string).

### b: single LLM plus retrieval (Kamyar Fatemifar, PACE, Gemma)

`b1` BM25 over manual and history passages, `b2` the two most similar training schedules as worked examples, `b3` both, `b4` hybrid BM25 and dense retrieval
with a reranker. The seed 42 folders hold the run as made and a `rescored/` copy where the garbled-key repair is applied to the saved raw responses
(`python scripts/rescore_key_repair.py RUN_DIR`; PACE scripts are in `scripts/pace/`). `trial.json` commit ids in these folders come from a branch that was
rebuilt before merging, so they do not exist on GitHub.

| Config | Completed | Failed | Pending | Macro F1 | Micro F1 | Duration MAE (days) | Keys renamed |
|---|---:|---:|---:|---:|---:|---:|---:|
| b1 | 21 | 1 | 1 | 0.290 | 0.249 | 5.69 | 5 (all in rescoring) |
| b2 | 23 | 0 | 0 | 0.319 | 0.234 | 6.16 | 3 |
| b3 | 22 | 1 | 0 | 0.305 | 0.235 | 5.59 | 2 (1 in rescoring) |
| b4 | 23 | 0 | 0 | 0.300 | 0.208 | 6.10 | 3 |

As run, before rescoring, `b1` completed 16 (6 failed on the garbled key) and `b3` 21. The remaining failure in `b1` and `b3` is C2012-13, where the model listed the
same link twice. Duration error is not better with retrieval (mean MAE 5.6 to 6.2 days against 4.9 for `a_single` seed 42).

Paired comparison with `a_single` seed 42 (mean per-project F1 difference with a 95% bootstrap interval):

| Run | Macro F1 | Gain over a_single | No twins: macro F1 | No twins: gain |
|---|---:|---|---:|---|
| a_single seed 42 | 0.163 | | 0.186 | |
| b1 rescored | 0.303 | +0.132 (+0.029 to +0.259) | 0.242 | +0.045 (-0.028 to +0.142) |
| b2 | 0.319 | +0.155 (+0.060 to +0.268) | 0.266 | +0.080 (+0.016 to +0.166) |
| b3 rescored | 0.305 | +0.141 (+0.039 to +0.263) | 0.238 | +0.052 (-0.018 to +0.142) |
| b4 | 0.300 | +0.136 (+0.037 to +0.254) | 0.243 | +0.057 (-0.011 to +0.144) |

```
python -m src.evaluation.compare results/a_single-gemma-validation-s42 results/b*-gemma-validation-s42/rescored
python -m src.evaluation.compare results/a_single-gemma-validation-s42 results/b*-gemma-validation-s42/rescored \
    --exclude C2016-21 C2016-41 C2014-05 C2016-14 C2015-04
```

### c and d: multi-agent, with and without retrieval (Julien Maurice, PACE, Gemma)

Paired comparison with the `a_single` run of the same seed. `LLM calls` is per run over all projects.

| Run | Completed | Failed | Macro F1 | Micro F1 | Predicted / reference edges | LLM calls | Gain over a_single (95% CI) |
|---|---:|---:|---:|---:|---:|---:|---|
| c1 sequential s42 | 18 | 5 | 0.148 | 0.178 | 741 / 863 | 62 | -0.015 (-0.048, +0.017) |
| c2 orchestrator s42 | 22 | 1 | 0.182 | 0.178 | 964 / 1233 | 78 | +0.018 (-0.010, +0.045) |
| c3 hierarchical s42 | 23 | 0 | 0.190 | 0.165 | 1295 / 1454 | 70 | +0.026 (-0.006, +0.060) |
| c3 hierarchical s43 | 23 | 0 | 0.182 | 0.155 | 1279 / 1454 | 70 | +0.012 (-0.009, +0.033) |
| c3 hierarchical s44 | 23 | 0 | 0.182 | 0.164 | 1325 / 1454 | 70 | +0.000 (-0.028, +0.028) |
| d1 sequential s42 | 17 | 6 | 0.288 | 0.333 | 580 / 724 | 57 | +0.125 (+0.015, +0.251) |
| d2 orchestrator s42 | 21 | 2 | 0.343 | 0.271 | 1014 / 1065 | 72 | +0.173 (+0.072, +0.292) |
| d3 hierarchical s42 | 21 | 2 | 0.281 | 0.209 | 1292 / 1402 | 70 | +0.118 (+0.024, +0.230) |

The `d2` seed 42 macro F1 here is over the 22 projects it attempted (about 0.33 over all 23, the value in the headline table). C2015-09 (348 activities) exceeded the
12,000-token input limit. `c3` completes all 69 project runs against 66 of 69 for `a_single`. Its mean typed-edge Jaccard across seeds is 0.625 (0.61 for
`a_single`; 0.642 for `d2` over 22 projects). Most `c1` and `d1` failures are the garbled-key error; the orchestrator recovers through revision requests.

### e: validation

`e4` is `a_single` plus a format re-ask (the model sees its own invalid output and the error, up to twice) and a repair loop for hard violations
(cycles, impossible timings, demand above capacity). `e5` also repairs soft violations (resource peaks, missing durations). `e6` is `b2` with the `e4` settings.
Per-seed paired differences from the base config:

| Run | Seed 42 | Seed 43 | Seed 44 |
|---|---|---|---|
| e4 minus a_single | +0.013 (+0.001, +0.029) | +0.002 (-0.016, +0.019) | -0.012 (-0.025, -0.001) |
| e5 minus a_single | +0.002 (-0.012, +0.022) | +0.004 (-0.010, +0.018) | -0.000 (-0.012, +0.012) |
| e6 minus b2 | +0.008 (-0.005, +0.025) | +0.002 (-0.004, +0.010) | +0.000 (-0.010, +0.011) |

`e4` re-asked once on C2011-12 (seeds 42 and 43). The garbled-key repair fixed 2 projects in `e4`, 5 in `e5` and 3 to 5 per seed in `e6` (`b2` had 2 to 5 as well).
Each folder has a `validation.json` per project with the violations found and the repair rounds used (always zero).

## Earlier Colab snapshots (2026-11-13)

First single-LLM runs, seed 42, 22 of 23 validation projects attempted. Qwen and Gemma use prompt v3; gpt-oss uses the separate v4 prompt and generation
settings, so it is not a controlled model comparison. Successful-only metrics; the three sets of successful projects differ.

| Model | Completed | Failed | Pending | Dependency micro F1 | Duration MAE (days) | Duration coverage |
|---|---:|---:|---:|---:|---:|---:|
| Qwen | 19 | 3 | 1 | 0.1629 | 4.3255 | 77.76% |
| Gemma | 21 | 1 | 1 | 0.1652 | 4.8573 | 98.50% |
| gpt-oss v4 | 21 | 1 | 1 | 0.0580 | 5.4176 | 72.65% |

The gpt-oss v4 session stopped at its time budget: C2025-17 failed JSON parsing and C2015-09 (348 activities) was not attempted. The same configuration
rerun on a PACE H100 (`gpt-oss-validation-v4-seed42-pace-h100`) covers all 23 projects: 20 completed, 3 failed (C2025-08 and C2025-17 with malformed or cut-off JSON,
C2015-09 missing a required field), micro F1 0.0412, macro F1 0.0380, 7 completed projects with no predicted dependencies (six of them with 48 or more activities).
The two gpt-oss runs are close (315 vs 319 predicted edges, median F1 0.037 vs 0.042), which gives a feel for run-to-run noise at this scale.

Per-project raw outputs for the Colab runs are in the team Google Drive project folder under `runs/`; the notebooks (`../notebooks/`) expect the checksum-matched
data ZIP shared there. Do not upload model weights, access tokens or raw datasets. Detailed Colab instructions are in `../docs/`.
