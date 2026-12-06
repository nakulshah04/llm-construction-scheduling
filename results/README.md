# Saved single-LLM validation results

Snapshot from Google Drive on 2026-11-13. All three saved trials are PARTIAL (22 of 23
validation projects attempted); one project remains pending in each. No test-set
results are included. Qwen and Gemma use v3; GPT-OSS uses the separate v4-estimates
prompt and repaired generation settings. All use seed 42.

| Model | Completed | Failed | Pending | Dependency micro-F1* | Duration MAE days* | Duration coverage* |
|---|---:|---:|---:|---:|---:|---:|
| Qwen | 19 | 3 | 1 | 0.1629 | 4.3255 | 77.76% |
| Gemma | 21 | 1 | 1 | 0.1652 | 4.8573 | 98.50% |
| GPT-OSS v4 | 21 | 1 | 1 | 0.0580 | 5.4176 | 72.65% |

*Successful-only metrics; completion/failure counts must accompany them. Different
successful subsets make these provisional, not a matched-project model ranking.
GPT-OSS v4 also uses a different prompt, so this is not a controlled model-only comparison.
One seed does not measure repeated-run reliability. Completed does not imply
constraint-valid or accurate. See project-results.json for cycle flags and errors.

Each directory contains the saved summary, frozen trial settings and hashes,
per-project outcome records, and pending plan. Paths are relative to the original
trial directory; per-project raw artifacts remain in the team's Drive project
folder under runs/. They are not embedded in this compact results snapshot.

## a_single repeat-run baseline (PACE H100, Gemma-4-31B-it, validation, prompt v3)

Seeds 42, 43, 44 on the new experiment runner; all 23 projects attempted in each. Seed 43
needed a resume (the runner then tried the 348-activity project before retrying failures).
`gemma-validation-v3-seed42-pace-h100` is the earlier legacy-runner PACE run with the same seed.

| Run | Completed | Failed | Empty | Macro F1 (failures = 0) | Micro F1* | Pred/ref edges* |
|---|---:|---:|---:|---:|---:|---:|
| seed 42 | 21 | 2 | 0 | 0.163 | 0.155 | 689/1166 |
| seed 43 | 22 | 1 | 0 | 0.170 | 0.146 | 747/1370 |
| seed 44 | 23 | 0 | 0 | 0.181 | 0.150 | 754/1454 |
| legacy seed 42 | 20 | 3 | 0 | 0.157 | 0.142 | 633/1226 |

*Successful projects only. Mean pairwise typed-edge Jaccard across the three seeds is 0.61
(`python -m src.evaluation.consistency`). Same-seed reruns are not bit-identical (GPU sampling), so
treat seed noise as about +/-0.02 macro F1. Failures are format slips on different projects each run.

## Code and execution

Source: src/generation and src/evaluation. Tests: `python -m unittest discover -s tests -v`.
Colab notebooks: ../notebooks/. Start with colab_validation.ipynb (Qwen),
colab_gemma_validation.ipynb (Gemma), or colab_gpt_oss_validation_v4.ipynb
(separate GPT-OSS v4 experiment; partial results included here).

The notebooks expect the checksum-matched ZIP already shared in the team's Drive
project folder. ZIPs contain the authorized local dataset snapshot and are not
published in Git. Obtain the Collected Input/07_test-train data through the team's
existing shared source. Do not upload model weights, access tokens or raw datasets.
For another Drive layout, adapt PROJECT_ROOT in a copied notebook. Keep frozen
source/data/prompt configurations separate when reproducing older experiments.
Detailed runtime, budget and resuming instructions are in ../docs/.

## GPT-OSS v4 snapshot

[Summary](gpt-oss-validation-v4-seed42-low-bf16-chunk512/summary.json) ·
[Project outcomes](gpt-oss-validation-v4-seed42-low-bf16-chunk512/project-results.json)

The session paused at its time budget. C2025-17 failed JSON parsing; C2015-09
(348 activities) remains unattempted. The pending plan was regenerated from the
saved trial records because the pre-run plan can be stale. All 22 saved attempt
folders were confirmed in Drive. The original trial outputs remain there under
`runs/gpt-oss-validation-v4-seed42-low-bf16-chunk512/projects/`.

## PACE ICE rerun (2026-11-17)

`gpt-oss-validation-v4-seed42-pace-h100/` is the same gpt-oss v4 configuration rerun on an H100 on PACE ICE, now covering all 23 validation
projects (`summary.json`, `trial.json`, `project-results.json`; raw per-project artifacts are on the team's scratch space).

| Model | Completed | Failed | Dependency micro-F1* | Macro F1 (failures = 0) | Duration MAE days* | Empty predictions |
|---|---:|---:|---:|---:|---:|---:|
| GPT-OSS v4 (PACE H100) | 20 | 3 | 0.0412 | 0.0380 | 6.04 | 7 |

Failures: `C2025-08` and `C2025-17` (JSON cut off or malformed at 9k to 13k characters), `C2015-09` (an activity missing a required field).
"Empty predictions" are completed projects with zero predicted dependencies although the reference has edges (six of the seven have 48 or more
activities); they are counted as completed but score F1 = 0. The earlier Colab snapshot above covered 22 projects; the two runs are close
(315 vs 319 predicted edges, median F1 0.037 vs 0.042) but not identical, so treat run-to-run differences at this scale as noise until repeated seeds exist.

## Naming new runs

New runs written by `src.experiments.run` use `<config>-<model>-<split>-s<seed>` (for example `c3_multiagent_hierarchical-gemma-validation-s42`) and contain
`trial.json`, `summary.json` and `project-results.json`; copy those three files into `results/<run>/` and add a row here. Compare with
`python -m src.evaluation.compare`; see `docs/running-experiments.md`.

## Combined table, configs a to e (Gemma-4-31B-it, validation, prompt v3)

Macro F1 over all 23 validation projects; a failed or unattempted project counts as 0 (so this differs slightly from `compare` for runs that
attempted 22, i.e. b1 and d2). "No twins" drops the five validation projects that have a train twin (C2016-21, C2016-41, C2014-05, C2016-14,
C2015-04), which retrieval configs can copy, and averages over the remaining 18. Every config now has seeds 42 to 44. Some runs stopped on the session time budget before reaching every project (attempted of 23: b1 seed 42 and 44 at 22,
b3 seed 43 at 22, b4 seed 43 at 22, c2 seeds 43 and 44 at 22, d2 seed 42 and 44 at 22, d3 seeds 43 and 44 at 20), so those values are lower bounds.

| config | what it is | completed (seed 42) | seed 42 | seed 43 | seed 44 | mean | seed 42, no twins |
|---|---|---|---|---|---|---|---|
| a_single | single LLM | 21 | 0.163 | 0.170 | 0.181 | 0.172 | 0.186 |
| e4 | single + format re-ask + hard repair | 23 | 0.176 | 0.172 | 0.169 | 0.172 | 0.196 |
| e5 | e4 + soft repair | 23 | 0.165 | 0.174 | 0.181 | 0.173 | 0.188 |
| e6 | b2 (few-shot retrieval) + format re-ask + hard repair | 23 | 0.327 | 0.321 | 0.318 | 0.322 | 0.275 |
| b1 | RAG, BM25 | 16 | 0.239 | 0.294 | 0.308 | 0.280 | 0.199 |
| b2 | RAG, few-shot | 23 | 0.319 | 0.319 | 0.317 | 0.318 | 0.266 |
| b3 | RAG, BM25 + few-shot | 21 | 0.297 | 0.309 | 0.313 | 0.306 | 0.228 |
| b4 | RAG, hybrid | 23 | 0.300 | 0.308 | 0.313 | 0.307 | 0.243 |
| c1 | multi-agent, sequential | 18 | 0.148 | 0.149 | 0.154 | 0.150 | 0.169 |
| c2 | multi-agent, orchestrator | 22 | 0.182 | 0.181 | 0.195 | 0.186 | 0.204 |
| c3 | multi-agent, hierarchical | 23 | 0.190 | 0.182 | 0.182 | 0.184 | 0.215 |
| d1 | RAG + sequential | 17 | 0.288 | 0.302 | 0.309 | 0.300 | 0.227 |
| d2 | RAG + orchestrator | 21 | 0.329 | 0.328 | 0.336 | 0.331 | 0.277 |
| d3 | RAG + hierarchical | 21 | 0.281 | 0.275 | 0.262 | 0.273 | 0.241 |

- Only retrieval separates from the baseline: b and d are 0.12 to 0.17 above a_single on all projects, and still 0.04 to 0.09 above it without the
  twin projects (a_single 0.186; b2 0.266, d2 0.277). The paired intervals without twins (compare with `--exclude` on the five ids) exclude zero only for b2
  (+0.080, +0.016 to +0.164) and d2 (+0.096, +0.021 to +0.188); c3, d1 and d3 cross zero.
- Multi-agent without retrieval (c) and validation (e) stay within about 0.03 of a_single, which is inside the seed noise of roughly 0.02. c3 and e4
  are the only rows with repeat seeds besides a_single, and neither moves.
- Putting agents on top of retrieval (d) does not beat plain few-shot retrieval (b2) on seed 42 (0.329 vs 0.319). d2 is the highest row and is stable
  across seeds (0.329, 0.328, 0.336; typed-edge Jaccard 0.642 over 22 projects vs 0.61 for a_single). Without twins its paired delta vs a_single
  excludes zero on all three seeds: +0.096 (+0.020 to +0.190), +0.082 (+0.012 to +0.166), +0.079 (+0.008 to +0.163).
- With three seeds the grouping holds: b and d are 0.27 to 0.33, a, c and e are 0.15 to 0.19. The spread across seeds inside a config is mostly under
  0.01 (b1 is the exception because seed 42 missed projects), well below the gap between the groups.
- Best single config by mean is d2 (0.331), then b2 (0.318); adding agents to retrieval gives no clear gain over b2.
- e6 (validation on top of b2) completes 23 of 23 on all three seeds, and its mean is 0.322 against 0.318 for b2. Paired per-seed gains over b2 are
  +0.008 (-0.005 to +0.025), +0.002 (-0.004 to +0.010) and +0.000 (-0.010 to +0.011), so there is no measurable effect. The repair loop never ran
  (no hard violations in any of the 69 outputs, 0 format re-asks). The small differences come from the garbled-key repair (3 to 5 projects per seed),
  which b2 seeds 42 to 44 do not have in their saved runs.
- Not yet run: resumes for the runs above that did not reach every project.
