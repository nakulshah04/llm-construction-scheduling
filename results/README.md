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

## Config b (single LLM plus retrieval), Gemma, PACE ICE (2026-11-19)

`b1_rag_bm25`, `b2_rag_fewshot`, `b3_rag_both` and `b4_rag_hybrid` (`*-gemma-validation-s42/`) ran on all 23 validation projects with
the same shared runner, model, prompt, sampling settings and seed as the `a_single` seed 42 run above. Each folder holds the run as made (`trial.json`,
`summary.json`, `project-results.json`; b1 ran before the garbled-key repair existed, b2 to b4 with its first version) and a
`rescored/` copy that applies the current repair (`repair_dependency_keys` and `garbled_key` in `src/experiments/pipeline.py`,
commit ba849e5) to the saved raw responses. Each `trial.json` records the commit its run used; those ids come from the branch
before it was rebuilt for merging, so they do not exist on GitHub. The runner applies the repair at parse time, so the rescored
files are what a rerun with the current code gives; every completed project
was replayed first and scored the same as on PACE. `repairs.json` lists each renamed key. To rebuild a `rescored/` folder from a
trial that still has its raw responses: `python scripts/rescore_key_repair.py RUN_DIR`. The PACE scripts are in `scripts/pace/`.
`projects/<id>/` holds each project's `schedule.json`, `run.json` and `evidence.json` (ids and scores of the retrieved passages), plus
`raw_response.txt` for projects that failed; the repaired projects have their `schedule.json` and `run.json` under `rescored/projects/`.

| Config | Evidence in the prompt | Completed | Failed | Pending | Macro F1 (23, failures = 0) | Micro F1* | Duration MAE days* | Keys renamed |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| b1 | BM25 manual and history passages | 21 | 1 | 1 | 0.290 | 0.249 | 5.69 | 5 (all in rescoring) |
| b2 | similar train schedules (few-shot) | 23 | 0 | 0 | 0.319 | 0.234 | 6.16 | 3 |
| b3 | both of the above | 22 | 1 | 0 | 0.305 | 0.235 | 5.59 | 2 (1 in rescoring) |
| b4 | hybrid BM25 + dense, reranked windows | 23 | 0 | 0 | 0.300 | 0.208 | 6.10 | 3 |

As run, before rescoring, b1 completed 16 (6 failed on the garbled key, micro F1 0.270) and b3 completed 21 (C2025-08 failed on it).
The failure left in b1 and b3 is C2012-13, where the model listed the same link twice (`Duplicate typed dependency`); b1's pending
project is C2015-09, which did not fit the session's time budget.

Against `a_single` seed 42, on all validation projects and without the five that have a train twin (C2016-21, C2016-41,
C2014-05, C2016-14, C2015-04), which configs that see train schedules can copy. Macro F1 counts failures as 0 over the projects a
run attempted (b1 never reached C2015-09); the paired gain is the mean per-project F1 difference with a 95% bootstrap interval:

```
python -m src.evaluation.compare results/a_single-gemma-validation-seed42-pace-h100 results/b*-gemma-validation-s42/rescored
python -m src.evaluation.compare results/a_single-gemma-validation-seed42-pace-h100 results/b*-gemma-validation-s42/rescored \
    --exclude C2016-21 C2016-41 C2014-05 C2016-14 C2015-04
```

| Run | Completed | Macro F1 | Micro F1* | Paired gain over a | No twins: completed | Macro F1 | Micro F1* | Paired gain over a |
|---|---:|---:|---:|---|---:|---:|---:|---|
| a_single seed 42 | 21 of 23 | 0.163 | 0.155 | | 16 of 18 | 0.186 | 0.182 | |
| b1 rescored | 21 of 22 | 0.303 | 0.249 | +0.132 (+0.029 to +0.259) | 16 of 17 | 0.242 | 0.198 | +0.045 (-0.028 to +0.142) |
| b2 | 23 of 23 | 0.319 | 0.234 | +0.155 (+0.060 to +0.268) | 18 of 18 | 0.266 | 0.193 | +0.080 (+0.016 to +0.166) |
| b3 rescored | 22 of 23 | 0.305 | 0.235 | +0.141 (+0.039 to +0.263) | 17 of 18 | 0.238 | 0.174 | +0.052 (-0.018 to +0.142) |
| b4 | 23 of 23 | 0.300 | 0.208 | +0.136 (+0.037 to +0.254) | 18 of 18 | 0.243 | 0.165 | +0.057 (-0.011 to +0.144) |

Every b config beats a on dependency F1 over all projects. Without the twin projects only b2's interval stays above zero; b1, b3
and b4 gain about +0.05 with intervals that cross zero. Duration error is not better (mean MAE 5.6 to 6.2 days for b against 4.9
for a seed 42, successful projects only). The a seeds span 0.163 to 0.181 macro F1, so differences between b configs of a few
hundredths are within run-to-run noise. Two a_single failures are the same dependency-key error (C2015-09 in seed 42, C2012-13 in
seed 43); their raw responses are not in this repository, so a is not rescored here. The older Colab Gemma run
(`gemma-validation-v3-seed42`, 22 projects) gives the same picture (gains of +0.135 to +0.154 over the projects both completed).

## Cross-model baseline and config e (2026-11-26)

Directories `a_single-{qwen,gpt-oss}-validation-s{42,43,44}` and `e{4,5}_single_validated_repair*-gemma-validation-s{42,43,44}` hold `trial.json`,
`summary.json`, `project-results.json` and per-project `schedule.json`/`run.json` (plus `validation.json` for e). They were run with prompt v3 on the
new runner on PACE ICE (H100/H200/A100-80GB allowed), seeds 42 to 44, 23 validation projects. Macro F1 counts failed or unattempted projects as 0.

| config / model | seed 42 | seed 43 | seed 44 | mean (sd) | completed per seed | empty per seed |
|---|---|---|---|---|---|---|
| a_single Gemma | 0.163 | 0.170 | 0.181 | 0.172 (0.009) | 21, 22, 23 | 0 |
| a_single Qwen* | 0.171 | 0.159 | 0.149 | 0.160 (0.011) | 21, 22, 21 | 1, 1, 2 |
| a_single gpt-oss | 0.053 | 0.047 | 0.039 | 0.047 (0.007) | 21, 20, 21 | 9, 9, 10 |
| e4 Gemma (format re-ask + hard repair) | 0.176 | 0.172 | 0.169 | 0.172 (0.004) | 23, 23, 23 | 0 |
| e5 Gemma (e4 + soft repair) | 0.165 | 0.174 | 0.181 | 0.173 (0.008) | 23, 23, 23 | 0 |

\*Qwen ran on torch fallback kernels (`kernel_policy=fallback_allowed`, no causal-conv1d on PACE). After a second resume it attempted 22, 23 and 23 of 23 projects
(seed 42 still lacks one project, which counts as 0); the failures are JSON/schema errors (C2015-03 unterminated string in seeds 42 and 44, C2015-09 unknown dependency endpoint in seeds 43 and 44).
gpt-oss seed 43 attempted 22. gpt-oss ran the v3 prompt on the new runner, so it is not comparable with the older v4 snapshot below.

- Gemma and Qwen are within noise of each other (Qwen is 0.01 to 0.02 lower, from up to two format failures per seed). gpt-oss is clearly worse: about 9 of 23 projects
  complete with zero edges in every seed, and the 348-activity project runs out of GPU memory (recorded as a failed project).
- e4 and e5 complete 23 of 23 projects on every seed, but mean F1 equals the baseline (0.172, 0.173 vs 0.172). Per-seed paired deltas of e4 are
  +0.013, +0.002 and -0.012 (the 95% intervals straddle zero or flip sign), so there is no F1 effect beyond run-to-run noise (about 0.02).
- The completion gain comes from format rescues, not constraint repair: the repair loop never ran (0 hard violations on real Gemma output).
  e4 re-asked once on C2011-12 (seeds 42, 43) and a teammate's garbled-key repair (`repair_dependency_keys`, shared by every single-base run
  since 5fdbf66) fixed 2 projects for e4 and 5 for e5 (C2012-13, C2015-09, C2025-08, C2025-17), the same key errors that failed a_single.
  The a_single seeds above pre-date that repair, so they are not matched on it.
- Soft repair (e5) adds about 11 LLM calls per seed and no measurable F1.
- Edge under-generation remains the main loss for every config (predicted edges are about 50 to 60% of the reference count); validation cannot fix that.
