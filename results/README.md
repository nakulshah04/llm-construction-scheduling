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

## c (multi-agent) and d (multi-agent + RAG) (PACE H100, Gemma-4-31B-it, validation, prompt v3)

Run by Julien Maurice on the experiment runner. Paired comparison against the a_single run with the same seed
(`python -m src.evaluation.compare`); delta is mean per-project F1 with 95% bootstrap CI. d2 seeds 43 and 44 are still
running and will be added.

| Run | Completed | Failed | Empty | Macro F1 (failures = 0) | Micro F1* | Pred/ref edges* | LLM calls | Delta F1 vs a_single [95% CI] | W/T/L |
|---|---:|---:|---:|---:|---:|---:|---:|---|---|
| c1 sequential s42 | 18 | 5 | 0 | 0.148 | 0.178 | 741/863 | 62 | -0.015 [-0.048, +0.017] | 9/1/13 |
| c2 orchestrator s42 | 22 | 1 | 0 | 0.182 | 0.178 | 964/1233 | 78 | +0.018 [-0.010, +0.045] | 13/1/9 |
| c3 hierarchical s42 | 23 | 0 | 0 | 0.190 | 0.165 | 1295/1454 | 70 | +0.026 [-0.006, +0.060] | 14/1/8 |
| c3 hierarchical s43 | 23 | 0 | 0 | 0.182 | 0.155 | 1279/1454 | 70 | +0.012 [-0.009, +0.033] | 10/2/11 |
| c3 hierarchical s44 | 23 | 0 | 0 | 0.182 | 0.164 | 1325/1454 | 70 | +0.000 [-0.028, +0.028] | 11/1/11 |
| d1 RAG sequential s42 | 17 | 6 | 0 | 0.288 | 0.333 | 580/724 | 57 | +0.125 [+0.015, +0.251] | 13/2/8 |
| d2 RAG orchestrator s42 | 21 | 2** | 0 | 0.343** | 0.271 | 1014/1065 | 72 | +0.173 [+0.072, +0.292] | 17/0/5 |
| d3 RAG hierarchical s42 | 21 | 2 | 0 | 0.281 | 0.209 | 1292/1402 | 70 | +0.118 [+0.024, +0.230] | 15/0/8 |

*Successful projects only. **d2 s42: `ghent_C2015-09` (348 activities) failed once with "Input exceeds the 12000-token run limit";
on resume the runner drops failed rows for retry and the retry never fit the session budget, so summary.json shows it as pending.
Counted here as failed; macro F1 0.343 is over 22 projects (about 0.33 over 23).

- c is within seed noise of the baseline on all three seeds (c3 delta +0.026, +0.012, +0.000); its gain is reliability:
  c3 completes 69/69 project runs vs 66/69 for a_single. Mean pairwise typed-edge Jaccard across c3 seeds is 0.625 (a_single 0.61).
- d is clearly above the baseline on seed 42 (CIs exclude 0). Whether the gain comes from retrieval or from the multi-agent
  split needs the b (single LLM + RAG) runs.
- Most c1/d1 failures are `Each dependency requires predecessor, successor, type, lag_days`: Gemma emits a corrupted key
  `"prede서cessor"` in 1 edge out of 30 to 90, which fails the whole project under strict parsing (the baseline is hit too).
  The orchestrator recovers through revision. `ghent_C2025-17` and `ghent_C2015-09` exceed the 12k token limit in several configs.
- c and d cost about 3x the LLM calls of the baseline.