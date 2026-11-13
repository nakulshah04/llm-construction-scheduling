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
