# Running, comparing and analyzing experiments

All commands run from the repository root. Python 3.11; install with `pip install -r requirements.txt` (the multi-agent graphs
need `langgraph`, validation uses `ortools`; both are optional for the single-LLM baseline and for the tests, which skip what is missing).

## 1. Tests (no GPU, no network)

```bash
python -m unittest discover -s tests -v
```
Runs about 157 tests; tests that need `langgraph` or `ortools` are skipped (not failed) when those are not installed. Every config
also has an offline smoke run using a fake model:

```bash
python -m src.experiments.run --config configs/experiments/e2_validated_repair.json --model fake \
  --project examples/synthetic_project.json --reference examples/synthetic_reference.json --output-dir runs/smoke-e2
```
`--model fake` uses a canned responder per approach; it checks wiring and artifacts, not model quality.

## 2. Run one configuration on real data

```bash
python -m src.experiments.run --config configs/experiments/b2_rag_fewshot.json --model gemma \
  --data-root data/raw/collected-input/07_test-train --split validation --seed 42 \
  --output-dir runs/b2_rag_fewshot-gemma-validation-s42
```
- `--model` is `qwen`, `gemma` or `gpt-oss` (needs a GPU with at least 80 GB, see `docs/` for the PACE setup).
- First run any new config on a few **training** projects to catch prompt/format problems: `--split train --limit 3`.
- `--project-ids ghent_C2016-21 ...` and `--limit N` select projects (smallest first). `--session-seconds` (900 to 10800) stops starting projects that cannot finish in the budget.
- The test split is refused unless `--allow-test` is given; use it once, for the final frozen run.
- Re-running the same command resumes: completed projects are skipped. Changing config, model, seed or split in an existing folder is refused (use a new folder).
- Each trial records the git commit and a dirty flag; commit before a run you intend to report.

Outputs in the run folder: `trial.json`, `summary.json`, `project-results.json` (one row per project), and
`projects/<project_id>/` with `run.json` (status, error, tokens, calls, notes), `input.json`, `raw_response.txt`, `schedule.json`,
`metrics.json`, `diagnostics.json`, `evidence.json`, `calls/NNN/call.json` (every agent call with its exact messages), and
`validation.json` for config e.

## 3. Run on PACE ICE

`scripts/slurm/run_experiment.sbatch` runs any config; submit from the repo root:
```bash
mkdir -p logs
sbatch --job-name=b2-gemma --export=ALL,CONFIG=b2_rag_fewshot,MODEL=gemma,SEED=42 scripts/slurm/run_experiment.sbatch
sbatch --array=1-3 --job-name=a-gemma --export=ALL,CONFIG=a_single,MODEL=gemma scripts/slurm/run_experiment.sbatch   # seeds 42, 43, 44
```
Output goes to `runs/${CONFIG}-${MODEL}-${SPLIT}-s${SEED}`; each job runs two resumed sessions (the trial scripts cap one session at 3 h).
Install the extra packages once in the PACE env: `pip install langgraph==1.2.19 ortools==9.14.6206`. Check `squeue -u $USER` and `logs/`.

## 4. Compare runs

```bash
python -m src.evaluation.compare results/gemma-validation-v3-seed42 runs/b2_rag_fewshot-gemma-validation-s42 runs/c3_multiagent_hierarchical-gemma-validation-s42
```
The first directory is the baseline. The table gives per run: projects, completed, failed, completed-but-empty (zero predicted edges where the
reference has some), cycles, macro F1 (failures count as 0), micro F1 on completed projects, edge counts, mean duration MAE, LLM calls, output tokens,
latency. Below it, per other run: mean paired F1 difference on shared projects with a 95% bootstrap CI and wins/ties/losses. Add `--json out.json` to save.

How to read it: report completion, failures and empty predictions next to every F1; compare configs on the **same projects and model**;
a config that completes more projects can look worse on success-only metrics, so use the macro (failures = 0) column for headline claims.

## 5. Repeat-run consistency (RQ1)

Run the same config with seeds 42, 43, 44 (the array job above), then:
```bash
python -m src.evaluation.consistency runs/a_single-gemma-validation-s42 runs/a_single-gemma-validation-s43 runs/a_single-gemma-validation-s44
```
Prints per project the mean pairwise typed-edge Jaccard and F1 between runs and the duration coefficient of variation.

## 6. Plots

```bash
python -m src.evaluation.plot_baseline --results-dir results --out artifacts/figures     # saved snapshots
python -m src.evaluation.plot_baseline --results-dir runs --out artifacts/figures-new     # fresh runs
```
Writes per-project F1, quality versus size, run outcomes (acyclic, cyclic, completed-but-empty, failed), and cost charts.

## 7. Retrieval quality

```bash
python -m src.retrieval.eval --data-root data/raw/collected-input/07_test-train \
  --queries data/raw/collected-input/04_evaluation/retrieval_queries.jsonl [--labels labels.jsonl] --k 5
```
Without labels this only reports candidate coverage; with `{"query_id", "relevant": [chunk ids]}` rows it reports Recall@k, MRR, nDCG@k.

## 8. Bring PACE results back and share them

```bash
rsync -av nshah466@login-ice.pace.gatech.edu:'~/scratch/llm-construction-scheduling/runs/<run>/{trial.json,summary.json,project-results.json}' results/<run>/
```
(replace the user and path with yours; the destination must be the last argument). Commit only these three small files per run under `results/`
and add a row to `results/README.md`; raw per-project artifacts stay on scratch and should be archived to the team Drive before the semester ends
(scratch is wiped afterwards).

## 9. Suggested run matrix

Fill in the owner column so nobody duplicates a run. Order: smoke on train, then validation seed 42, then seeds 43 and 44 for the configs worth repeating.

| Config | Command value `CONFIG=` | Model | Seeds | Owner  |
|---|---|---|---|--------|
| a single | `a_single` | gemma | 42, 43, 44 |        |
| b | `b1_rag_bm25`, `b2_rag_fewshot`, `b3_rag_both`, `b4_rag_hybrid` | gemma | 42 | Kamyar |
| c | `c1_multiagent_sequential`, `c2_multiagent_orchestrator`, `c3_multiagent_hierarchical` | gemma | 42 | Julien |
| d | `d1_rag_sequential`, `d2_rag_orchestrator`, `d3_rag_hierarchical` | gemma | 42 | Julien |
| e | `e1_validated_detect`, `e2_validated_repair`, `e3_validated_repair_hierarchical`, `e4_single_validated_repair` | gemma | 42 |        |

Gemma is used as the shared model because it completed the most validation projects with the strongest F1 so far (0.165 micro, 21 of 22 completed); repeat the best configs on a
second model afterwards.

## 10. Reproducibility checklist

- Same split, model revision, sampling settings and base prompt across configs you compare; only the studied component may differ.
- Commit first; the trial records the commit and whether `src`/`configs` were dirty.
- One output folder per code or config version; never edit files inside a run you plan to resume.
- Develop and debug on train, select on validation, run test once at the end with `--allow-test`.
- Report completion rate, failures and empty predictions with every metric; one seed is not repeated-run reliability.
