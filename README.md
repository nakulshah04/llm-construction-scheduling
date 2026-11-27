# Reliable construction scheduling with LLMs

This project studies whether large language models can generate more reliable construction schedules when generation is split across specialized agents, supported with retrieval, and checked against formal scheduling constraints.

The project treats a schedule as a structured activity graph rather than free-form text. Activities may include links to BIM elements, durations, resources, precedence relationships, and evidence for the decisions that created them.

## View the results

Start with the [results overview](results/README.md). No setup or model run is needed.

| Model | Overall metrics | Per-project outcomes |
|---|---|---|
| Qwen | [Summary](results/qwen-validation-v3-seed42/summary.json) | [Project results](results/qwen-validation-v3-seed42/project-results.json) |
| Gemma | [Summary](results/gemma-validation-v3-seed42/summary.json) | [Project results](results/gemma-validation-v3-seed42/project-results.json) |
| GPT-OSS v4 | [Summary](results/gpt-oss-validation-v4-seed42-low-bf16-chunk512/summary.json) | [Project results](results/gpt-oss-validation-v4-seed42-low-bf16-chunk512/project-results.json) |

All snapshots are **partial: 22 of 23 validation projects attempted**. Qwen has 19 completed and 3 failed; Gemma and GPT-OSS v4 each have 21 completed and 1 failed. Read completion counts and duration coverage alongside the accuracy metrics.

For full saved outputs, open the team's shared Drive project folder, then `runs/qwen-validation-v3-seed42/projects/` `runs/gemma-validation-v3-seed42/projects/`, or `runs/gpt-oss-validation-v4-seed42-low-bf16-chunk512/projects/`. Each attempt contains `run.json` (status), `raw_response.txt` (model output), and, when available, `schedule.json` and `metrics.json`. Access to the shared folder is required.

Execution notebooks are in [notebooks/](notebooks/); experiment instructions are in [docs/](docs/). GPT-OSS v4 uses a revised prompt and generation settings; keep it separate from the original v3 model comparison.

## Research focus

The work compares five configurations:

- single LLM
- single LLM with retrieval
- multi-agent generation
- multi-agent generation with retrieval
- multi-agent generation with retrieval and constraint validation

The main questions are whether these components improve schedule accuracy, agreement across repeated runs, evidence grounding, and constraint satisfaction. The evaluation will also track token use, latency, number of model calls, and estimated cost.

## Repository layout

```text
configs/       Environment pins and experiment configs (configs/experiments/: one JSON per configuration a to e)
data/          Local project inputs and normalized datasets (raw data is ignored by Git)
docs/          Proposal, literature review, architecture.md, running-experiments.md, run guides
scripts/slurm/ sbatch scripts for PACE ICE (run_experiment.sbatch runs any config)
src/           Project source code
tests/         Offline tests (fake LLM), about 157
results/       Saved run summaries committed for the team
runs/          Local experiment runs, ignored by Git
artifacts/     Generated reports, figures, and exports, ignored by Git
```

Within `src/`, the early modules follow the planned system boundaries:

- `generation` for the single-agent baseline, shared schedule schema, local model engines and the `LLM` interface (`llm.py`)
- `experiments` for the shared runner, config loading, the pipeline registry and the CLI (`python -m src.experiments.run`)
- `retrieval` for the leakage-safe corpus, BM25, few-shot similar-schedule retrieval and retrieval metrics
- `agents` for the LangGraph multi-agent pipelines (sequential, orchestrator-worker, hierarchical) and per-agent retrieval
- `validation` for cycle, temporal and resource-capacity checks, the OR-Tools CP-SAT model and the repair loop
- `evaluation` for metrics, `compare` (paired comparison), `consistency` (repeat runs) and plots
- `data` is reserved for parsing and normalizing BIM and project inputs (not started)

## Near-term work

1. Select a small set of usable project instances and define the common activity-graph schema.
2. Build the single-agent baseline and save structured outputs for repeated runs.
3. Add the retrieval, multi-agent, and validation components independently.
4. Integrate the components, run the planned ablations, and write up quantitative and qualitative findings.

The proposal and literature review in `docs/` provide the current scope. Model training and full-parameter fine-tuning are outside it.

## Experiment configurations (a to e)

All five configurations run through one CLI and one runner, so different people can run different experiments and compare them directly.
The architecture, config table, run matrix, PACE commands and the compare/consistency/plot workflow are in
[docs/architecture.md](docs/architecture.md) and [docs/running-experiments.md](docs/running-experiments.md).
Configs b to e have only been tested with a fake model so far; run them on training projects first.

```bash
python -m unittest discover -s tests -v
python -m src.experiments.run --config configs/experiments/c3_multiagent_hierarchical.json --model gemma \
  --data-root data/raw/collected-input/07_test-train --split validation --seed 42 --output-dir runs/c3-gemma-s42
python -m src.evaluation.compare results/gemma-validation-v3-seed42 runs/c3-gemma-s42
```

## Single-LLM starter

See [the starter guide](docs/single-llm-starter.md) for the draft Ghent input/output
contract, prompt preparation, saved-response replay, and initial evaluation.
The included examples are synthetic. Live Colab runners and notebooks are available for Qwen, Gemma and GPT-OSS.

```powershell
python -m unittest discover -s tests -v
python -m src.generation.baseline --input examples/synthetic_project.json
```
