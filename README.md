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
configs/       Experiment settings and model configuration
data/          Local project inputs and normalized datasets
docs/          Course documents, proposal, and literature review
src/           Project source code
tests/         Tests for data handling, constraints, and evaluation
runs/          Local experiment runs, ignored by Git
artifacts/     Generated reports, figures, and exports, ignored by Git
```

Within `src/`, the early modules follow the planned system boundaries:

- `data` for parsing and normalizing BIM, schedule, and project inputs
- `generation` for the single-agent baseline and shared schedule schema
- `agents` for the orchestrated multi-agent workflow
- `retrieval` for indexing, search, reranking, and evidence handling
- `validation` for graph, temporal, and resource constraint checks
- `evaluation` for alignment, accuracy, consistency, retrieval, and cost metrics

## Near-term work

1. Select a small set of usable project instances and define the common activity-graph schema.
2. Build the single-agent baseline and save structured outputs for repeated runs.
3. Add the retrieval, multi-agent, and validation components independently.
4. Integrate the components, run the planned ablations, and write up quantitative and qualitative findings.

The proposal and literature review in `docs/` provide the current scope. Model training and full-parameter fine-tuning are outside it.

## Single-LLM starter

See [the starter guide](docs/single-llm-starter.md) for the draft Ghent input/output
contract, prompt preparation, saved-response replay, and initial evaluation.
The included examples are synthetic. Live Colab runners and notebooks are available for Qwen, Gemma and GPT-OSS.

```powershell
python -m unittest discover -s tests -v
python -m src.generation.baseline --input examples/synthetic_project.json
```
