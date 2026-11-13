# Reliable construction scheduling with LLMs

This project studies whether large language models can generate more reliable construction schedules when generation is split across specialized agents, supported with retrieval, and checked against formal scheduling constraints.

The project treats a schedule as a structured activity graph rather than free-form text. Activities may include links to BIM elements, durations, resources, precedence relationships, and evidence for the decisions that created them.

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
The included examples are synthetic. No live model/provider is configured yet.

```powershell
python -m unittest discover -s tests -v
python -m src.generation.baseline --input examples/synthetic_project.json
```
