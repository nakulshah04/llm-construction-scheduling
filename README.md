# Reliable construction scheduling with LLMs

CS 7650 project. Given a construction project's activities (names, work packages, available resources), an LLM has to produce a schedule:
precedence links between activities (type and lag), durations and resources. We compare five ways of generating that schedule and score them
against the reference schedules of 159 real projects (the Ghent dataset: 90 train, 23 validation, 46 test). Everything reported so far is on the 23
validation projects; the test split has not been used.

| Config | What it adds | Where |
|---|---|---|
| a | a single LLM call (baseline) | `configs/experiments/a_single.json` |
| b | retrieval: similar training schedules and manual passages in the prompt | `b1` to `b4` |
| c | multi-agent generation (sequential, orchestrator, hierarchical) | `c1` to `c3` |
| d | multi-agent generation with retrieval | `d1` to `d3` |
| e | constraint validation and repair (cycles, timing, resource capacity) plus a re-ask when the output is malformed | `e1` to `e6` |

The main model is Gemma-4-31B-it; the baseline was also run on Qwen3.8-27B and gpt-oss-20b. Each Gemma configuration was run with seeds 42, 43 and 44.

## Results in one table

Macro F1 on typed dependencies over the 23 validation projects (a project that fails counts as 0), mean of three seeds, Gemma-4-31B-it:

| a single | b + retrieval | c multi-agent | d multi-agent + retrieval | e validation on a / on b2 |
|---|---|---|---|---|
| 0.172 | 0.281 to 0.318 | 0.150 to 0.186 | 0.279 to 0.331 | 0.172 / 0.322 |

Retrieval is the only change that clearly helps. Multi-agent generation and validation stay within run-to-run noise (about 0.02) of the config
they are built on, although validation lets every project finish. About half of the retrieval gain comes from five validation projects that have
a near-identical twin in the training set. The full table, per-seed numbers, caveats and what each folder contains are in
[results/README.md](results/README.md). No setup is needed to read it.

## Repository layout

```text
configs/experiments/   one JSON per configuration (a_single, b1 ... e6)
data/                  local project data (the raw dataset is not in Git)
docs/                  proposal, literature review, architecture, how to run experiments, older run guides
notebooks/             Colab notebooks for the first single-LLM runs
results/               saved runs and the results README
analyses/              analysis and plotting scripts for the final write-up
scripts/               Slurm and PACE scripts, rescoring script
src/                   source code (below)
tests/                 offline tests (fake LLM, no GPU needed)
examples/              one synthetic project for smoke runs
```

Inside `src/`:

- `generation/`: baseline prompt, output schema, Ghent adapter, local model engines (Qwen, Gemma, gpt-oss) and the shared `LLM` interface
- `experiments/`: the shared runner, config loading, one module per approach (`approaches/`) and the CLI
- `retrieval/`: leak-free corpus, BM25, few-shot retrieval, hybrid retrieval
- `agents/`: LangGraph multi-agent pipelines
- `validation/`: constraint checks, repair loop, optional CP-SAT model
- `evaluation/`: metrics, paired comparison (`compare`), repeat-run agreement (`consistency`), plots

## Quick start

```bash
pip install -r requirements.txt
python -m unittest discover -s tests          # no GPU needed; a few tests are skipped if optional packages are missing

# smoke run with a fake model on the synthetic example
python -m src.experiments.run --config configs/experiments/a_single.json --model fake \
  --project examples/synthetic_project.json --reference examples/synthetic_reference.json --output-dir runs/smoke

# real run (needs the dataset under data/raw/collected-input and a GPU with at least 75 GB)
python -m src.experiments.run --config configs/experiments/b2_rag_fewshot.json --model gemma \
  --data-root data/raw/collected-input/07_test-train --split validation --seed 42 \
  --output-dir runs/b2_rag_fewshot-gemma-validation-s42

# compare runs (the first folder is the baseline)
python -m src.evaluation.compare results/a_single-gemma-validation-s42 runs/b2_rag_fewshot-gemma-validation-s42
```

Running every configuration, the PACE cluster workflow and the analysis tools are described in
[docs/running-experiments.md](docs/running-experiments.md); the design of each configuration is in [docs/architecture.md](docs/architecture.md).

## Notes

- Runs write to `runs/` (ignored by Git). Finished runs are copied to `results/` (three small files plus the per-project schedules).
- The dataset and model weights are not in the repository. The first Colab runs used a checksum-matched data ZIP kept in the team's Drive folder.
- Model training and fine-tuning are out of scope.
