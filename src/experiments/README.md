# src/experiments

Shared runner for every configuration. Add an approach by creating `approaches/<name>.py` that registers a factory with
`@register("<approach>", fake=<offline responder>)` (see `approaches/rag.py`), then add a JSON in `configs/experiments/`.
`pipeline.py` defines `PipelineResult` and the registry, `runner.py` the trial loop and artifacts, `run.py` the CLI.
Full guide: `docs/running-experiments.md`; design: `docs/architecture.md`.
