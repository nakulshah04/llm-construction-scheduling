"""Run one experiment configuration.

Examples:
  python -m src.experiments.run --config configs/experiments/a_single.json --model fake \
      --project examples/synthetic_project.json --reference examples/synthetic_reference.json --output-dir runs/smoke
  python -m src.experiments.run --config configs/experiments/a_single.json --model gemma \
      --data-root data/raw/collected-input/07_test-train --split validation --seed 42 --output-dir runs/a-gemma-v3-s42
"""
import argparse
from pathlib import Path

from src.experiments import pipeline as pipelines
from src.experiments.config import load_config
from src.experiments.runner import load_project_file, load_projects, run_experiment
from src.generation.llm import FakeLLM, make_engine


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", required=True, type=Path)
    parser.add_argument("--model", required=True, choices=("qwen", "gemma", "gpt-oss", "fake"))
    parser.add_argument("--output-dir", required=True, type=Path)
    parser.add_argument("--data-root", type=Path)
    parser.add_argument("--split", default="validation", choices=("train", "validation", "test"))
    parser.add_argument("--allow-test", action="store_true", help="Final frozen run only")
    parser.add_argument("--project", type=Path, help="Single project JSON instead of a split")
    parser.add_argument("--reference", type=Path)
    parser.add_argument("--project-ids", nargs="*")
    parser.add_argument("--limit", type=int)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--session-seconds", type=int, help="Stop starting projects that cannot finish in this budget (900..10800)")
    args = parser.parse_args(argv)
    if args.session_seconds is not None and not 900 <= args.session_seconds <= 10800:
        parser.error("--session-seconds must be 900..10800")
    config = load_config(args.config)
    pipelines.load_approaches()
    if args.project:
        projects, split = load_project_file(args.project, args.reference), "file"
    else:
        if not args.data_root:
            parser.error("--data-root is required unless --project is given")
        projects, split = load_projects(args.data_root, args.split, args.allow_test), args.split
    if args.project_ids:
        projects = [p for p in projects if p["project_id"] in set(args.project_ids)]
    if args.limit:
        projects = projects[:args.limit]
    if args.model == "fake":
        llm = FakeLLM(pipelines.FAKE_RESPONDERS[config["approach"]])
    else:
        llm = make_engine(args.model)
    out = run_experiment(config, projects, llm, args.output_dir, model=args.model, split=split, seed=args.seed,
                         session_seconds=args.session_seconds)
    print(f"Results in {out} (summary.json, project-results.json, trial.json)")


if __name__ == "__main__":
    main()
