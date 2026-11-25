"""Compare experiment runs (any config) on the same projects.

Usage: python -m src.evaluation.compare BASELINE_DIR OTHER_DIR [OTHER_DIR ...] [--json out.json] [--bootstrap 10000]
                                        [--exclude PROJECT_ID ...]
A run dir holds project-results.json (or trial.json). The first dir is the baseline
for paired comparisons. Failed projects count as F1 = 0 (they stay in the denominator);
completed-but-empty predictions are reported separately because they inflate 'completed'.
"""
import argparse
import json
import random
from pathlib import Path


def load_rows(run_dir):
    run_dir = Path(run_dir)
    if (run_dir / "project-results.json").is_file():
        rows = json.loads((run_dir / "project-results.json").read_text(encoding="utf-8"))
    elif (run_dir / "trial.json").is_file():
        rows = json.loads((run_dir / "trial.json").read_text(encoding="utf-8"))["results"]
    else:
        raise SystemExit(f"No project-results.json or trial.json in {run_dir}")
    return {r["project_id"]: r for r in rows}


def f1_or_zero(row):
    return (row.get("dependency_f1") or 0.0) if row and row.get("status") == "completed" else 0.0


def describe(rows):
    done = [r for r in rows.values() if r.get("status") == "completed"]
    pred = sum(r.get("predicted_dependencies") or 0 for r in done)
    ref = sum(r.get("reference_dependencies") or 0 for r in done)
    matched = sum(f1_or_zero(r) * ((r.get("predicted_dependencies") or 0) + (r.get("reference_dependencies") or 0)) / 2 for r in done)
    maes = [r["duration_mae_days"] for r in done if r.get("duration_mae_days") is not None]
    return {"n": len(rows), "completed": len(done), "failed": len(rows) - len(done),
            "empty_predictions": sum(1 for r in done if (r.get("predicted_dependencies") or 0) == 0 and (r.get("reference_dependencies") or 0) > 0),
            "cyclic": sum(bool(r.get("has_directed_cycle")) for r in done),
            "macro_f1_failures_zero": sum(f1_or_zero(r) for r in rows.values()) / len(rows) if rows else None,
            "micro_f1_completed": 2 * matched / (pred + ref) if pred + ref else None,
            "pred_edges": pred, "ref_edges": ref,
            "mean_duration_mae_days": sum(maes) / len(maes) if maes else None,
            "llm_calls": sum(r.get("llm_calls") or (1 if r.get("input_tokens") else 0) for r in rows.values()),
            "output_tokens": sum(r.get("output_tokens") or 0 for r in rows.values()),
            "latency_s": sum(r.get("generation_latency_seconds") or 0 for r in rows.values())}


def paired(base, other, bootstrap=10000, seed=0):
    ids = sorted(base.keys() & other.keys())
    deltas = [f1_or_zero(other[i]) - f1_or_zero(base[i]) for i in ids]
    if not deltas:
        return None
    rng = random.Random(seed)
    means = sorted(sum(rng.choice(deltas) for _ in deltas) / len(deltas) for _ in range(bootstrap))
    return {"projects": len(ids), "mean_f1_delta": sum(deltas) / len(deltas),
            "ci95": [means[int(0.025 * bootstrap)], means[int(0.975 * bootstrap) - 1]],
            "wins": sum(d > 1e-9 for d in deltas), "ties": sum(abs(d) <= 1e-9 for d in deltas),
            "losses": sum(d < -1e-9 for d in deltas)}


def fmt(v):
    return "-" if v is None else f"{v:.3f}" if isinstance(v, float) else str(v)


def run_labels(paths):
    """Folder names, or parent/name where two runs share a name (e.g. every results/<run>/rescored)."""
    names = [Path(p).name for p in paths]
    return [f"{Path(p).parent.name}/{n}" if names.count(n) > 1 else n for p, n in zip(paths, names)]


def drop(rows, exclude):
    """Rows without the excluded projects; ids may be given with or without the 'ghent_' prefix."""
    gone = {e if e.startswith("ghent_") else f"ghent_{e}" for e in exclude} | set(exclude)
    return {pid: r for pid, r in rows.items() if pid not in gone}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("runs", nargs="+", type=Path)
    parser.add_argument("--json", type=Path)
    parser.add_argument("--bootstrap", type=int, default=10000)
    parser.add_argument("--exclude", nargs="+", default=[], metavar="PROJECT_ID",
                        help="leave these projects out of every run (e.g. held-out projects with a train twin)")
    args = parser.parse_args(argv)
    labels = run_labels(args.runs)
    runs = {label: drop(load_rows(p), args.exclude) for label, p in zip(labels, args.runs)}
    stats = {name: describe(rows) for name, rows in runs.items()}
    cols = ["n", "completed", "failed", "empty_predictions", "cyclic", "macro_f1_failures_zero", "micro_f1_completed",
            "pred_edges", "ref_edges", "mean_duration_mae_days", "llm_calls", "output_tokens", "latency_s"]
    print(f"{'run':44s} " + " ".join(f"{c[:11]:>11s}" for c in cols))
    for name, s in stats.items():
        print(f"{name[:44]:44s} " + " ".join(f"{fmt(s[c]):>11s}" for c in cols))
    first, result = labels[0], {"stats": stats, "paired_vs_first": {}, "excluded": args.exclude}
    for label in labels[1:]:
        p = paired(runs[first], runs[label], args.bootstrap)
        result["paired_vs_first"][label] = p
        if p:
            print(f"\n{label} vs {first}: {p['projects']} shared projects, mean F1 delta {p['mean_f1_delta']:+.3f} "
                  f"(95% CI {p['ci95'][0]:+.3f}..{p['ci95'][1]:+.3f}), wins/ties/losses {p['wins']}/{p['ties']}/{p['losses']}")
    if args.json:
        args.json.write_text(json.dumps(result, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
