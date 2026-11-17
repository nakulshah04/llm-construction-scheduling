"""Plot saved single-LLM trial results (results/*/project-results.json).

Usage: python -m src.evaluation.plot_baseline [--results-dir results] [--out artifacts/single-llm-figures]
Failed projects are scored 0 in the per-project chart and kept in the outcome counts.
"""
import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

COLORS = ["#4c72b0", "#dd8452", "#55a868", "#8172b3", "#c44e52"]


def load_runs(results_dir):
    runs = {}
    for path in sorted(Path(results_dir).glob("*/project-results.json")):
        rows = json.loads(path.read_text(encoding="utf-8"))
        runs[path.parent.name] = {r["project_id"]: r for r in rows}
    if not runs:
        raise SystemExit(f"No project-results.json under {results_dir}")
    return runs


def ok(row):
    return row is not None and row.get("status") == "completed"


def save(fig, out, name):
    fig.tight_layout()
    fig.savefig(out / name, dpi=150)
    plt.close(fig)


def per_project_f1(runs, out):
    ids = sorted({p for d in runs.values() for p in d}, key=lambda p: p.split("_")[-1])
    width = 0.8 / len(runs)
    fig, ax = plt.subplots(figsize=(12, 4.5))
    for i, (name, rows) in enumerate(runs.items()):
        xs = np.arange(len(ids)) + (i - (len(runs) - 1) / 2) * width
        ax.bar(xs, [rows[p]["dependency_f1"] if ok(rows.get(p)) else 0 for p in ids],
               width, label=name, color=COLORS[i % len(COLORS)])
        for x, p in zip(xs, ids):
            if p in rows and not ok(rows[p]):
                ax.text(x, 0.005, "x", ha="center", color="red", fontsize=8)
    ax.set_xticks(range(len(ids)))
    ax.set_xticklabels([p.replace("ghent_", "") for p in ids], rotation=70, fontsize=8)
    ax.set(ylabel="Dependency F1", title="Per-project dependency F1 (red x = failed run, scored 0)")
    ax.legend(fontsize=8)
    save(fig, out, "dep_f1_per_project.png")


def size_vs_quality(runs, out):
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    for i, (name, rows) in enumerate(runs.items()):
        pts = [(r["reference_dependencies"], r["dependency_f1"], r.get("duration_mae_days"))
               for r in rows.values() if ok(r) and r.get("reference_dependencies")]
        if pts:
            x, f1, mae = zip(*pts)
            axes[0].scatter(x, f1, c=COLORS[i % len(COLORS)], label=name)
            axes[1].scatter(x, [np.nan if v is None else v for v in mae], c=COLORS[i % len(COLORS)])
    for ax, label in zip(axes, ["Dependency F1", "Duration MAE (days)"]):
        ax.set(xscale="log", xlabel="Reference dependencies (project size)", ylabel=label)
    axes[0].legend(fontsize=8)
    fig.suptitle("Quality vs project size")
    save(fig, out, "size_vs_quality.png")


def outcomes(runs, out):
    def empty(r):
        return ok(r) and (r.get("predicted_dependencies") or 0) == 0 and (r.get("reference_dependencies") or 0) > 0
    cats = [("completed, acyclic", lambda r: ok(r) and not empty(r) and not r.get("has_directed_cycle"), "#55a868"),
            ("completed, cyclic", lambda r: ok(r) and not empty(r) and r.get("has_directed_cycle"), "#e5c07b"),
            ("completed but empty (0 edges)", empty, "#8c8c8c"),
            ("failed / incomplete", lambda r: not ok(r), "#c44e52")]
    fig, ax = plt.subplots(figsize=(7, 4))
    bottom = np.zeros(len(runs))
    for label, test, color in cats:
        vals = np.array([sum(bool(test(r)) for r in rows.values()) for rows in runs.values()])
        ax.bar(list(runs), vals, bottom=bottom, label=label, color=color)
        bottom += vals
    ax.set(ylabel="Projects attempted", title="Run outcomes")
    ax.legend(fontsize=8)
    ax.tick_params(axis="x", labelsize=7)
    save(fig, out, "outcomes.png")


def cost(runs, out):
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    for i, (name, rows) in enumerate(runs.items()):
        rs = [r for r in rows.values() if r.get("input_tokens") and r.get("reference_dependencies")]
        c = COLORS[i % len(COLORS)]
        axes[0].scatter([r["input_tokens"] for r in rs],
                        [r["generation_latency_seconds"] for r in rs], c=c, label=name)
        axes[1].scatter([r["reference_dependencies"] for r in rs],
                        [r["output_tokens"] for r in rs], c=c)
    axes[0].set(xlabel="Input tokens", ylabel="Latency (s)", xscale="log", yscale="log")
    axes[1].set(xlabel="Reference dependencies", ylabel="Output tokens", xscale="log", yscale="log")
    axes[0].legend(fontsize=8)
    fig.suptitle("Cost profile")
    save(fig, out, "cost.png")


def summary(runs):
    print(f"{'run':55s} {'n':>3} {'ok':>3} {'cyc':>3} {'medF1':>6} {'pred/ref edges':>15} {'med lat s':>9}")
    for name, rows in runs.items():
        done = [r for r in rows.values() if ok(r)]
        lat = [r["generation_latency_seconds"] for r in rows.values() if r.get("generation_latency_seconds")]
        print(f"{name:55s} {len(rows):3d} {len(done):3d} "
              f"{sum(bool(r.get('has_directed_cycle')) for r in done):3d} "
              f"{np.median([r['dependency_f1'] for r in done]) if done else float('nan'):6.3f} "
              f"{sum(r.get('predicted_dependencies') or 0 for r in done):>7d}/"
              f"{sum(r.get('reference_dependencies') or 0 for r in done):<7d} "
              f"{np.median(lat) if lat else float('nan'):9.1f}")
        for r in rows.values():
            if not ok(r):
                print(f"    {r['project_id']}: {r['status']} {(r.get('error') or '')[:80]}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results-dir", type=Path, default=Path("results"))
    parser.add_argument("--out", type=Path, default=Path("artifacts/single-llm-figures"))
    args = parser.parse_args()
    runs = load_runs(args.results_dir)
    args.out.mkdir(parents=True, exist_ok=True)
    for fn in (per_project_f1, size_vs_quality, outcomes, cost):
        fn(runs, args.out)
    summary(runs)
    print(f"Figures written to {args.out}")


if __name__ == "__main__":
    main()
