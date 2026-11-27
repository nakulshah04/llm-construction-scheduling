"""Plot typed-edge F1 against project size for the single-agent validation runs.

Writes a 300 dpi PNG (and a vector PDF for LaTeX) with one panel per model.
Each point is one completed project; hollow markers are completed outputs
that contain no dependencies. Failed projects are not plotted.

Usage (from the repository root, defaults point at results/):
    python plot_f1_vs_size.py
    python plot_f1_vs_size.py --out figures/fig_f1_vs_size.png
    python plot_f1_vs_size.py --runs path/to/qwen.json path/to/gemma.json path/to/gpt_oss.json

Requires: matplotlib (no scipy needed).
"""
import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

DEFAULT_RUNS = [
    "results/qwen-validation-v3-seed42/project-results.json",
    "results/gemma-validation-v3-seed42/project-results.json",
    "results/gpt-oss-validation-v4-seed42-low-bf16-chunk512/project-results.json",
]
LABELS = ["Qwen3.8-27B (v3)", "Gemma-4-31B-it (v3)", "gpt-oss-20b (v4)"]
COLORS = ["#2a78d6", "#eb6834", "#1baf7a"]  # colorblind-checked categorical order
MARKERS = ["o", "s", "^"]                   # shape repeats identity for print / grayscale


def average_ranks(values):
    """Ranks with ties given their average rank (as Spearman requires)."""
    order = sorted(range(len(values)), key=lambda i: values[i])
    ranks = [0.0] * len(values)
    i = 0
    while i < len(order):
        j = i
        while j + 1 < len(order) and values[order[j + 1]] == values[order[i]]:
            j += 1
        for k in range(i, j + 1):
            ranks[order[k]] = (i + j) / 2 + 1
        i = j + 1
    return ranks


def spearman(x, y):
    rx, ry = average_ranks(x), average_ranks(y)
    mx, my = sum(rx) / len(rx), sum(ry) / len(ry)
    cov = sum((a - mx) * (b - my) for a, b in zip(rx, ry))
    var = (sum((a - mx) ** 2 for a in rx) * sum((b - my) ** 2 for b in ry)) ** 0.5
    return cov / var if var else float("nan")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--runs", nargs=3, default=DEFAULT_RUNS, metavar="JSON",
                        help="project-results.json for Qwen, Gemma and gpt-oss, in that order")
    parser.add_argument("--out", default="fig_f1_vs_size.png", help="output PNG path (a PDF is written next to it)")
    parser.add_argument("--dpi", type=int, default=300)
    args = parser.parse_args()

    plt.rcParams.update({
        "font.family": "serif",
        "font.serif": ["Times New Roman", "Nimbus Roman", "STIXGeneral", "DejaVu Serif"],
        "mathtext.fontset": "stix",
        "font.size": 8, "axes.titlesize": 8.5, "axes.labelsize": 8,
        "xtick.labelsize": 7, "ytick.labelsize": 7,
        "pdf.fonttype": 42, "ps.fonttype": 42,
        "axes.edgecolor": "#8a8a85", "axes.linewidth": 0.6,
        "xtick.color": "#55554f", "ytick.color": "#55554f",
        "xtick.major.width": 0.6, "ytick.major.width": 0.6,
    })

    fig, axes = plt.subplots(1, 3, figsize=(6.3, 2.05), sharey=True, sharex=True)
    for ax, path, label, color, marker in zip(axes, args.runs, LABELS, COLORS, MARKERS):
        rows = [r for r in json.loads(Path(path).read_text()) if r["status"] == "completed"]
        x = [r["reference_dependencies"] for r in rows]
        y = [r["dependency_f1"] for r in rows]
        has_edges = [r["predicted_dependencies"] > 0 for r in rows]
        rho = spearman(x, y)
        n_empty = has_edges.count(False)

        ax.grid(True, color="#e6e5e0", linewidth=0.5)
        ax.set_axisbelow(True)
        full = [(a, b) for a, b, h in zip(x, y, has_edges) if h]
        empty = [(a, b) for a, b, h in zip(x, y, has_edges) if not h]
        if full:
            ax.scatter(*zip(*full), s=22, marker=marker, color=color,
                       edgecolor="white", linewidth=0.6, zorder=3)
        if empty:
            ax.scatter(*zip(*empty), s=22, marker=marker, facecolor="white",
                       edgecolor=color, linewidth=1.1, zorder=3)

        ax.set_xscale("log")
        ax.set_xticks([20, 50, 100])
        ax.set_xticklabels(["20", "50", "100"])
        ax.minorticks_off()
        ax.set_ylim(-0.03, 0.55)
        ax.set_title(label, color="#1f1f1d", pad=4)
        ax.text(0.97, 0.95, f"$\\rho$ = {rho:+.2f}\nempty: {n_empty} of {len(rows)}",
                transform=ax.transAxes, ha="right", va="top", fontsize=7,
                color="#3d3d39", linespacing=1.3)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
        ax.set_xlabel("Reference dependencies (log scale)")
        print(f"{label}: {len(rows)} completed, {n_empty} empty, Spearman rho = {rho:+.3f}")

    axes[0].set_ylabel("Typed-edge F1")
    fig.tight_layout(w_pad=1.2)

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=args.dpi, bbox_inches="tight")
    fig.savefig(out.with_suffix(".pdf"), bbox_inches="tight")
    print(f"Wrote {out} ({args.dpi} dpi) and {out.with_suffix('.pdf')}")


if __name__ == "__main__":
    main()
