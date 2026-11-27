"""Alternative Figure 2: four small bar panels, one per headline error share.

Reads project_metrics.csv of each condition, keeps the shared (project, seed) pairs,
and writes results/comparison_<A-B-...>/figures/fig2_alternative.png (300 DPI).

Usage:
    python analyses/alternative_fig2.py                      # default A, B2, C2, D2
    python analyses/alternative_fig2.py A_... B_... C_...    # any condition folders
"""

import csv
import sys
from pathlib import Path

import matplotlib.pyplot as plt

RESULTS = Path("analyses/results")

DEFAULT_CONDITIONS = [
    "A_a_single_gemma-4-31B-it",
    "B_b2_rag_fewshot_gemma-4-31B-it",
    "C_c2_multiagent_orchestrator_gemma-4-31B-it",
    "D_d2_rag_orchestrator_gemma-4-31B-it",
]

# Panel title -> (numerator column, denominator column, bar color)
PANELS = {
    "Exact typed match (precision)": ("pred_exact_match", "pred_edges", "#2a7fde"),
    "Recovered edges (recall)": ("typed_matched", "ref_edges", "#2a7fde"),
    "Missed edges: endpoint isolated": (
        "omitted_endpoint_isolated_in_prediction",
        "ref_edges",
        "#ee82ad",
    ),
    "Unmatched predicted edges": ("pred_unmatched", "pred_edges", "#8c8c8c"),
}


def read_completed_rows(condition):
    with open(RESULTS / condition / "project_metrics.csv") as f:
        rows = list(csv.DictReader(f))
    return rows


def main():
    conditions = sys.argv[1:] or DEFAULT_CONDITIONS
    rows = {c: read_completed_rows(c) for c in conditions}

    # Keep only (project, seed) pairs present in every condition
    shared = None
    for condition_rows in rows.values():
        pairs = {(r["project_id"], r["seed"]) for r in condition_rows}
        shared = pairs if shared is None else shared & pairs

    labels = [c.split("_")[0] for c in conditions]
    fig, axes = plt.subplots(2, 2, figsize=(8, 4.6))

    for ax, (title, (numerator, denominator, color)) in zip(axes.flat, PANELS.items()):
        shares = []
        for condition in conditions:
            completed = [
                r
                for r in rows[condition]
                if (r["project_id"], r["seed"]) in shared and r["status"] == "completed"
            ]
            top = sum(float(r[numerator]) for r in completed)
            bottom = sum(float(r[denominator]) for r in completed)
            shares.append(100 * top / bottom)

        y = range(len(labels))
        ax.barh(y, shares, color=color, height=0.6)
        for i, share in enumerate(shares):
            ax.text(share + 1.5, i, f"{share:.0f}%", va="center", fontsize=9)

        ax.set_title(title, loc="left", fontsize=10, fontweight="bold")
        ax.set_yticks(list(y))
        ax.set_yticklabels(labels)
        ax.invert_yaxis()
        ax.set_xlim(0, 60)
        ax.set_xticks([])
        for side in ("top", "right", "bottom"):
            ax.spines[side].set_visible(False)

    seeds = sorted({seed for _, seed in shared})
    fig.text(
        0.01,
        0.01,
        f"Matched sample: {len(shared)} project-seed pairs (seeds {', '.join(seeds)}); "
        "completed runs only. Precision/unmatched: share of predicted edges; "
        "recall/isolated: share of reference edges.",
        fontsize=7,
        color="#666666",
    )
    fig.tight_layout(rect=(0, 0.04, 1, 1))

    folder = RESULTS / f"comparison_{'-'.join(labels)}" / "figures"
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / "fig2_alternative.png"
    fig.savefig(path, dpi=300)
    print(f"wrote {path}")


if __name__ == "__main__":
    main()
