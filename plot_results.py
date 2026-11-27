"""Draw the four comparison figures from the CSV files of generate_metrics.py (no other inputs).

    python analyses/plot_results.py A_a_single_gemma-4-31B-it
    python analyses/plot_results.py A_a_single_gemma-4-31B-it B_b2_rag_fewshot_gemma-4-31B-it

Each argument is a condition folder under analyses/results/. With several conditions, all figures
use the project-seed pairs that every condition has (the scope is printed and written under each
figure).

Figures (PNG, 300 dpi):
  fig1_scalability        typed precision/recall/F1 and predicted vs reference edges
  fig2_error_composition  composition of predicted edges and of reference edges
  fig3_consistency        how many seeds recover each reference edge (repeated seeds only)
  fig4_duration_bias      signed duration error by reference-duration bin
"""
import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt   # noqa: E402
import numpy as np                # noqa: E402
import pandas as pd               # noqa: E402

RESULTS = Path(__file__).resolve().parent / "results"

PALETTE = [
    "#257de0",  # blue
    "#f47230",  # orange
    "#00b894",  # aqua
    "#f2a600",  # yellow
    "#ee7fac",  # magenta
    "#008a17",  # green
    "#6a4ce2",  # violet
    "#ec4647",  # red
]
GRAY = "#8c8c8c"
INK2 = "#666666"
CONFIG_ORDER = ["A", "B", "C", "D", "E"]

# Column in project_metrics.csv -> legend label. The order is the stacking order of figure 2.
PREDICTED = {
    "pred_exact_match": "Exact typed match",
    "pred_wrong_type": "Correct pair, wrong type",
    "pred_reversed_direct": "Reversed direct",
    "pred_indirect_same_direction": "Indirect, same direction",
    "pred_indirect_reversed": "Indirect, reversed",
    "pred_unmatched": "Unmatched in reference",
}
REFERENCE = {
    "typed_matched": "Recovered (exact)",
    "omitted_type_mismatch": "Pair predicted, other type",
    "omitted_predicted_reversed": "Predicted reversed",
    "omitted_implied_by_predicted_path": "Implied by predicted path",
    "omitted_endpoint_isolated_in_prediction": "Endpoint isolated",
    "omitted_not_predicted": "Not predicted (other)",
}
DURATION_BINS = ["0", "0-1", "1-5", "5-10", "10-20", "20-50", ">50"]

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 8,
    "xtick.labelsize": 7,
    "ytick.labelsize": 7,
    "legend.fontsize": 7,
    "legend.frameon": False,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.grid": True,
    "grid.color": "#e6e6e6",
    "axes.axisbelow": True,
    "savefig.facecolor": "white",
})


def load(conditions):
    """Concatenate the three row-level tables of the given conditions and keep only the
    project-seed pairs that every condition has."""
    tables = {}
    for name in ("project", "edge", "activity"):
        frames = []
        for condition in conditions:
            path = RESULTS / condition / f"{name}_metrics.csv"
            table = pd.read_csv(path, na_values="N/A", keep_default_na=False, low_memory=False)
            frames.append(table)
        tables[name] = pd.concat(frames)

    projects = tables["project"]
    variants_per_label = projects.groupby("config")["variant"].nunique()
    if (variants_per_label > 1).any() or projects["config"].nunique() != len(conditions):
        raise SystemExit(
            "Give each condition a distinct --config label when generating its metrics"
        )

    # project-seed pairs shared by all conditions
    shared_pairs = None
    for _, rows in projects.groupby("config"):
        pairs = set(zip(rows["project_id"], rows["seed"]))
        shared_pairs = pairs if shared_pairs is None else shared_pairs & pairs

    for name, table in tables.items():
        keep = []
        for project_id, seed in zip(table["project_id"], table["seed"]):
            keep.append((project_id, seed) in shared_pairs)
        tables[name] = table[keep]

    configs = list(dict.fromkeys(tables["project"]["config"]))

    scope = None
    if len(configs) > 1:
        seeds = sorted({seed for _, seed in shared_pairs})
        n_projects = len({project_id for project_id, _ in shared_pairs})
        scope = (
            f"Matched sample: {len(shared_pairs)} project-seed pairs "
            f"({n_projects} projects; seeds {seeds})"
        )
        print(scope)
    return tables, configs, scope


def colors(configs):
    """A-E keep their own palette slot; other labels take the first unused slot."""
    taken = {CONFIG_ORDER.index(config) for config in configs if config in CONFIG_ORDER}
    free_slots = [slot for slot in range(len(PALETTE)) if slot not in taken]

    color_of = {}
    for config in configs:
        if config in CONFIG_ORDER:
            color_of[config] = PALETTE[CONFIG_ORDER.index(config)]
        else:
            color_of[config] = PALETTE[free_slots.pop(0)]
    return color_of


def finish(fig, path, scope):
    """Add the matched-sample note (comparisons only) and save the figure as a 300 dpi PNG."""
    if scope:
        fig.text(0.01, -0.01, scope, fontsize=6.5, color=INK2, va="top")
    fig.savefig(path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print("wrote", path)


def fig_scalability(P, configs, color, path, scope):
    """One row per condition:
    (a) project-mean typed precision, recall and F1 against reference edges;
    (b) project-mean predicted edges against reference edges, with y = x."""
    done = P[P["status"] == "completed"]
    largest = max(P["ref_edges"].max(), done["pred_edges"].max())
    limits = (8, largest * 1.4)
    score_labels = {"typed_precision": "Precision", "typed_recall": "Recall", "typed_f1": "F1"}

    fig, axes = plt.subplots(
        len(configs), 2, figsize=(7.0, 2.7 * len(configs)), squeeze=False, sharex=True
    )
    for row, config in enumerate(configs):
        runs = P[P["config"] == config]
        completed = done[done["config"] == config]
        # one point per project: the mean over its completed seeds
        columns = ["ref_edges", "pred_edges", "typed_precision", "typed_recall", "typed_f1"]
        means = completed.groupby("project_id")[columns].mean()

        # end-to-end macro F1 per seed (a failed run scores 0), then mean and SD over seeds
        per_seed = runs.groupby("seed")["typed_f1"].apply(lambda f1: f1.fillna(0).mean())
        if len(per_seed) > 1:
            spread = f" ± {per_seed.std(ddof=1):.3f} (SD, {len(per_seed)} seeds)"
        else:
            spread = " (1 seed)"
        note = f"n = {len(means)} projects\nmacro F1 {per_seed.mean():.3f}{spread}"
        panel = f"{row + 1}" if len(configs) > 1 else ""

        # (a) scores against project size
        ax = axes[row, 0]
        for (column, label), point_color, marker in zip(score_labels.items(), PALETTE, "os^"):
            ax.scatter(
                means["ref_edges"], means[column],
                s=18, marker=marker, color=point_color, edgecolor="white", label=label,
            )
        ax.set(xscale="log", xlim=limits, ylim=(0, 1), ylabel=f"Config {config}: typed score")
        ax.text(0.98, 0.97, note, transform=ax.transAxes, ha="right", va="top",
                fontsize=6.5, color=INK2)
        ax.set_title(f"(a{panel})", loc="left", fontweight="bold")

        # (b) predicted against reference edge counts
        ax = axes[row, 1]
        ax.plot(limits, limits, "--", lw=1, color=GRAY, label="y = x")
        ax.scatter(
            means["ref_edges"], means["pred_edges"],
            s=18, color=color[config], edgecolor="white", label="Project mean over seeds",
        )
        ax.set(
            xscale="log", yscale="log", xlim=limits, ylim=(5, limits[1]),
            ylabel="Predicted dependencies",
        )
        ax.set_title(f"(b{panel})", loc="left", fontweight="bold")

        if row == 0:
            axes[0, 0].legend(loc="upper right", bbox_to_anchor=(1, 0.86))
            ax.legend(loc="upper left")

    for ax in axes[-1]:
        ax.set_xlabel("Reference dependencies (log scale)")
    fig.tight_layout()
    finish(fig, path, scope)


def fig_error_composition(P, configs, path, scope):
    """100% stacked bars per condition (completed runs):
    (a) predicted edges by error category; (b) reference edges recovered or omitted."""
    done = P[P["status"] == "completed"]
    fig, axes = plt.subplots(2, 1, figsize=(7.0, 2 * (1.2 + 0.35 * len(configs))))
    panels = [
        (axes[0], PREDICTED, "pred_edges", "(a) Predicted edges"),
        (axes[1], REFERENCE, "ref_edges", "(b) Reference edges"),
    ]

    for ax, categories, total_column, title in panels:
        y_positions = np.arange(len(configs))[::-1]
        tick_labels = []
        for y, config in zip(y_positions, configs):
            runs = done[done["config"] == config]
            total = int(runs[total_column].sum())
            left = 0.0
            for index, (column, label) in enumerate(categories.items()):
                share = 100 * runs[column].sum() / total
                ax.barh(
                    y, share, left=left, height=0.55, color=PALETTE[index], edgecolor="white",
                    label=label if config == configs[0] else None,
                )
                if share >= 6:  # label only segments wide enough to hold the text
                    ax.text(left + share / 2, y, f"{share:.0f}%", ha="center", va="center",
                            fontsize=6.5, color="white")
                left += share
            tick_labels.append(f"Config {config}\nn = {total:,}")

        ax.set_yticks(y_positions, tick_labels)
        ax.set(
            xlim=(0, 100), ylim=(-0.6, len(configs) - 0.4),
            xlabel=f"Share of {title[4:].lower()} (%)",
        )
        ax.set_title(title, loc="left", fontweight="bold")
        ax.grid(axis="y", visible=False)
        ax.legend(loc="center left", bbox_to_anchor=(1.02, 0.5))

    fig.tight_layout()
    finish(fig, path, scope)


def fig_consistency(P, E, configs, color, path, scope):
    """Share of reference edges recovered exactly by 0..K of K seeds, over projects whose seeds
    all completed. Only conditions with the same K and the same complete-project set are
    compared."""
    designs = {}   # config -> (number of seeds, complete projects, hit counts for k = 0..K)
    for config in configs:
        runs = P[P["config"] == config]
        n_seeds = runs["seed"].nunique()
        if n_seeds < 2:
            print(f"Config {config}: consistency unavailable (1 seed)")
            continue

        completed = runs[runs["status"] == "completed"]
        seeds_completed = completed.groupby("project_id")["seed"].nunique()
        full_projects = frozenset(seeds_completed[seeds_completed == n_seeds].index)

        reference_edges = E[
            (E["config"] == config)
            & (E["prediction_status"] == "observed")
            & (E["in_reference"] == True)               # noqa: E712
            & E["project_id"].isin(full_projects)
        ]
        # for every reference edge: in how many seeds was it predicted exactly?
        edge_keys = [
            reference_edges["project_id"],
            reference_edges["predecessor"],
            reference_edges["successor"],
            reference_edges["type"],
        ]
        recovered = reference_edges["exact_match"] == True  # noqa: E712
        seeds_recovering = recovered.groupby(edge_keys).sum()
        frequency = seeds_recovering.value_counts()
        hits = [int(frequency.get(k, 0)) for k in range(n_seeds + 1)]
        designs[config] = (n_seeds, full_projects, hits)

    first = next(iter(designs.values()), None)
    for config in [c for c in designs if designs[c][:2] != first[:2]]:
        print(
            f"Config {config}: left out of figure 3 "
            "(different seed count or complete-project set)"
        )
        del designs[config]
    if not designs:
        print("figure 3 skipped: no condition with repeated seeds")
        return

    n_seeds = first[0]
    fig, ax = plt.subplots(figsize=(3.6 + 0.4 * len(designs), 2.8))
    width = 0.8 / len(designs)
    for index, (config, (_, full_projects, hits)) in enumerate(designs.items()):
        total = sum(hits)
        shares = [100 * hit / total for hit in hits]
        offset = (index - (len(designs) - 1) / 2) * width
        bars = ax.bar(
            np.arange(n_seeds + 1) + offset, shares, width * 0.92, color=color[config],
            label=f"Config {config}: {len(full_projects)} projects, {total:,} reference edges",
        )
        for bar, share in zip(bars, shares):
            ax.text(bar.get_x() + bar.get_width() / 2, share + 1, f"{share:.1f}%",
                    ha="center", fontsize=6.5)

    ax.set_xticks(range(n_seeds + 1), [f"{k}/{n_seeds}" for k in range(n_seeds + 1)])
    ax.set(
        ylim=(0, 105),
        ylabel="Share of reference edges (%)",
        xlabel=(
            "Seeds that predict the reference edge exactly\n"
            "(projects whose seeds all completed)"
        ),
    )
    ax.grid(axis="x", visible=False)
    ax.legend(loc="upper right")
    fig.tight_layout()
    finish(fig, path, scope)


def fig_duration_bias(A, configs, color, path, scope):
    """Signed duration error (predicted - reference) by reference-duration bin:
    a box plot for one condition, median lines with an interquartile band for several."""
    paired = A[A["signed_error_days"].notna()]
    present_bins = set(paired["reference_duration_bin"])
    bins = [label for label in DURATION_BINS if label in present_bins]

    fig, ax = plt.subplots(figsize=(4.6, 3.0))
    ax.axhline(0, color=GRAY, lw=1, ls="--")

    if len(configs) == 1:
        groups = []
        for label in bins:
            in_bin = paired["reference_duration_bin"] == label
            groups.append(paired.loc[in_bin, "signed_error_days"])
        line_color = color[configs[0]]
        ax.boxplot(
            groups, whis=(5, 95), showfliers=False, patch_artist=True, widths=0.6,
            medianprops={"color": "#191919"},
            boxprops={"facecolor": "#cce3fd", "edgecolor": line_color},
            whiskerprops={"color": line_color},
            capprops={"color": line_color},
        )
        tick_labels = [f"{label}\nn={len(group):,}" for label, group in zip(bins, groups)]
        ax.set_xticks(range(1, len(bins) + 1), tick_labels)
        note = "box: IQR, line: median, whiskers: 5th-95th percentile"
    else:
        x = np.arange(len(bins))
        for marker, config in zip("osD^vP", configs):
            errors = paired[paired["config"] == config]
            quartiles = (
                errors.groupby("reference_duration_bin")["signed_error_days"]
                .quantile([0.25, 0.5, 0.75])
                .unstack()
                .reindex(bins)
            )
            ax.fill_between(x, quartiles[0.25], quartiles[0.75],
                            color=color[config], alpha=0.15, linewidth=0)
            ax.plot(x, quartiles[0.5], marker=marker, ms=4, color=color[config],
                    label=f"Config {config}")
        ax.set_xticks(x, bins)
        ax.legend(loc="lower left")
        note = "line: median, band: interquartile range"

    ax.set_yscale("symlog", linthresh=1)
    ax.set_xlabel(f"Reference duration (days, intervals right-closed)\n{note}", fontsize=7)
    ax.set_ylabel("Signed error, predicted - reference\n(days, symmetric log scale)")
    ax.grid(axis="x", visible=False)
    fig.tight_layout()
    finish(fig, path, scope)


def main():
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("conditions", nargs="+", help="condition folders under analyses/results/")
    args = parser.parse_args()

    tables, configs, scope = load(args.conditions)
    color = colors(configs)

    if len(args.conditions) == 1:
        folder = args.conditions[0]
    else:
        folder = "comparison_" + "-".join(configs)
    out = RESULTS / folder / "figures"
    out.mkdir(parents=True, exist_ok=True)

    fig_scalability(tables["project"], configs, color, out / "fig1_scalability.png", scope)
    fig_error_composition(tables["project"], configs, out / "fig2_error_composition.png", scope)
    fig_consistency(
        tables["project"], tables["edge"], configs, color, out / "fig3_consistency.png", scope
    )
    fig_duration_bias(tables["activity"], configs, color, out / "fig4_duration_bias.png", scope)


if __name__ == "__main__":
    main()
