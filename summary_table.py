"""Print a headline table from each run's summary.json (no files are written).

Usage:
    python analyses/summary_table.py c d        # all C and D runs
    python analyses/summary_table.py b c d      # add B

Runs of the same variant with several seeds are shown as mean ± SD over seeds.
"""

import json
import re
import statistics
import sys
from pathlib import Path

RESULTS = Path("results")

# Column name -> function that reads the value from one summary.json
COLUMNS = {
    "Completed": lambda s: s["completed"] / s["total_projects"],
    "Micro F1": lambda s: s["successful_only"]["micro_dependency_f1"],
    "Macro F1†": lambda s: s["macro_dependency_f1_attempted_failures_zero"],
    "Dur. MAE (d)": lambda s: s["successful_only"]["mean_project_duration_mae_days"],
    "Dur. cov.": lambda s: s["successful_only"]["mean_duration_prediction_coverage"],
    "Tokens (k)": lambda s: (s["cost"]["input_tokens"] + s["cost"]["output_tokens"]) / 1000,
}


def fmt(values, column):
    values = [v for v in values if v is not None]  # e.g. MAE is None with no durations
    if not values:
        return "n/a"
    digits = 1 if column in ("Dur. MAE (d)", "Tokens (k)") else 3
    if column == "Completed":
        digits = 2
    mean = statistics.mean(values)
    if len(values) == 1:
        return f"{mean:.{digits}f}"
    return f"{mean:.{digits}f} ± {statistics.stdev(values):.{digits}f}"


def main():
    prefixes = tuple(p.lower() for p in sys.argv[1:]) or ("a", "b", "c", "d", "e")

    # Group summary.json files by variant (folder name without the seed suffix)
    groups = {}
    for path in sorted(RESULTS.glob("*/summary.json")):
        folder = path.parent.name
        if not folder.lower().startswith(prefixes):
            continue
        variant = re.sub(r"-(s|seed)\d+.*$", "", folder)
        groups.setdefault(variant, []).append(json.loads(path.read_text()))

    header = ["Variant", "Seeds"] + list(COLUMNS)
    rows = []
    for variant, summaries in groups.items():
        row = [variant, str(len(summaries))]
        for column, read in COLUMNS.items():
            row.append(fmt([read(s) for s in summaries], column))
        rows.append(row)

    widths = [max(len(r[i]) for r in [header] + rows) for i in range(len(header))]
    print("  ".join(h.ljust(w) for h, w in zip(header, widths)))
    for row in rows:
        print("  ".join(c.ljust(w) for c, w in zip(row, widths)))
    print("\n† failed runs count as 0. Micro F1, MAE and coverage: completed runs only.")


if __name__ == "__main__":
    main()
