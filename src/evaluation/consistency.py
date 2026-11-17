"""Repeated-run consistency (RQ1): how similar are schedules from the same config across seeds?

Usage: python -m src.evaluation.consistency RUN_DIR_SEED1 RUN_DIR_SEED2 [RUN_DIR_SEED3 ...] [--json out.json]
Per project present as a completed run in >=2 dirs: mean pairwise typed-edge Jaccard and edge F1,
and mean coefficient of variation of predicted durations. Needs each run's schedule.json
(new runner: <run>/projects/<project_id>/schedule.json; legacy: projects/<ts>-<id>/ via run.json).
"""
import argparse
import itertools
import json
from pathlib import Path

from src.evaluation.compare import load_rows


def find_schedule(run_dir, project_id):
    run_dir = Path(run_dir)
    direct = run_dir / "projects" / project_id / "schedule.json"
    if direct.is_file():
        return json.loads(direct.read_text(encoding="utf-8"))
    for manifest in sorted((run_dir / "projects").glob("*/run.json")):
        if json.loads(manifest.read_text(encoding="utf-8")).get("project_id") == project_id and (manifest.parent / "schedule.json").is_file():
            return json.loads((manifest.parent / "schedule.json").read_text(encoding="utf-8"))
    return None


def edge_set(schedule):
    return {(e["predecessor"], e["successor"], e["type"]) for e in schedule["dependencies"]}


def pair_scores(a, b):
    ea, eb = edge_set(a), edge_set(b)
    union, inter = len(ea | eb), len(ea & eb)
    jaccard = inter / union if union else 1.0
    f1 = 2 * inter / (len(ea) + len(eb)) if ea or eb else 1.0
    return jaccard, f1


def duration_cv(schedules):
    cvs = []
    for activity_id in {a["id"] for a in schedules[0]["activities"]}:
        values = [s_a["duration_days"] for s in schedules for s_a in s["activities"]
                  if s_a["id"] == activity_id and s_a["duration_days"] is not None]
        if len(values) == len(schedules):
            mean = sum(values) / len(values)
            if mean > 0:
                cvs.append((sum((v - mean) ** 2 for v in values) / len(values)) ** 0.5 / mean)
    return sum(cvs) / len(cvs) if cvs else None


def consistency(run_dirs):
    rows = [load_rows(d) for d in run_dirs]
    out = {}
    for project_id in sorted(set.intersection(*[set(r) for r in rows])):
        schedules = []
        for d, r in zip(run_dirs, rows):
            if r[project_id].get("status") == "completed":
                s = find_schedule(d, project_id)
                if s is not None:
                    schedules.append(s)
        if len(schedules) < 2:
            continue
        pairs = [pair_scores(a, b) for a, b in itertools.combinations(schedules, 2)]
        out[project_id] = {"runs": len(schedules), "mean_edge_jaccard": sum(p[0] for p in pairs) / len(pairs),
                           "mean_edge_f1": sum(p[1] for p in pairs) / len(pairs), "duration_cv": duration_cv(schedules)}
    return out


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("runs", nargs="+", type=Path)
    parser.add_argument("--json", type=Path)
    args = parser.parse_args(argv)
    if len(args.runs) < 2:
        parser.error("Give at least two run directories (same config, different seeds)")
    result = consistency(args.runs)
    for pid, s in result.items():
        cv = "-" if s["duration_cv"] is None else f"{s['duration_cv']:.3f}"
        print(f"{pid:18s} runs={s['runs']} edge_jaccard={s['mean_edge_jaccard']:.3f} edge_f1={s['mean_edge_f1']:.3f} duration_cv={cv}")
    if result:
        print(f"MEAN edge_jaccard={sum(s['mean_edge_jaccard'] for s in result.values()) / len(result):.3f} over {len(result)} projects")
    if args.json:
        args.json.write_text(json.dumps(result, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
