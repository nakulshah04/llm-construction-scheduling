"""Project duration (makespan) of LLM schedules vs the reference, with CPM and the CP-SAT solver.

For every saved validation run and every completed project, compute:
  - CPM makespan (precedence only) of the predicted schedule and of the reference;
  - the same with the predicted links but the reference durations ("links only"), to separate link errors from
    duration errors;
  - critical-path overlap (F1 of the critical activity sets);
  - for projects with a resource pool, the resource-constrained makespan from the CP-SAT solver
    (src/validation/cpsat.py) for prediction and reference.
Nothing is generated: this only reads results/ and the dataset.

Usage: python scripts/makespan_analysis.py --data-root ~/Downloads/collected-input/07_test-train [--time-limit 5]
Writes analyses/results/makespan/per_project.csv and summary.csv.
"""
import argparse
import copy
import csv
import glob
import json
import statistics
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.evaluation.temporal import earliest_schedule  # noqa: E402
from src.experiments.runner import load_projects  # noqa: E402
from src.generation.ghent import reference_record  # noqa: E402
from src.generation.schema import project_input  # noqa: E402
from src.validation import cpsat  # noqa: E402
from src.validation.checks import capacities  # noqa: E402

#PATTERNS = ["a_single-gemma-validation-seed4?-pace-h100", "[bcde][1-5]_*-gemma-validation-s4?"]
PATTERNS = ["a_single-gemma-validation-s4?", "[bcde][1-6]_*-gemma-validation-s4?"]


def cpm(schedule):
    t = earliest_schedule(schedule)
    return t if t.get("status") == "ok" else {"status": t.get("status"), "makespan_days": None, "critical_activity_ids": []}


def f1(a, b):
    a, b = set(a), set(b)
    if not a and not b:
        return None
    tp = len(a & b)
    return 2 * tp / (len(a) + len(b)) if (a or b) else None


def with_durations(schedule, durations):
    s = copy.deepcopy(schedule)
    for act in s["activities"]:
        act["duration_days"] = durations.get(act["id"])
    return s


def run_label(path):
    name = Path(path).name
    config = name.split("_")[0] if not name.startswith("a_single") else "a"
    seed = name.split("seed")[-1][:2] if "seed" in name else name.split("-s")[-1][:2]
    return config, int(seed)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-root", required=True)
    ap.add_argument("--time-limit", type=float, default=5.0)
    ap.add_argument("--out", default=str(ROOT / "analyses/results/makespan"))
    args = ap.parse_args()

    refs = {}
    for item in load_projects(Path(args.data_root).expanduser(), "validation"):
        visible = project_input(item["record"])
        ref = reference_record(json.load(open(item["reference_path"])))
        r_cpm = cpm(ref)
        has_pool = bool(capacities(visible))
        r_rc = cpsat.schedule_makespan(ref, visible, args.time_limit) if has_pool else None
        refs[item["project_id"]] = {"visible": visible, "ref": ref, "cpm": r_cpm, "rc": r_rc, "pool": has_pool,
                                    "durations": {a["id"]: a["duration_days"] for a in ref["activities"]}}
    print(f"{len(refs)} reference projects, {sum(v['pool'] for v in refs.values())} with a resource pool")

    runs = sorted({p for pat in PATTERNS for p in glob.glob(str(ROOT / "results" / pat))})
    rows = []
    for run in runs:
        config, seed = run_label(run)
        results = {r["project_id"]: r for r in json.load(open(f"{run}/project-results.json"))}
        for pid, ref in refs.items():
            res = results.get(pid)
            row = {"config": config, "seed": seed, "project_id": pid, "status": res["status"] if res else "not_attempted"}
            sched_path = Path(run) / "projects" / pid / "schedule.json"
            if not res or res["status"] != "completed" or not sched_path.is_file():
                rows.append(row)
                continue
            pred = json.load(open(sched_path))
            p_cpm = cpm(pred)
            links_only = cpm(with_durations(pred, ref["durations"]))
            r_ms = ref["cpm"]["makespan_days"]
            row.update({
                "ref_cpm_days": r_ms, "pred_cpm_status": p_cpm["status"], "pred_cpm_days": p_cpm["makespan_days"],
                "links_only_cpm_days": links_only["makespan_days"],
                "critical_f1": f1(p_cpm["critical_activity_ids"], ref["cpm"]["critical_activity_ids"])
                if p_cpm["status"] == "ok" and ref["cpm"]["status"] == "ok" else None,
            })
            if ref["pool"]:
                p_rc = cpsat.schedule_makespan(pred, ref["visible"], args.time_limit)
                row.update({"ref_rcpsp_days": ref["rc"]["makespan_days"], "ref_rcpsp_status": ref["rc"]["status"],
                            "pred_rcpsp_days": p_rc["makespan_days"], "pred_rcpsp_status": p_rc["status"]})
            rows.append(row)
        print("done", Path(run).name)

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    keys = sorted({k for r in rows for k in r}, key=lambda k: list(rows[0]).index(k) if k in rows[0] else 99)
    with open(out / "per_project.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=keys)
        w.writeheader()
        w.writerows(rows)

    def ape(p, r):
        return abs(p - r) / r if p is not None and r not in (None, 0) else None

    summary = []
    for config in sorted({r["config"] for r in rows}, key=lambda c: ("aebcd".index(c[0]), c)):
        sub = [r for r in rows if r["config"] == config]
        done = [r for r in sub if r["status"] == "completed"]
        e_full = [x for x in (ape(r.get("pred_cpm_days"), r.get("ref_cpm_days")) for r in done) if x is not None]
        e_links = [x for x in (ape(r.get("links_only_cpm_days"), r.get("ref_cpm_days")) for r in done) if x is not None]
        crit = [r["critical_f1"] for r in done if r.get("critical_f1") is not None]
        rc = [r for r in done if r.get("pred_rcpsp_days") is not None and r.get("ref_rcpsp_days")]
        e_rc = [ape(r["pred_rcpsp_days"], r["ref_rcpsp_days"]) for r in rc]
        summary.append({
            "config": config, "seeds": len({r["seed"] for r in sub}), "project_runs": len(sub), "completed": len(done),
            "cpm_feasible": sum(r.get("pred_cpm_status") == "ok" for r in done),
            "median_makespan_error_pct": round(100 * statistics.median(e_full), 1) if e_full else None,
            "within_25pct": round(100 * sum(x <= 0.25 for x in e_full) / len(e_full), 1) if e_full else None,
            "median_error_links_only_pct": round(100 * statistics.median(e_links), 1) if e_links else None,
            "mean_critical_f1": round(statistics.mean(crit), 3) if crit else None,
            "rcpsp_projects": len(rc),
            "median_rcpsp_error_pct": round(100 * statistics.median(e_rc), 1) if e_rc else None,
        })
    with open(out / "summary.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(summary[0]))
        w.writeheader()
        w.writerows(summary)
    for s in summary:
        print(s)


if __name__ == "__main__":
    main()
