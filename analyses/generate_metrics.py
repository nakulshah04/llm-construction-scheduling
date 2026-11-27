"""Compute the A1-A6 metrics for ONE experimental condition and write four CSV files.

One condition = one model, one configuration and one variant, with one or more seeds.
Figures are drawn separately by plot_results.py.

    python analyses/generate_metrics.py --config A
    python analyses/generate_metrics.py --config B \
        --runs results/b2_rag_fewshot-gemma-validation-s42

The model, variant (the run's config name, e.g. b2_rag_fewshot) and split are read from each
run's trial.json. Runs from different conditions, or two runs of the same project and seed, are
rejected. Output goes to analyses/results/<config>_<variant>_<model>/, so conditions never
overwrite each other.

Conventions:
  - The typed edge is the scoring unit (lag ignored, as in the official scorer).
  - "completed" metrics use completed runs only. "end_to_end" metrics keep failed runs, whose
    reference edges and durations count with zero correct predictions.
  - A failed run is never treated as an empty schedule.
  - Tokens and latency are those of the last recorded attempt.
  - Undefined values are written as N/A.
"""
import argparse
import glob
import hashlib
import json
import math
import sys
from collections import Counter
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd

ANALYSES_DIR = Path(__file__).resolve().parent
REPO_ROOT = ANALYSES_DIR.parent
sys.path[:0] = [str(REPO_ROOT), str(ANALYSES_DIR)]

import structure as st                                           # noqa: E402
from src.evaluation.metrics import evaluate                      # noqa: E402
from src.experiments.runner import load_projects                 # noqa: E402
from src.generation.ghent import reference_record                # noqa: E402
from src.generation.schema import project_input                  # noqa: E402
from src.validation.checks import validate as check_constraints  # noqa: E402

DEFAULT_RUNS = {
    "A": "results/a_single-gemma-validation-seed*-pace-h100",
}

# Reference-duration bins in days: (label, lower bound exclusive, upper bound inclusive).
# The "0" bin holds zero-duration activities (milestones).
DURATION_BINS = [
    ("0", 0, 0),
    ("0-1", 0, 1),
    ("1-5", 1, 5),
    ("5-10", 5, 10),
    ("10-20", 10, 20),
    ("20-50", 20, 50),
    (">50", 50, math.inf),
]

# Text found in a final error message -> short failure category.
ERROR_CATEGORIES = {
    "Each activity requires": "schema_activity_fields",
    "Each dependency requires": "schema_dependency_fields",
    "Duplicate typed dependency": "duplicate_dependency",
    "Unknown dependency endpoint": "invalid_activity_id",
    "JSONDecodeError": "json_parse",
    "OutOfMemoryError": "out_of_memory",
}


def read_json(path):
    return json.loads(Path(path).read_bytes().decode("utf-8-sig"))


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def ratio(numerator, denominator):
    if not denominator:
        return None
    return numerator / denominator


# ---------------------------------------------------------------------------------------------
# 1. Load
# ---------------------------------------------------------------------------------------------

def load_references(data_root, split):
    """Return {project_id: dict} with the model-visible input and the official reference."""
    projects = {}
    for item in load_projects(data_root, split):  # load_projects refuses the test split
        visible = project_input(item["record"])
        reference = reference_record(read_json(item["reference_path"]))
        edges = st.typed_edges(reference)

        groups = {}
        names = {}
        for activity in visible["activities"]:
            groups[activity["id"]] = activity.get("wbs")
            names[activity["id"]] = activity["name"]

        durations = {}
        for activity in reference["activities"]:
            durations[activity["id"]] = activity["duration_days"]

        projects[item["project_id"]] = {
            "visible": visible,
            "reference": reference,
            "groups": groups,
            "edges": edges,
            "degrees": st.degrees(groups, edges),
            "n_activities": item["activity_count"],
            "names": names,
            "durations": durations,
            "input_path": item["input_path"],
            "reference_path": item["reference_path"],
        }
    return projects


def load_runs(run_dirs):
    """Return one entry per planned project and seed, and the (model, variant, split) condition.

    Rejects runs that mix experimental conditions and duplicate project-seed runs.
    """
    entries = []
    conditions = set()

    for run_dir in map(Path, run_dirs):
        trial = read_json(run_dir / "trial.json")
        plan = trial["plan"]

        engine = plan.get("engine") or {}
        model = engine.get("model_id") or plan.get("model")
        condition = (model, plan["config"]["name"], plan["split"])
        conditions.add(condition)

        saved_rows = {}
        for row in read_json(run_dir / "project-results.json"):
            saved_rows[row["project_id"]] = row

        # number of recorded attempts per project, from the trial's session log
        attempts = Counter()
        for session in trial.get("sessions", []):
            for project_id in session.get("attempted", []):
                attempts[project_id] += 1

        for planned in plan["projects"]:
            project_id = planned["project_id"]
            folder = run_dir / "projects" / project_id
            row = saved_rows.get(project_id, {})
            status = row.get("status", "pending")

            manifest = {}
            if (folder / "run.json").is_file():
                manifest = read_json(folder / "run.json")

            schedule = None
            if status == "completed" and (folder / "schedule.json").is_file():
                schedule = read_json(folder / "schedule.json")

            entries.append({
                "model": condition[0],
                "variant": condition[1],
                "split": condition[2],
                "seed": plan["seed"],
                "project_id": project_id,
                "status": status,
                "saved": row,
                "attempts": attempts.get(project_id, 1 if row else 0),
                "manifest": manifest,
                "schedule": schedule,
            })

    if len(conditions) != 1:
        raise SystemExit(
            f"Runs mix experimental conditions (model, variant, split): {sorted(conditions)}"
        )

    run_keys = [(entry["project_id"], entry["seed"]) for entry in entries]
    duplicates = sorted(key for key, count in Counter(run_keys).items() if count > 1)
    if duplicates:
        raise SystemExit(f"Duplicate project-seed runs: {duplicates[:5]}")

    return entries, conditions.pop()


# ---------------------------------------------------------------------------------------------
# 2. Rows of project_metrics, edge_metrics and activity_metrics
# ---------------------------------------------------------------------------------------------

def error_category(status, error):
    """Short failure category from the final error message (None for completed runs)."""
    if status == "completed":
        return None
    for text, label in ERROR_CATEGORIES.items():
        if text in (error or ""):
            return label
    if status != "failed":
        return status
    return "other"


def duration_bin(days):
    for label, low, high in DURATION_BINS:
        if label == "0" and days == 0:
            return label
        if label != "0" and low < days <= high:
            return label


def score_run(ids, entry, project):
    """Return (project row, edge rows, activity rows) for one project-seed run."""
    saved = entry["saved"]
    manifest = entry["manifest"]
    schedule = entry["schedule"]
    groups = project["groups"]
    ref_edges = project["edges"]
    ref_in, ref_out, ref_isolated = project["degrees"]
    ref_scope = Counter(st.wbs_scope(edge, groups) for edge in ref_edges)

    # input and reference files must be the ones the run used (hashes saved in run.json)
    input_ok = None
    if "input_sha256" in manifest:
        input_ok = manifest["input_sha256"] == sha256(project["input_path"])
    reference_ok = None
    if "reference_sha256" in manifest:
        reference_ok = manifest["reference_sha256"] == sha256(project["reference_path"])

    row = {
        **ids,
        "status": entry["status"],
        "error_category": error_category(entry["status"], saved.get("error")),
        "error": saved.get("error"),
        "recorded_attempts": entry["attempts"],
        # a project is only retried after a failure, so >1 attempt means the first one failed
        "first_attempt_completed": entry["status"] == "completed" and entry["attempts"] <= 1,
        "ended_with_eos": saved.get("ended_with_eos"),
        "n_activities": project["n_activities"],
        "n_wbs_groups": len(set(groups.values()) - {None}),
        "ref_edges": len(ref_edges),
        "ref_within_edges": ref_scope["within"],
        "ref_cross_edges": ref_scope["cross"],
        "ref_non_fs_edges": sum(kind != "FS" for _, _, kind in ref_edges),
        "ref_nonzero_lag_edges": sum(lag != 0 for lag in ref_edges.values()),
        "ref_isolated_activities": len(ref_isolated),
        "ref_duration_count": sum(days is not None for days in project["durations"].values()),
        "input_tokens": saved.get("input_tokens"),
        "output_tokens": saved.get("output_tokens"),
        "latency_seconds": saved.get("generation_latency_seconds"),
        "official_dependency_f1": saved.get("dependency_f1"),
        "official_duration_mae_days": saved.get("duration_mae_days"),
        "input_sha256_ok": input_ok,
        "reference_sha256_ok": reference_ok,
    }
    if row["input_tokens"] is not None and row["output_tokens"] is not None:
        row["total_tokens"] = row["input_tokens"] + row["output_tokens"]

    edge_ids = {key: ids[key] for key in ("config", "model", "project_id", "seed")}

    # Failed run: there is no observed prediction. Its reference edges are marked
    # "unavailable" and are not counted as omissions.
    if schedule is None:
        edges = []
        for (predecessor, successor, kind), lag in sorted(ref_edges.items()):
            edges.append({
                **edge_ids,
                "predecessor": predecessor,
                "successor": successor,
                "type": kind,
                "wbs_scope": st.wbs_scope((predecessor, successor, kind), groups),
                "in_reference": True,
                "reference_lag_days": lag,
                "prediction_status": "unavailable",
            })

        activities = []
        for activity_id in sorted(groups):
            reference_days = project["durations"].get(activity_id)
            reference_bin = None
            if reference_days is not None:
                reference_bin = duration_bin(project["durations"][activity_id])
            activities.append({
                **edge_ids,
                "activity_id": activity_id,
                "activity_name": project["names"][activity_id],
                "wbs_group": groups[activity_id],
                "reference_duration_days": reference_days,
                "reference_duration_bin": reference_bin,
                "reference_in_degree": ref_in[activity_id],
                "reference_out_degree": ref_out[activity_id],
                "reference_isolated": activity_id in ref_isolated,
                "prediction_available": "run_failed",
            })
        return row, edges, activities

    # Completed run: score the schedule with the official and the structural functions.
    official = evaluate(schedule, project["reference"])
    pred_edges = st.typed_edges(schedule)
    category = st.classify_predicted_edges(schedule, project["reference"], project["visible"])
    omission = st.classify_omissions(schedule, project["reference"])
    counts = st.edge_counts(schedule, project["reference"])
    pred_in, pred_out, pred_isolated = st.degrees(groups, pred_edges)
    exact_edges = [edge for edge, label in category.items() if label == "exact_match"]
    constraints = check_constraints(schedule, project["visible"])
    coverage = saved.get("input_activity_coverage") or {}

    row.update({
        "pred_edges": len(pred_edges),
        "pred_non_fs_edges": sum(kind != "FS" for _, _, kind in pred_edges),
        "pred_nonzero_lag_edges": sum(lag != 0 for lag in pred_edges.values()),
        "pred_isolated_activities": len(pred_isolated),
        # activities connected in the reference but isolated in the prediction
        "ref_connected_isolated_in_pred": len(pred_isolated - ref_isolated),
        "typed_matched": counts["typed"][2],
        "non_fs_matched": sum(edge[2] != "FS" for edge in exact_edges),
    })

    n_predicted, n_reference, n_matched = counts["typed"]
    row["typed_precision"] = ratio(n_matched, n_predicted)
    row["typed_recall"] = ratio(n_matched, n_reference)
    row["typed_f1"] = ratio(2 * n_matched, n_predicted + n_reference)

    for level in ("directed", "undirected"):
        level_predicted, level_reference, level_matched = counts[level]
        row[f"{level}_pred"] = level_predicted
        row[f"{level}_ref"] = level_reference
        row[f"{level}_matched"] = level_matched

    for scope in ("within", "cross"):
        row[f"{scope}_pred"] = sum(st.wbs_scope(edge, groups) == scope for edge in pred_edges)
        row[f"{scope}_matched"] = sum(st.wbs_scope(edge, groups) == scope for edge in exact_edges)

    for label in st.PREDICTED_CATEGORIES:
        row["pred_" + label] = sum(value == label for value in category.values())
    for label in st.OMISSION_CATEGORIES:
        row["omitted_" + label] = sum(value == label for value in omission.values())

    # activity rows: durations, errors, degrees and isolation
    activities = []
    predicted_days = {}
    for activity in schedule["activities"]:
        predicted_days[activity["id"]] = activity["duration_days"]
    for activity_id in sorted(groups):
        reference_days = project["durations"].get(activity_id)
        prediction = predicted_days.get(activity_id)

        if prediction is not None:
            available = "yes"
        elif activity_id in predicted_days:
            available = "null_duration"
        else:
            available = "activity_missing"

        reference_bin = None
        if reference_days is not None:
            reference_bin = duration_bin(reference_days)

        activity = {
            **edge_ids,
            "activity_id": activity_id,
            "activity_name": project["names"][activity_id],
            "wbs_group": groups[activity_id],
            "reference_duration_days": reference_days,
            "reference_duration_bin": reference_bin,
            "reference_in_degree": ref_in[activity_id],
            "reference_out_degree": ref_out[activity_id],
            "reference_isolated": activity_id in ref_isolated,
            "predicted_in_degree": pred_in[activity_id],
            "predicted_out_degree": pred_out[activity_id],
            "predicted_isolated": activity_id in pred_isolated,
            "prediction_available": available,
            "predicted_duration_days": prediction,
        }
        if prediction is not None and reference_days is not None:
            activity["signed_error_days"] = prediction - reference_days
            activity["abs_error_days"] = abs(prediction - reference_days)
        activities.append(activity)

    signed_errors = [a["signed_error_days"] for a in activities if "signed_error_days" in a]
    mean_signed_error = None
    if signed_errors:
        mean_signed_error = sum(signed_errors) / len(signed_errors)

    row.update({
        "missing_activity_ids": len(coverage.get("missing_ids", [])),
        "renamed_activities": len(coverage.get("renamed_ids", [])),
        "has_directed_cycle": official["graph_checks"]["has_directed_cycle"],
        "temporal_status": constraints["timing"]["status"],
        "hard_violations": sum(violation["hard"] for violation in constraints["violations"]),
        "duration_pairs": len(signed_errors),
        "duration_coverage": official["duration_prediction_coverage"],
        "duration_mae_days": official["duration_mae_days"],
        "duration_mean_signed_error_days": mean_signed_error,
    })

    # edge rows: every typed edge in the reference or the prediction
    edges = []
    for edge in sorted(set(ref_edges) | set(pred_edges)):
        in_reference = edge in ref_edges
        in_prediction = edge in pred_edges
        edge_row = {
            **edge_ids,
            "predecessor": edge[0],
            "successor": edge[1],
            "type": edge[2],
            "wbs_scope": st.wbs_scope(edge, groups),
            "in_reference": in_reference,
            "reference_lag_days": ref_edges.get(edge),
            "prediction_status": "observed",
            "in_prediction": in_prediction,
            "predicted_lag_days": pred_edges.get(edge),
            "exact_match": in_reference and in_prediction,
            "predicted_category": category.get(edge),
            "omission_category": omission.get(edge),
        }
        if edge_row["exact_match"]:
            edge_row["lag_abs_error_days"] = abs(pred_edges[edge] - ref_edges[edge])
        edges.append(edge_row)

    return row, edges, activities


# ---------------------------------------------------------------------------------------------
# 3. Integrity checks
# ---------------------------------------------------------------------------------------------

def verify(P, E, entries, projects):
    """Stop with an AssertionError if any integrity check fails; return a one-line report."""
    done = P[P["status"] == "completed"]
    failed = P[P["status"] != "completed"]

    # identifiers present and unique
    id_columns = ["model", "config", "variant", "split", "seed", "project_id"]
    assert P[id_columns].notna().all().all(), "missing identifier"
    assert not P.duplicated(["project_id", "seed"]).any(), "duplicate project-seed row"
    assert len(P) == len(entries)

    # input and reference files match the ones used by the runs
    input_hashes_ok = (P["input_sha256_ok"] != False).all()          # noqa: E712
    reference_hashes_ok = (P["reference_sha256_ok"] != False).all()  # noqa: E712
    assert input_hashes_ok and reference_hashes_ok, \
        "an input or reference file differs from the one used by the run"

    # failed runs carry no prediction
    assert done["pred_edges"].notna().all() and failed["pred_edges"].isna().all(), \
        "failed run treated as a schedule"

    # the saved official scores are reproduced
    f1_gap = (done["typed_f1"] - done["official_dependency_f1"]).abs()
    assert (f1_gap < 1e-9).all(), "official F1 not reproduced"
    mae_gap = (done["duration_mae_days"] - done["official_duration_mae_days"]).abs()
    assert ((mae_gap < 1e-9) | done["duration_mae_days"].isna()).all(), \
        "official duration MAE not reproduced"

    # category counts add up to the edge counts
    predicted_columns = ["pred_" + label for label in st.PREDICTED_CATEGORIES]
    omitted_columns = ["omitted_" + label for label in st.OMISSION_CATEGORIES]
    assert (done[predicted_columns].sum(axis=1) == done["pred_edges"]).all()
    assert (done[omitted_columns].sum(axis=1) == done["ref_edges"] - done["typed_matched"]).all()
    assert (done["within_pred"] + done["cross_pred"] == done["pred_edges"]).all()

    observed = E[E["prediction_status"] == "observed"]
    assert observed["in_prediction"].sum() == done["pred_edges"].sum()
    assert E.loc[E["prediction_status"] == "unavailable", "omission_category"].isna().all()

    # predicted activity IDs equal the input/reference activity IDs
    for entry in entries:
        if entry["schedule"] is not None:
            predicted_ids = {activity["id"] for activity in entry["schedule"]["activities"]}
            assert predicted_ids == set(projects[entry["project_id"]]["groups"])

    n_input_ok = int((P["input_sha256_ok"] == True).sum())          # noqa: E712
    n_reference_ok = int((P["reference_sha256_ok"] == True).sum())  # noqa: E712
    return (
        f"{len(P)} project-seed runs ({len(done)} completed, {len(failed)} without a schedule); "
        f"{n_input_ok + n_reference_ok} input/reference hashes match; "
        f"official F1 and MAE reproduced; category counts reconcile"
    )


# ---------------------------------------------------------------------------------------------
# 4. Summary (A1-A6), one value per row
# ---------------------------------------------------------------------------------------------

def spearman(x, y, permutations=10000):
    """Spearman rho and a two-sided permutation p-value (fixed random seed)."""
    rank_x = x.rank().to_numpy()
    rank_y = y.rank().to_numpy()
    rho = np.corrcoef(rank_x, rank_y)[0, 1]

    rng = np.random.default_rng(0)
    shuffled = []
    for _ in range(permutations):
        shuffled.append(np.corrcoef(rank_x, rng.permutation(rank_y))[0, 1])

    as_extreme = np.sum(np.abs(shuffled) >= abs(rho) - 1e-12)
    p_value = (as_extreme + 1) / (permutations + 1)
    return rho, p_value


def summarize(P, E, A, projects):
    rows = []

    def add(analysis, metric, value, aggregation, n, subgroup="all", seed="all"):
        if isinstance(value, float) and math.isnan(value):
            value = None
        rows.append({
            "analysis": analysis,
            "metric": metric,
            "value": value,
            "aggregation": aggregation,
            "subgroup": subgroup,
            "seed": seed,
            "n": n,
        })

    done = P[P["status"] == "completed"]
    observed = E[E["prediction_status"] == "observed"]

    # ----- A1: typed precision, recall and F1 -----
    def typed_scores(runs, seed="all"):
        completed = runs[runs["status"] == "completed"]
        matched = completed["typed_matched"].sum()
        predicted = completed["pred_edges"].sum()
        reference_completed = completed["ref_edges"].sum()
        reference_all = runs["ref_edges"].sum()  # keeps the reference edges of failed runs

        add("A1", "typed_precision", ratio(matched, predicted),
            "micro_completed", predicted, seed=seed)
        add("A1", "typed_recall", ratio(matched, reference_completed),
            "micro_completed", reference_completed, seed=seed)
        add("A1", "typed_f1", ratio(2 * matched, predicted + reference_completed),
            "micro_completed", predicted + reference_completed, seed=seed)
        add("A1", "typed_recall", ratio(matched, reference_all),
            "micro_end_to_end", reference_all, seed=seed)
        add("A1", "typed_f1", ratio(2 * matched, predicted + reference_all),
            "micro_end_to_end", predicted + reference_all, seed=seed)

        for score in ("precision", "recall", "f1"):
            column = f"typed_{score}"
            add("A1", column, completed[column].mean(),
                "macro_completed", len(completed), seed=seed)
            # end-to-end macro: a failed run scores 0 (the official convention)
            add("A1", column, runs[column].fillna(0).mean(),
                "macro_end_to_end", len(runs), seed=seed)

    typed_scores(P)

    seeds = sorted(P["seed"].unique())
    if len(seeds) > 1:
        per_seed_f1 = []
        for seed in seeds:
            per_seed_f1.append(P[P["seed"] == seed]["typed_f1"].fillna(0).mean())
        for seed, value in zip(seeds, per_seed_f1):
            add("A1", "typed_f1", value, "macro_end_to_end",
                int((P["seed"] == seed).sum()), seed=seed)
        add("A1", "typed_f1", np.mean(per_seed_f1),
            "macro_end_to_end_mean_over_seeds", len(seeds))
        add("A1", "typed_f1", np.std(per_seed_f1, ddof=1),
            "macro_end_to_end_sd_over_seeds", len(seeds))

    add("A1", "pred_ref_edge_ratio", ratio(done["pred_edges"].sum(), done["ref_edges"].sum()),
        "micro_completed", len(done))

    n_activities = done["n_activities"].sum()
    n_ref_connected = n_activities - done["ref_isolated_activities"].sum()
    add("A1", "pred_isolated_ratio",
        ratio(done["pred_isolated_activities"].sum(), n_activities),
        "micro_completed", n_activities)
    add("A1", "ref_isolated_ratio",
        ratio(done["ref_isolated_activities"].sum(), n_activities),
        "micro_completed", n_activities)
    add("A1", "ref_connected_isolated_fraction",
        ratio(done["ref_connected_isolated_in_pred"].sum(), n_ref_connected),
        "micro_completed", n_ref_connected)

    # project-size correlations: one value per project (mean over its completed seeds)
    with_ratio = done.assign(pred_ref_ratio=done["pred_edges"] / done["ref_edges"])
    per_project = with_ratio.groupby("project_id").mean(numeric_only=True)
    for metric in ("typed_f1", "typed_precision", "typed_recall", "pred_ref_ratio"):
        rho, p_value = spearman(per_project["n_activities"], per_project[metric])
        add("A1", f"spearman_rho:{metric}~n_activities", rho,
            "project_means", len(per_project))
        add("A1", f"spearman_p:{metric}~n_activities", p_value,
            "permutation_10000", len(per_project))

    # ----- A2: hierarchical F1, error taxonomies, relationship types, lags -----
    level_columns = {
        "undirected": ("undirected_pred", "undirected_ref", "undirected_matched"),
        "directed": ("directed_pred", "directed_ref", "directed_matched"),
        "typed": ("pred_edges", "ref_edges", "typed_matched"),
    }
    for level, (pred_column, ref_column, match_column) in level_columns.items():
        total = done[pred_column].sum() + done[ref_column].sum()
        add("A2", f"{level}_f1", ratio(2 * done[match_column].sum(), total),
            "micro_completed", total)
        per_run_f1 = 2 * done[match_column] / (done[pred_column] + done[ref_column])
        add("A2", f"{level}_f1", per_run_f1.mean(), "macro_completed", len(done))

    n_pred = done["pred_edges"].sum()
    n_ref = done["ref_edges"].sum()
    for label in st.PREDICTED_CATEGORIES:
        add("A2", f"predicted_share:{label}", ratio(done["pred_" + label].sum(), n_pred),
            "micro_completed", n_pred)
    # reference composition: recovered + the five omission categories add up to 100 %
    add("A2", "reference_share:recovered", ratio(done["typed_matched"].sum(), n_ref),
        "micro_completed", n_ref)
    for label in st.OMISSION_CATEGORIES:
        add("A2", f"reference_share:{label}", ratio(done["omitted_" + label].sum(), n_ref),
            "micro_completed", n_ref)

    reference_rows = observed[observed["in_reference"] == True]    # noqa: E712
    predicted_rows = observed[observed["in_prediction"] == True]   # noqa: E712
    for kind in ("FS", "SS", "FF", "SF"):
        add("A2", f"reference_type_count:{kind}", int((reference_rows["type"] == kind).sum()),
            "count_completed", len(reference_rows))
        add("A2", f"predicted_type_count:{kind}", int((predicted_rows["type"] == kind).sum()),
            "count_completed", len(predicted_rows))

    add("A2", "non_fs_recall",
        ratio(done["non_fs_matched"].sum(), done["ref_non_fs_edges"].sum()),
        "micro_completed", done["ref_non_fs_edges"].sum())
    add("A2", "nonzero_lag_rate_predicted", ratio(done["pred_nonzero_lag_edges"].sum(), n_pred),
        "micro_completed", n_pred)
    add("A2", "nonzero_lag_rate_reference", ratio(done["ref_nonzero_lag_edges"].sum(), n_ref),
        "micro_completed", n_ref)
    # lags are comparable only on exact typed matches
    exact = observed[observed["exact_match"] == True]  # noqa: E712
    add("A2", "lag_mae_days_exact_matches", exact["lag_abs_error_days"].mean(),
        "micro_completed", len(exact))

    # ----- A3: within- vs cross-WBS, over projects whose reference has cross-WBS edges -----
    main = done[done["ref_cross_edges"] > 0]
    add("A3", "projects_with_reference_cross_edges", main["project_id"].nunique(),
        "count", P["project_id"].nunique())
    for scope in ("within", "cross"):
        predicted = main[f"{scope}_pred"].sum()
        reference = main[f"ref_{scope}_edges"].sum()
        matched = main[f"{scope}_matched"].sum()
        add("A3", f"{scope}_precision", ratio(matched, predicted), "micro_completed", predicted)
        add("A3", f"{scope}_recall", ratio(matched, reference), "micro_completed", reference)
        add("A3", f"{scope}_f1", ratio(2 * matched, predicted + reference),
            "micro_completed", predicted + reference)

        per_run_total = main[f"{scope}_pred"] + main[f"ref_{scope}_edges"]
        per_run_f1 = 2 * main[f"{scope}_matched"] / per_run_total
        add("A3", f"{scope}_f1", per_run_f1.mean(), "macro_completed", len(main))

    # ----- A4: consistency across seeds -----
    # Only projects whose every seed completed; a failed seed is never an empty graph.
    if len(seeds) > 1:
        seeds_completed = done.groupby("project_id")["seed"].nunique()
        full_projects = sorted(seeds_completed[seeds_completed == len(seeds)].index)
        group = f"projects_with_all_{len(seeds)}_seeds"
        add("A4", "projects_with_all_seeds_completed", len(full_projects), "count",
            P["project_id"].nunique(), subgroup=group)

        # predicted typed-edge set of every completed run
        predicted_sets = {}
        predicted_edge_rows = observed[observed["in_prediction"] == True]  # noqa: E712
        for (project_id, seed), group_rows in predicted_edge_rows.groupby(["project_id", "seed"]):
            predicted_sets[(project_id, seed)] = set(zip(
                group_rows["predecessor"], group_rows["successor"], group_rows["type"]
            ))

        jaccards = []
        hit_frequency = Counter()       # reference edge -> number of seeds that recovered it
        wrong_frequency = Counter()     # wrong edge -> number of seeds that predicted it
        single_run_hits = 0
        union_hits = 0
        n_reference_full = 0
        for project_id in full_projects:
            reference = set(projects[project_id]["edges"])
            runs = [predicted_sets.get((project_id, seed), set()) for seed in seeds]

            for run_a, run_b in combinations(runs, 2):
                union = run_a | run_b
                jaccards.append(len(run_a & run_b) / len(union) if union else 1.0)

            for edge in reference:
                hit_frequency[sum(edge in run for run in runs)] += 1

            wrong_edges = Counter()
            for run in runs:
                for edge in run - reference:
                    wrong_edges[edge] += 1
            wrong_frequency.update(wrong_edges.values())

            single_run_hits += sum(len(run & reference) for run in runs) / len(seeds)
            union_hits += len(set().union(*runs) & reference)
            n_reference_full += len(reference)

        add("A4", "typed_edge_jaccard", np.mean(jaccards), "mean_over_seed_pairs",
            len(jaccards), subgroup=group)
        for k in range(len(seeds) + 1):
            add("A4", f"reference_edges_hit_{k}_of_{len(seeds)}", hit_frequency[k], "count",
                n_reference_full, subgroup=group)
        add("A4", "persistent_false_negative_share", ratio(hit_frequency[0], n_reference_full),
            "micro", n_reference_full, subgroup=group)

        n_unique_wrong = sum(wrong_frequency.values())
        add("A4", "persistent_false_positive_share",
            ratio(wrong_frequency[len(seeds)], n_unique_wrong),
            "share_of_unique_wrong_edges", n_unique_wrong, subgroup=group)
        add("A4", "average_single_run_recall", ratio(single_run_hits, n_reference_full),
            "micro", n_reference_full, subgroup=group)
        # diagnostic upper bound (uses the reference to pick edges), not a deployable ensemble
        add("A4", "oracle_union_recall", ratio(union_hits, n_reference_full),
            "micro", n_reference_full, subgroup=group)

    # ----- A5: durations (missing predictions are not errors; they lower coverage) -----
    paired = A[A["signed_error_days"].notna()]
    with_reference = A[A["reference_duration_days"].notna()]
    in_completed_runs = int((with_reference["prediction_available"] != "run_failed").sum())

    add("A5", "duration_mae_days", paired["abs_error_days"].mean(),
        "micro_activities", len(paired))
    add("A5", "duration_mae_days", done["duration_mae_days"].mean(),
        "macro_completed", len(done))
    add("A5", "duration_mean_signed_error_days", paired["signed_error_days"].mean(),
        "micro_activities", len(paired))
    add("A5", "duration_coverage", ratio(len(paired), in_completed_runs),
        "completed", in_completed_runs)
    add("A5", "duration_coverage", ratio(len(paired), len(with_reference)),
        "end_to_end", len(with_reference))

    for label, _, _ in DURATION_BINS:
        in_bin = paired["reference_duration_bin"] == label
        errors = paired.loc[in_bin, "signed_error_days"]
        add("A5", "median_signed_error_days", errors.median(),
            "micro_activities", len(errors), subgroup=label)
        add("A5", "mean_signed_error_days", errors.mean(),
            "micro_activities", len(errors), subgroup=label)

    # ----- A6: reliability and recorded (last-attempt) cost -----
    add("A6", "first_attempt_completion_rate", P["first_attempt_completed"].mean(),
        "share", len(P))
    add("A6", "final_completion_rate", (P["status"] == "completed").mean(), "share", len(P))
    add("A6", "recorded_attempts", int(P["recorded_attempts"].sum()), "count", len(P))
    for category, count in P["error_category"].value_counts().items():
        add("A6", f"final_failures:{category}", int(count), "count", len(P))

    add("A6", "non_empty_schedules", int((done["pred_edges"] > 0).sum()), "count", len(done))
    add("A6", "runs_with_directed_cycle", int(done["has_directed_cycle"].sum()),
        "count", len(done))
    add("A6", "runs_with_hard_violation", int((done["hard_violations"] > 0).sum()),
        "count", len(done))
    for status, count in done["temporal_status"].value_counts().items():
        add("A6", f"temporal_status:{status}", int(count), "count", len(done))

    for column in ("total_tokens", "latency_seconds"):
        n_recorded = int(P[column].notna().sum())
        add("A6", f"{column}_last_attempt", P[column].sum(), "sum", n_recorded)
        add("A6", f"{column}_last_attempt", P[column].median(), "median", n_recorded)
    add("A6", "correct_typed_edges_per_1k_tokens",
        ratio(1000 * done["typed_matched"].sum(), P["total_tokens"].sum()),
        "all_runs_last_attempt", len(P))

    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------------------------
# 5. Main
# ---------------------------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--config", required=True, help="configuration label, e.g. A, B, C")
    parser.add_argument(
        "--runs", nargs="+",
        help="run folders or glob patterns of ONE condition (default: known runs)",
    )
    parser.add_argument("--data-root", default="data/07_test-train")
    parser.add_argument("--out", default="analyses/results")
    args = parser.parse_args()

    patterns = args.runs or [DEFAULT_RUNS.get(args.config, "")]
    run_dirs = set()
    for pattern in patterns:
        run_dirs.update(glob.glob(str(REPO_ROOT / pattern)))
    run_dirs = sorted(run_dirs)
    if not run_dirs:
        parser.error(f"no run folders match {patterns}")

    entries, (model, variant, split) = load_runs(run_dirs)
    projects = load_references(REPO_ROOT / args.data_root, split)

    project_rows = []
    edge_rows = []
    activity_rows = []
    for entry in entries:
        ids = {
            "model": model,
            "config": args.config,
            "variant": variant,
            "split": split,
            "project_id": entry["project_id"],
            "seed": entry["seed"],
        }
        row, edges, activities = score_run(ids, entry, projects[entry["project_id"]])
        project_rows.append(row)
        edge_rows += edges
        activity_rows += activities

    P = pd.DataFrame(project_rows)
    E = pd.DataFrame(edge_rows)
    A = pd.DataFrame(activity_rows)
    print("verified:", verify(P, E, entries, projects))

    S = summarize(P, E, A, projects)
    condition_columns = {"model": model, "config": args.config, "variant": variant, "split": split}
    for position, (name, value) in enumerate(condition_columns.items()):
        S.insert(position, name, value)

    model_name = model.split("/")[-1]
    out = REPO_ROOT / args.out / f"{args.config}_{variant}_{model_name}"
    out.mkdir(parents=True, exist_ok=True)
    tables = {"project": P, "edge": E, "activity": A, "summary": S}
    for name, table in tables.items():
        table.to_csv(out / f"{name}_metrics.csv", index=False, na_rep="N/A", float_format="%.6g")

    seed_list = sorted(int(seed) for seed in P["seed"].unique())
    print(f"wrote {out} ({len(P)} project rows, {len(S)} summary rows; seeds {seed_list})")


if __name__ == "__main__":
    main()
