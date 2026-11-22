"""Shared trial loop for every configuration (a single ... e validated).

Output layout (same files the baseline trials produced, plus project-results.json):
    <output>/trial.json            plan + per-project results + sessions
    <output>/project-results.json  trial.json["results"] (what plot/compare read)
    <output>/summary.json          completion, F1, duration, cost totals
    <output>/projects/<project_id>/{run.json, input.json, raw_response.txt, schedule.json,
                                    metrics.json, diagnostics.json, evidence.json, calls/}
Resuming skips completed projects; any change to config/model/seed/split is refused
(use a new output folder), the same freeze rule as the original validation trials.
"""
import hashlib
import json
import math
import os
import time
from collections import Counter
from pathlib import Path

from src.experiments.config import config_sha256
from src.experiments.pipeline import Context, build_pipeline
from src.experiments.scoring import write_metrics
from src.generation.baseline import read_json, write_json
from src.generation.dev_batch import summary_row
from src.generation.llm import RecordingLLM
from src.generation.schema import project_input

SPLITS = ("train", "validation", "test")


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def git_state():
    """Commit and dirty flag of the code that produced a run (None outside a git checkout)."""
    import subprocess
    try:
        run = lambda *a: subprocess.run(["git", *a], capture_output=True, text=True, check=True, cwd=Path(__file__).parents[2]).stdout.strip()
        return {"commit": run("rev-parse", "HEAD"), "dirty": bool(run("status", "--porcelain", "--", "src", "configs"))}
    except (OSError, subprocess.CalledProcessError):
        return None


def load_projects(data_root, split, allow_test=False):
    """Named model inputs of one split, smallest first. Test is opt-in and never default."""
    if split not in SPLITS:
        raise ValueError(f"split must be one of {SPLITS}")
    if split == "test" and not allow_test:
        raise ValueError("The test split is frozen: pass allow_test only for the final, frozen run")
    data_root = Path(data_root)
    allowed = set(read_json(data_root / "splits.json")["splits"][split])
    items = []
    for path in sorted((data_root / split / "inputs").glob("*.json")):
        record = read_json(path)
        if record.get("split") != split or record.get("access") != "model_input" or record["project_id"] not in allowed:
            raise ValueError(f"Unexpected input in {split} folder: {path.name}")
        reference = data_root / split / "references" / path.name.replace("_input.json", "_reference.json")
        items.append({"project_id": record["project_id"], "record": record, "input_path": path,
                      "reference_path": reference if reference.is_file() else None,
                      "activity_count": len(project_input(record)["activities"])})
    if {i["project_id"] for i in items} != allowed:
        raise ValueError(f"{split} inputs do not match splits.json membership")
    return sorted(items, key=lambda i: (i["activity_count"], i["project_id"]))


def load_project_file(path, reference_path=None):
    record = read_json(path)
    return [{"project_id": project_input(record)["project_id"], "record": record, "input_path": Path(path),
             "reference_path": Path(reference_path) if reference_path else None,
             "activity_count": len(project_input(record)["activities"])}]


def settings_for(activity_count):
    tokens = min(65536, 512 + 160 * activity_count)
    seconds = min(10800, max(900, 60 + math.ceil(tokens / 6)))
    return {"max_new_tokens": tokens, "do_sample": True, "temperature": 0.7, "top_p": 0.8,
            "top_k": 20, "repetition_penalty": 1.0, "max_time": seconds}


def atomic_write(path, value):
    tmp = Path(str(path) + ".tmp")
    write_json(tmp, value)
    os.replace(tmp, path)


def summarize(plan, rows):
    total, good = len(plan["projects"]), [r for r in rows if r["status"] == "completed"]
    f1 = [(r.get("dependency_f1") or 0, r.get("predicted_dependencies") or 0, r.get("reference_dependencies") or 0) for r in good]
    matched = sum(f * (p + t) / 2 for f, p, t in f1)
    denominator = sum(p + t for _, p, t in f1)
    maes = [r["duration_mae_days"] for r in good if r.get("duration_mae_days") is not None]
    cover = [r["duration_prediction_coverage"] for r in good if r.get("duration_prediction_coverage") is not None]
    return {"config": plan["config"]["name"], "total_projects": total, "attempted": len(rows), "completed": len(good),
            "failed_or_interrupted": len(rows) - len(good), "pending": total - len(rows),
            "status_counts": dict(Counter(r["status"] for r in rows)), "completion_rate": len(good) / total if total else None,
            "macro_dependency_f1_attempted_failures_zero": (sum(r.get("dependency_f1") or 0 for r in good) / len(rows) if rows else None),
            "successful_only": {"project_count": len(good), "micro_dependency_f1": 2 * matched / denominator if denominator else None,
                "mean_project_duration_mae_days": sum(maes) / len(maes) if maes else None,
                "mean_duration_prediction_coverage": sum(cover) / len(cover) if cover else None},
            "empty_predictions": sum(1 for r in good if (r.get("predicted_dependencies") or 0) == 0 and (r.get("reference_dependencies") or 0) > 0),
            "cost": {"llm_calls": sum(r.get("llm_calls") or 0 for r in rows),
                     "input_tokens": sum(r.get("input_tokens") or 0 for r in rows),
                     "output_tokens": sum(r.get("output_tokens") or 0 for r in rows),
                     "generation_latency_seconds": sum(r.get("generation_latency_seconds") or 0 for r in rows)},
            "note": "Partial until pending=0. Successful-only metrics exclude failed projects; always report completion, failure and empty-prediction counts. One seed does not measure repeated-run reliability."}


def open_trial(output_root, plan):
    path = Path(output_root) / "trial.json"
    if path.is_file():
        state = read_json(path)
        keys = ("config_sha256", "model", "seed", "split")
        if any(state["plan"].get(k) != plan.get(k) for k in keys) or \
                [p["project_id"] for p in state["plan"]["projects"]] != [p["project_id"] for p in plan["projects"]]:
            raise ValueError("Frozen trial settings changed. Use a new experiment folder.")
        return state
    return {"plan": plan, "status": "new", "results": [], "sessions": []}


def save_state(output_root, state):
    output_root = Path(output_root)
    atomic_write(output_root / "trial.json", state)
    atomic_write(output_root / "project-results.json", state["results"])
    atomic_write(output_root / "summary.json", summarize(state["plan"], state["results"]))


def release_gpu_memory():
    import sys
    torch = sys.modules.get("torch")
    if torch is not None and torch.cuda.is_available():
        torch.cuda.empty_cache()


def run_project(item, pipeline, llm, config, seed, output_root):
    run_dir = Path(output_root) / "projects" / item["project_id"]
    run_dir.mkdir(parents=True, exist_ok=True)
    visible = project_input(item["record"])
    write_json(run_dir / "input.json", visible)
    settings = settings_for(item["activity_count"])
    recorder = RecordingLLM(llm, run_dir)
    manifest = {"project_id": item["project_id"], "config": config["name"], "approach": config["approach"],
                "prompt_version": config["prompt_version"], "seed": seed, "generation": settings,
                "input_sha256": digest(item["input_path"]), "status": "generating"}
    started, result = time.perf_counter(), None
    try:
        result = pipeline(item["record"], Context(recorder, settings, seed, run_dir, config))
        manifest.update(status=result.status, error=result.error, retrieved_ids=result.retrieved_ids,
                        n_violations=len(result.violations), repair_rounds=result.repair_rounds, notes=result.notes)
        write_json(run_dir / "evidence.json", result.evidence)
        if result.schedule is not None and result.status == "completed":
            write_json(run_dir / "schedule.json", result.schedule)
            manifest.update(write_metrics(run_dir, result.schedule, visible, item["reference_path"]))
    except (ValueError, TypeError, KeyError) as error:   # json.JSONDecodeError is a ValueError
        manifest.update(status="failed", error=f"{type(error).__name__}: {error}")
    except RuntimeError as error:   # a CUDA out-of-memory on one huge project must not kill the session
        if "out of memory" not in str(error).lower():
            raise
        manifest.update(status="failed", error=f"OutOfMemoryError: {str(error)[:200]}")
        release_gpu_memory()
    finally:
        raw = result.raw_response if result is not None and result.raw_response is not None else recorder.last_raw
        if raw is not None:
            (run_dir / "raw_response.txt").write_text(raw, encoding="utf-8")
        manifest.update(recorder.totals())
        manifest["total_elapsed_seconds"] = time.perf_counter() - started
        write_json(run_dir / "run.json", manifest)
    row = summary_row(run_dir)
    row.update({k: manifest.get(k) for k in ("llm_calls", "n_violations", "repair_rounds")})
    row["retrieved_count"] = len(manifest.get("retrieved_ids") or [])
    row["ended_with_eos"] = manifest.get("ended_with_eos")
    return row


def run_experiment(config, projects, llm, output_root, *, model="fake", split="validation", seed=42,
                   session_seconds=None, verbose=True):
    output_root = Path(output_root)
    output_root.mkdir(parents=True, exist_ok=True)
    plan = {"schema": "experiment-trial/1", "config": config, "config_sha256": config_sha256(config),
            "model": model, "seed": seed, "split": split,
            "projects": [{"project_id": p["project_id"], "activity_count": p["activity_count"],
                          "input_sha256": digest(p["input_path"])} for p in projects]}
    state = open_trial(output_root, plan)
    done = {r["project_id"] for r in state["results"] if r["status"] == "completed"}
    retried = {r["project_id"] for r in state["results"] if r["status"] != "completed"}
    # never-attempted projects first, so retries cannot use up the budget the largest project needs
    projects = sorted(projects, key=lambda p: p["project_id"] in retried)
    state["results"] = [r for r in state["results"] if r["project_id"] in done]
    pipeline = build_pipeline(config)
    llm.load()
    state["plan"]["engine"] = getattr(llm, "metadata", {})
    state["plan"].setdefault("git", git_state())
    session_started = time.monotonic()
    session = {"budget_seconds": session_seconds, "attempted": [], "status": "running"}
    state["sessions"].append(session)
    for item in projects:
        if item["project_id"] in done:
            continue
        need = settings_for(item["activity_count"])["max_time"] + 300
        if session_seconds is not None and session_seconds - (time.monotonic() - session_started) < need:
            session["status"] = "stopped_for_budget"
            break
        if verbose:
            print(f"[{config['name']}] {item['project_id']} ({item['activity_count']} activities)", flush=True)
        row = run_project(item, pipeline, llm, config, seed, output_root)
        state["results"].append(row)
        session["attempted"].append(item["project_id"])
        state["status"] = "running"
        save_state(output_root, state)
    else:
        session["status"] = "finished"
    state["status"] = "complete" if len(state["results"]) == len(projects) and \
        all(r["status"] == "completed" for r in state["results"]) else "partial"
    save_state(output_root, state)
    return output_root
