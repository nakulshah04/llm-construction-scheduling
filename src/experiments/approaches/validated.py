"""Config e: any base approach plus constraint validation (detect-only or validate-and-repair)."""
import json

from src.agents.fakes import repair_fake, role_of
from src.experiments.approaches.multiagent_rag import rag_fake
from src.experiments.pipeline import PIPELINES, chain_fake, load_approaches, register
from src.generation.baseline import write_json
from src.generation.schema import project_input
from src.validation import cpsat
from src.validation.repair import DEFAULTS, build_graph
from src.validation.checks import validate


def validated_fake(messages):
    role = role_of(messages)
    if role == "repair":
        return repair_fake(messages)
    return chain_fake(messages) if role is None else rag_fake(messages)


@register("validated", fake=validated_fake)
def validated(config):
    params = {**DEFAULTS, **config.get("params", {})}
    base_name = params.get("base_approach")
    load_approaches()
    if base_name not in PIPELINES or base_name == "validated":
        raise ValueError(f"validated needs params.base_approach in {sorted(set(PIPELINES) - {'validated'})}")
    if params["mode"] not in ("detect", "repair"):
        raise ValueError("params.mode must be 'detect' or 'repair'")
    base_run = PIPELINES[base_name](config)

    def run(project, ctx):
        result = base_run(project, ctx)
        if result.schedule is None or result.status != "completed":
            return result
        visible = project_input(project)
        state = build_graph(ctx, params).invoke({"schedule": result.schedule, "visible": visible, "rounds": 0, "log": [], "notes": []})
        first, last = state["log"][0], state["log"][-1]
        info = {"mode": params["mode"], "initial": {k: first[k] for k in ("hard", "soft", "kinds", "violations")},
                "final": {k: last[k] for k in ("hard", "soft", "kinds", "violations")}, "timing_final": state["timing"],
                "rounds": state["rounds"], "patch_notes": state.get("notes", [])}
        if params["cpsat"] and cpsat.available():
            info["cpsat_initial"] = cpsat.schedule_makespan(result.schedule, visible, params["cpsat_time_limit"])
            info["cpsat_final"] = cpsat.schedule_makespan(state["schedule"], visible, params["cpsat_time_limit"])
        write_json(ctx.run_dir / "validation.json", info)
        result.schedule = state["schedule"]
        result.violations = [v["message"] for v in state["violations"]]
        result.repair_rounds = state["rounds"]
        result.notes = list(result.notes) + [f"validation initial: {first['hard']} hard / {first['soft']} soft violations"] + state.get("notes", [])
        return result
    return run
