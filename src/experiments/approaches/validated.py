"""Config e: any base approach plus constraint validation (detect-only or validate-and-repair)."""
import json

from src.agents.fakes import repair_fake, role_of
from src.experiments.approaches.multiagent_rag import rag_fake
from src.experiments.pipeline import PIPELINES, PipelineResult, chain_fake, incomplete_status, load_approaches, parse_schedule, register
from src.generation.baseline import write_json
from src.generation.schema import project_input
from src.validation import cpsat
from src.validation.repair import DEFAULTS, build_graph
from src.validation.checks import validate


SINGLE_OUTPUT_BASES = {"single", "rag"}   # the base's one LLM call returns the whole schedule, so its output can be re-asked

REASK = ("Your previous answer could not be used: {error}\nReturn the complete corrected JSON schedule only, "
         "exactly in the required format, with no commentary. Do not drop activities or dependencies.")


def reask(ctx, project_id, error, retries):
    """Format repair: show the model its own invalid output and the parser/schema error, up to `retries` times."""
    for _ in range(retries):
        last = ctx.llm.records[-1]
        messages = last["messages"] + [{"role": "assistant", "content": last["raw_response"]},
                                       {"role": "user", "content": REASK.format(error=str(error)[:500])}]
        raw, usage = ctx.llm.generate(messages, ctx.settings, ctx.seed, role="format_repair")
        status = incomplete_status(usage, ctx.settings)
        if status:
            return PipelineResult(raw_response=raw, status=status, error="Format repair stopped before EOS.")
        try:
            return PipelineResult(schedule=parse_schedule(raw, project_id), raw_response=raw)
        except ValueError as again:
            error = again
    raise error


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
        try:
            result = base_run(project, ctx)
        except ValueError as error:      # json/schema failure of the base answer (the biggest loss: failures score 0)
            if params["format_retries"] < 1 or base_name not in SINGLE_OUTPUT_BASES or not ctx.llm.records:
                raise
            result = reask(ctx, project_input(project)["project_id"], error, params["format_retries"])
            result.notes = [f"format repair after: {str(error)[:200]}"]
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
