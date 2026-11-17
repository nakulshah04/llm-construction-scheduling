"""Config c (sequential): dependency -> duration -> resource specialists, LangGraph linear pipeline."""
import json

from src.agents.base import IncompleteGeneration
from src.agents.fakes import sequential_fake
from src.experiments.pipeline import PipelineResult, register
from src.generation.schema import project_input, validate_schedule


def final_raw(ctx):
    return json.dumps([{"role": r["role"], "raw_response": r["raw_response"]} for r in ctx.llm.records], indent=1)


@register("multiagent_sequential", fake=sequential_fake)
def multiagent_sequential(config):
    from src.agents.graphs.sequential import build_graph
    dedupe = bool(config.get("params", {}).get("dedupe_exact_duplicates", False))

    def run(project, ctx):
        visible = project_input(project)
        try:
            state = build_graph(ctx, dedupe).invoke({"visible": visible})
        except IncompleteGeneration as stop:
            return PipelineResult(raw_response=final_raw(ctx), status=stop.status, error=str(stop))
        schedule = validate_schedule(state["schedule"], visible["project_id"])
        return PipelineResult(schedule=schedule, raw_response=final_raw(ctx), notes=state.get("notes", []))
    return run
