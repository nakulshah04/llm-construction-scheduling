"""Config c (hierarchical): per-WBS-bin group agents plus a cross-group linker, as a LangGraph map-reduce."""
from src.agents.base import IncompleteGeneration
from src.agents.fakes import hierarchical_fake
from src.experiments.approaches.multiagent_sequential import final_raw
from src.experiments.pipeline import PipelineResult, register
from src.generation.schema import project_input, validate_schedule

DEFAULTS = {"target_group_size": 30, "max_group_size": 45, "link": True}


@register("multiagent_hierarchical", fake=hierarchical_fake)
def multiagent_hierarchical(config):
    from src.agents.graphs.hierarchical import build_graph
    params = {**DEFAULTS, **config.get("params", {})}
    if params["target_group_size"] > params["max_group_size"]:
        raise ValueError("target_group_size must not exceed max_group_size")

    def run(project, ctx):
        visible = project_input(project)
        try:
            state = build_graph(ctx, params).invoke({"visible": visible}, config={"max_concurrency": 1})
        except IncompleteGeneration as stop:
            return PipelineResult(raw_response=final_raw(ctx), status=stop.status, error=str(stop))
        schedule = validate_schedule(state["schedule"], visible["project_id"])
        return PipelineResult(schedule=schedule, raw_response=final_raw(ctx), notes=state["notes"], violations=state["violations"])
    return run
