"""Config c (orchestrator-worker): specialists draft, a programmatic orchestrator requests targeted revisions."""
from src.agents.base import IncompleteGeneration
from src.agents.fakes import sequential_fake
from src.experiments.approaches.multiagent_sequential import final_raw
from src.experiments.pipeline import PipelineResult, register
from src.generation.schema import project_input, validate_schedule

DEFAULTS = {"max_rounds": 2, "isolated_threshold": 0.5, "min_activities_for_graph_check": 3}


@register("multiagent_orchestrator", fake=sequential_fake)
def multiagent_orchestrator(config):
    from src.agents.graphs.orchestrator import build_graph
    params = {**DEFAULTS, **config.get("params", {})}

    def run(project, ctx):
        visible = project_input(project)
        rounds = {"round": 0}
        try:
            state = build_graph(ctx, params).invoke({"visible": visible, "outputs": {}, "raws": {}, "errors": {}, "round": 0, "history": []})
        except IncompleteGeneration as stop:
            return PipelineResult(raw_response=final_raw(ctx), status=stop.status, error=str(stop))
        schedule = validate_schedule(state["schedule"], visible["project_id"])
        soft = [i["message"] for v in state["issues"].values() for i in v]
        result = PipelineResult(schedule=schedule, raw_response=final_raw(ctx), notes=state.get("notes", []),
                                violations=soft, repair_rounds=state["round"])
        return result
    return run
