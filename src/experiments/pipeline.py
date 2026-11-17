"""Pipeline registry. A pipeline maps a project record to a schedule using an LLM.

Each approach (single, rag, multi-agent variants, validation) registers a factory
`factory(config) -> run(project, ctx) -> PipelineResult`. The shared runner handles
data loading, scoring, artifacts and resume, so approaches only implement generation.
"""
from dataclasses import dataclass, field

from src.generation.baseline import prepare_messages
from src.generation.live_qwen import parse_response
from src.generation.schema import project_input, validate_schedule

PIPELINES = {}
FAKE_RESPONDERS = {}


@dataclass
class Context:
    llm: object            # RecordingLLM
    settings: dict         # generation settings (max_new_tokens, temperature, ...)
    seed: int
    run_dir: object        # per-project directory
    config: dict


@dataclass
class PipelineResult:
    schedule: dict = None
    raw_response: str = None
    status: str = "completed"
    error: str = None
    evidence: list = field(default_factory=list)      # [{activity_id/edge, passage_ids}] side-channel
    retrieved_ids: list = field(default_factory=list)
    violations: list = field(default_factory=list)
    repair_rounds: int = 0
    notes: list = field(default_factory=list)         # merge/normalization actions taken (never silent)


def register(approach, fake=None):
    def wrap(factory):
        PIPELINES[approach] = factory
        if fake is not None:
            FAKE_RESPONDERS[approach] = fake
        return factory
    return wrap


def load_approaches():
    """Import every module in src/experiments/approaches so each registers itself (no central list to merge)."""
    import importlib
    import pkgutil
    from src.experiments import approaches
    for module in pkgutil.iter_modules(approaches.__path__):
        importlib.import_module(f"{approaches.__name__}.{module.name}")


def build_pipeline(config):
    load_approaches()
    try:
        return PIPELINES[config["approach"]](config)
    except KeyError:
        raise ValueError(f"Unknown approach {config['approach']!r}; registered: {sorted(PIPELINES)}") from None


def incomplete_status(usage, settings):
    """Mirror live_qwen.run: generation that did not reach EOS is never parsed or scored."""
    if usage.get("ended_with_eos", True):
        return None
    if (usage.get("output_tokens") or 0) >= settings["max_new_tokens"]:
        return "token_limit"
    if (usage.get("generation_latency_seconds") or 0) >= settings.get("max_time", float("inf")):
        return "timed_out"
    return "incomplete_generation"


def parse_schedule(raw, project_id):
    return validate_schedule(parse_response(raw), project_id)


def chain_fake(messages):
    """Valid canned schedule for offline smoke runs: activities chained FS, durations 1."""
    import json
    visible = json.loads(messages[-1]["content"])
    acts = [{"id": a["id"], "name": a["name"], "duration_days": 1.0, "resources": None}
            for a in visible["activities"]]
    deps = [{"predecessor": a["id"], "successor": b["id"], "type": "FS", "lag_days": 0.0}
            for a, b in zip(acts, acts[1:])]
    return json.dumps({"project_id": visible["project_id"], "activities": acts, "dependencies": deps})


@register("single", fake=chain_fake)
def single(config):
    def run(project, ctx):
        project_id = project_input(project)["project_id"]
        messages = prepare_messages(project, config["prompt_version"])
        raw, usage = ctx.llm.generate(messages, ctx.settings, ctx.seed, role="single")
        status = incomplete_status(usage, ctx.settings)
        if status:
            return PipelineResult(raw_response=raw, status=status,
                                  error="Generation stopped before EOS; raw output preserved, no repair or scoring attempted.")
        return PipelineResult(schedule=parse_schedule(raw, project_id), raw_response=raw)
    return run
