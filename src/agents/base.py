"""Building blocks for multi-agent pipelines: one agent = one role-specific LLM call returning parsed JSON."""
import json
from dataclasses import dataclass

from src.experiments.pipeline import incomplete_status
from src.generation.live_qwen import parse_response


class IncompleteGeneration(Exception):
    """An agent's generation did not reach EOS; the pipeline reports the status and stops."""

    def __init__(self, status, raw, role):
        super().__init__(f"{role}: generation stopped before EOS ({status})")
        self.status, self.raw, self.role = status, raw, role


@dataclass(frozen=True)
class AgentSpec:
    role: str
    system_prompt: str
    parse: callable          # parse(payload_dict, context) -> validated payload (raise ValueError on bad shape)


def user_message(**sections):
    """Stable JSON user message; each section is a labelled input (project, dependencies, feedback, ...)."""
    return json.dumps(sections, ensure_ascii=False, sort_keys=True)


def call_agent(ctx, spec, user, context=None):
    messages = [{"role": "system", "content": spec.system_prompt}, {"role": "user", "content": user}]
    raw, usage = ctx.llm.generate(messages, ctx.settings, ctx.seed, role=spec.role)
    status = incomplete_status(usage, ctx.settings)
    if status:
        raise IncompleteGeneration(status, raw, spec.role)
    try:
        return spec.parse(parse_response(raw), context), raw
    except ValueError as error:      # JSONDecodeError is a ValueError
        raise ValueError(f"{spec.role} agent: {type(error).__name__}: {error}") from error


def call_agent_lenient(ctx, spec, user, context=None, role=None):
    """Like call_agent, but an unparseable/invalid answer is returned as (None, raw, error) so an
    orchestrator can request a targeted revision instead of failing the project."""
    messages = [{"role": "system", "content": spec.system_prompt}, {"role": "user", "content": user}]
    raw, usage = ctx.llm.generate(messages, ctx.settings, ctx.seed, role=role or spec.role)
    status = incomplete_status(usage, ctx.settings)
    if status:
        raise IncompleteGeneration(status, raw, spec.role)
    try:
        return spec.parse(parse_response(raw), context), raw, None
    except ValueError as error:
        return None, raw, f"{type(error).__name__}: {error}"
