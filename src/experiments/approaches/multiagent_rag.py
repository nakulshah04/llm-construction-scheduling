"""Config d: any multi-agent architecture (params.base = sequential | orchestrator | hierarchical) with per-agent retrieval."""
import json

from src.agents.evidence import EvidenceLLM
from src.agents.fakes import hierarchical_fake, role_of, sequential_fake
from src.experiments.pipeline import PIPELINES, Context, register
from src.retrieval.corpus import load_corpus

BASES = ("sequential", "orchestrator", "hierarchical")
_CORPUS = {}


def rag_fake(messages):
    return (hierarchical_fake if role_of(messages) in ("group", "link") else sequential_fake)(messages)


def corpus_for(data_root):
    if data_root not in _CORPUS:
        _CORPUS[data_root] = load_corpus(data_root)
    return _CORPUS[data_root]


@register("multiagent_rag", fake=rag_fake)
def multiagent_rag(config):
    params = config.get("params", {})
    base = params.get("base")
    if base not in BASES:
        raise ValueError(f"multiagent_rag needs params.base in {BASES}")
    spec = config.get("retrieval")
    if not spec:
        raise ValueError("multiagent_rag needs a 'retrieval' section")
    from src.experiments.pipeline import load_approaches
    load_approaches()
    base_run = PIPELINES[f"multiagent_{base}"](config)

    def run(project, ctx):
        evidence_llm = EvidenceLLM(ctx.llm, corpus_for(spec["data_root"]), spec, params.get("policy"))
        result = base_run(project, Context(evidence_llm, ctx.settings, ctx.seed, ctx.run_dir, ctx.config))
        result.evidence = evidence_llm.rows
        result.retrieved_ids = sorted({r["chunk_id"] for r in evidence_llm.rows})
        return result
    return run
