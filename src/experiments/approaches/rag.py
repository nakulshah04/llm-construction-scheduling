"""Config b: single LLM call with retrieved evidence (BM25 manuals/history and/or few-shot similar train schedules)."""
from src.experiments.pipeline import PipelineResult, chain_fake, incomplete_status, parse_schedule, register
from src.experiments.prompts import rag_messages
from src.generation.schema import project_input
from src.retrieval.corpus import load_corpus
from src.retrieval.retriever import build_retriever

_CACHE = {}


def get_retriever(config):
    spec = config["retrieval"]
    if not spec:
        raise ValueError("The rag approach needs a 'retrieval' section in its config")
    key = (spec["data_root"], repr(sorted(spec.items())))
    if key not in _CACHE:
        _CACHE[key] = build_retriever(spec, load_corpus(spec["data_root"]))
    return _CACHE[key]


def evidence_rows(hits):
    return [{"chunk_id": h.passage.chunk_id, "kind": h.passage.kind, "project_id": h.passage.project_id,
             "score": round(h.score, 4), "why": h.why} for h in hits]


@register("rag", fake=chain_fake)
def rag(config):
    def run(project, ctx):
        visible = project_input(project)
        retriever = get_retriever(config)
        hits = retriever.retrieve(visible)
        messages, used = rag_messages(project, config["prompt_version"], hits,
                                      config["retrieval"].get("max_evidence_chars", 15000))
        raw, usage = ctx.llm.generate(messages, ctx.settings, ctx.seed, role="rag")
        result = PipelineResult(raw_response=raw, evidence=evidence_rows(used),
                                retrieved_ids=[h.passage.chunk_id for h in used])
        status = incomplete_status(usage, ctx.settings)
        if status:
            result.status, result.error = status, "Generation stopped before EOS; raw output preserved, no repair or scoring attempted."
            return result
        result.schedule = parse_schedule(raw, visible["project_id"], result.notes)
        return result
    return run
