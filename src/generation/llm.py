"""Model-agnostic LLM interface shared by every experiment configuration.

All pipelines (single, RAG, multi-agent, validation) call an `LLM`:
    generate(messages, settings, seed, run_dir) -> (raw_text, usage)
which is exactly the contract of the local engines (`QwenEngine`, `GemmaEngine`,
`GptOssEngine`). `FakeLLM` lets every pipeline be tested offline with no GPU.
`RecordingLLM` wraps any LLM and keeps a per-call log (messages, raw output,
tokens, latency) so multi-call configurations report llm_calls and cost.
"""
import json
import time
from pathlib import Path

USAGE_KEYS = ("input_tokens", "output_tokens", "generation_latency_seconds")


def estimate_tokens(text):
    return max(1, len(text) // 4)


class FakeLLM:
    """Deterministic stand-in. `responder` is a callable(messages)->str, or a list of
    strings returned in order (the last one repeats once the list is exhausted)."""
    metadata = {"model_id": "fake-llm", "gpu": None}

    def __init__(self, responder):
        self.responder = responder
        self.queue = list(responder) if isinstance(responder, (list, tuple)) else None
        self.calls = []

    def load(self):
        return None

    def generate(self, messages, settings, seed, run_dir=None):
        if self.queue is not None:
            text = self.queue.pop(0) if len(self.queue) > 1 else self.queue[0]
        else:
            text = self.responder(messages)
        self.calls.append(messages)
        prompt = "".join(m["content"] for m in messages)
        return text, {"input_tokens": estimate_tokens(prompt), "output_tokens": estimate_tokens(text),
                      "generation_latency_seconds": 0.0, "ended_with_eos": True}


class EngineLLM:
    """Adapter over a local transformers engine; each call gets its own scratch directory
    because engines write rendered_prompt.txt into run_dir."""

    def __init__(self, engine):
        self.engine = engine

    @property
    def metadata(self):
        return self.engine.metadata

    def load(self):
        self.engine.load()

    def generate(self, messages, settings, seed, run_dir):
        Path(run_dir).mkdir(parents=True, exist_ok=True)
        return self.engine.generate(messages, settings, seed, Path(run_dir))


def make_engine(name):
    """Lazy imports: torch/transformers are only needed when a real model is requested."""
    if name == "qwen":
        import os
        from src.generation.live_qwen import QwenEngine
        # Colab runs required the optimized kernels (causal_conv1d, flash-linear-attention). They cannot be built
        # on PACE (torch cu13 vs cuda 12 toolchains), so QWEN_ALLOW_FALLBACK=1 opts into the slower torch path;
        # the engine records kernel_policy='fallback_allowed' in trial.json.
        return EngineLLM(QwenEngine(require_optimized=os.environ.get("QWEN_ALLOW_FALLBACK") != "1"))
    if name == "gemma":
        from src.generation.live_gemma import GemmaEngine
        return EngineLLM(GemmaEngine())
    if name == "gpt-oss":
        from src.generation.live_gpt_oss import GptOssEngine
        return EngineLLM(GptOssEngine())
    raise ValueError(f"Unknown model {name!r}; choose qwen, gemma, gpt-oss or fake")


class RecordingLLM:
    """Wrap an LLM; log every call under <run_dir>/calls/NNN.json and expose totals."""

    def __init__(self, inner, run_dir):
        self.inner = inner
        self.run_dir = Path(run_dir)
        self.records = []
        self.last_raw = None

    def generate(self, messages, settings, seed, role="single"):
        index = len(self.records) + 1
        call_dir = self.run_dir / "calls" / f"{index:03d}"
        call_dir.mkdir(parents=True, exist_ok=True)
        started = time.perf_counter()
        raw, usage = self.inner.generate(messages, settings, seed, call_dir)
        usage = dict(usage)
        usage.setdefault("generation_latency_seconds", time.perf_counter() - started)
        self.last_raw = raw
        record = {"index": index, "role": role, "messages": messages, "raw_response": raw, "usage": usage}
        self.records.append(record)
        (call_dir / "call.json").write_text(json.dumps(record, indent=1, ensure_ascii=False), encoding="utf-8")
        return raw, usage

    def totals(self):
        usages = [r["usage"] for r in self.records]
        return {"llm_calls": len(usages),
                "input_tokens": sum(u.get("input_tokens") or 0 for u in usages),
                "output_tokens": sum(u.get("output_tokens") or 0 for u in usages),
                "generation_latency_seconds": sum(u.get("generation_latency_seconds") or 0 for u in usages),
                "ended_with_eos": all(u.get("ended_with_eos", True) for u in usages)}
