"""One bounded Qwen generation on Colab; references are opened only afterwards."""
import argparse
import hashlib
import importlib.metadata
import json
from pathlib import Path
import time

from src.generation.baseline import read_json, write_json, run as prepare
from src.generation.schema import validate_schedule
from src.generation.ghent import reference_record, normalize_record
from src.evaluation.metrics import evaluate, graph_checks
from src.evaluation.diagnostics import diagnose

MODEL_ID = "Qwen/Qwen3.8-27B"


def parse_response(raw):
    """Accept strict JSON or a single enclosing JSON fence; never repair content."""
    text = raw.strip()
    if text.startswith("```json\n") and text.endswith("\n```"):
        text = text[len("```json\n"):-len("\n```")]
    return json.loads(text)


def finish(run_dir, raw, reference_path=None):
    """Persist raw output before validation; keep references outside generation."""
    run_dir = Path(run_dir)
    (run_dir / "raw_response.txt").write_text(raw, encoding="utf-8")
    visible = read_json(run_dir / "input.json")
    schedule = validate_schedule(parse_response(raw), visible["project_id"])
    write_json(run_dir / "schedule.json", schedule)
    expected = {a["id"]: a["name"] for a in visible["activities"]}
    actual = {a["id"]: a["name"] for a in schedule["activities"]}
    metrics = {"graph_checks": graph_checks(schedule), "input_activity_coverage": {
        "missing_ids": sorted(expected.keys()-actual.keys()),
        "extra_ids": sorted(actual.keys()-expected.keys()),
        "renamed_ids": sorted(k for k in expected.keys() & actual.keys() if expected[k] != actual[k])}}
    provenance = {}
    scoring_reference = None
    if reference_path is not None:
        reference_bytes = Path(reference_path).read_bytes()
        reference = json.loads(reference_bytes.decode("utf-8-sig"))
        provenance["reference_sha256"] = hashlib.sha256(reference_bytes).hexdigest()
        provenance["reference_normalizations"] = normalize_record(reference)[1]
        scoring_reference = reference_record(reference)
        metrics["reference_evaluation"] = evaluate(schedule, scoring_reference)
    write_json(run_dir / "metrics.json", metrics)
    write_json(run_dir / "diagnostics.json", diagnose(schedule, visible, scoring_reference))
    return provenance


MODEL_REVISION = "37561816e66b5b9153b1b64c10968c18c1e6f4a0"


class QwenEngine:
    """Load once, generate independent requests with a fresh seed/cache each time."""
    def __init__(self, require_optimized=False):
        self.model = None
        self.metadata = {}
        self.require_optimized = require_optimized

    def load(self):
        if self.model is not None:
            return
        from src.generation.progress import heartbeat
        import torch
        from transformers import AutoTokenizer, Qwen3_5ForConditionalGeneration, BitsAndBytesConfig
        if not torch.cuda.is_available() or torch.cuda.get_device_properties(0).total_memory < 75 * 1024**3:
            raise RuntimeError("Needs a CUDA GPU with at least 75 GiB memory (A100 80GB, H100, H200, ...)")
        started = time.perf_counter()
        self.metadata = {"gpu": torch.cuda.get_device_name(0),
            "gpu_memory_bytes": torch.cuda.get_device_properties(0).total_memory,
            "model_revision": MODEL_REVISION,
            "packages": {name: importlib.metadata.version(name) for name in
                ("torch", "transformers", "accelerate", "bitsandbytes", "huggingface_hub")}}
        if self.require_optimized:
            from src.generation.runtime_check import check_runtime
            self.metadata['optimized_kernel_check'] = check_runtime()
        self.metadata['kernel_policy'] = 'optimized_required' if self.require_optimized else 'fallback_allowed'
        print(f"Loading {MODEL_ID} at {MODEL_REVISION} onto {self.metadata['gpu']}", flush=True)
        with heartbeat("model download/load"):
            self.tokenizer = AutoTokenizer.from_pretrained(MODEL_ID, revision=MODEL_REVISION)
            quantization = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4",
                                             bnb_4bit_use_double_quant=True,
                                             bnb_4bit_compute_dtype=torch.bfloat16)
            self.model = Qwen3_5ForConditionalGeneration.from_pretrained(
                MODEL_ID, revision=MODEL_REVISION, device_map={"": 0}, dtype=torch.bfloat16,
                quantization_config=quantization, attn_implementation="sdpa")
            self.model.eval()
        self.metadata["shared_model_load_seconds"] = time.perf_counter()-started

    def generate(self, messages, settings, seed, run_dir):
        import torch
        import transformers
        from src.generation.progress import heartbeat
        transformers.set_seed(seed)
        prompt = self.tokenizer.apply_chat_template(messages, tokenize=False,
            add_generation_prompt=True, enable_thinking=False)
        (run_dir / "rendered_prompt.txt").write_text(prompt, encoding="utf-8")
        inputs = self.tokenizer(prompt, return_tensors="pt", add_special_tokens=False).to("cuda:0")
        input_tokens = inputs["input_ids"].shape[-1]
        if input_tokens > 12000:
            raise ValueError("Input exceeds the 12000-token run limit; no truncation performed")
        text_config = getattr(self.model.config, 'text_config', self.model.config)
        context_limit = getattr(text_config, 'max_position_embeddings', None)
        if context_limit and input_tokens + settings['max_new_tokens'] > context_limit:
            raise ValueError('Input plus output allowance exceeds the model context limit')
        torch.cuda.reset_peak_memory_stats()
        torch.cuda.synchronize()
        started = time.perf_counter()
        with heartbeat("generation"), torch.inference_mode():
            output = self.model.generate(**inputs, **settings)
        torch.cuda.synchronize()
        elapsed = time.perf_counter()-started
        generated = output[0, input_tokens:]
        eos = self.model.generation_config.eos_token_id
        eos = eos if isinstance(eos, list) else [eos]
        raw = self.tokenizer.decode(generated, skip_special_tokens=True)
        return raw, {"input_tokens": input_tokens, "output_tokens": len(generated),
            "generation_latency_seconds": elapsed,
            "ended_with_eos": bool(len(generated) and generated[-1].item() in eos),
            "rendered_prompt_sha256": hashlib.sha256(prompt.encode()).hexdigest(),
            "peak_gpu_memory_bytes": torch.cuda.max_memory_allocated()}


def run(input_path, output_root, reference_path=None, max_new_tokens=4096, seed=42,
        *, engine=None, prompt_version="v1", max_seconds=600, raise_on_error=True,
        evaluation_split='train'):
    raw_input = read_json(input_path)
    if evaluation_split not in {'train', 'validation'}:
        raise ValueError('Test generation is not enabled by this runner')
    if raw_input.get("split") != evaluation_split or raw_input.get("access") != "model_input":
        raise ValueError("This entry point requires named training inputs, or explicit validation inputs")
    token_limit, time_limit = (65536, 10800) if evaluation_split == 'validation' else (8192, 1800)
    if not 1 <= max_new_tokens <= token_limit or not 0 < max_seconds <= time_limit:
        raise ValueError("Invalid bounded development token/time cap")
    run_dir = prepare(input_path, output_root, model_label=MODEL_ID, prompt_version=prompt_version)
    manifest = read_json(run_dir / "run.json")
    manifest.update(mode="live_single_llm", status="loading", model_id=MODEL_ID,
        purpose="training_project_development" if evaluation_split=='train' else 'validation_trial',
        evaluation_split=evaluation_split, enable_thinking=False,
        quantization="bitsandbytes NF4 4bit double-quant, bfloat16 compute",
        generation={"max_new_tokens": max_new_tokens, "do_sample": True,
                    "temperature": 0.7, "top_p": 0.8, "top_k": 20,
                    "repetition_penalty": 1.0, "max_time": max_seconds}, seed=seed,
        sampling_note="No presence penalty; Transformers generation settings recorded explicitly.")
    write_json(run_dir / "run.json", manifest)
    print(f"RUN_DIRECTORY={run_dir}", flush=True)
    started = time.perf_counter()
    engine = engine if engine is not None else QwenEngine()
    try:
        engine.load()
        manifest.update(engine.metadata)
        manifest.update(status="generating", llm_calls_this_run=1)
        write_json(run_dir / "run.json", manifest)
        print(f"Generating {manifest['project_id']} with prompt {prompt_version}...", flush=True)
        raw, usage = engine.generate(read_json(run_dir / "messages.json"),
                                    manifest["generation"], seed, run_dir)
        manifest.update(usage)
        manifest["response_sha256"] = hashlib.sha256(raw.encode()).hexdigest()
        # Save generation evidence even if schema validation fails afterwards.
        (run_dir / "raw_response.txt").write_text(raw, encoding="utf-8")
        write_json(run_dir / "run.json", manifest)
        if not manifest['ended_with_eos']:
            manifest['status'] = ('token_limit' if manifest['output_tokens'] >= max_new_tokens
                                  else 'timed_out' if manifest['generation_latency_seconds'] >= max_seconds
                                  else 'incomplete_generation')
            manifest['error'] = 'Generation stopped before EOS; raw output preserved, no repair or scoring attempted.'
        else:
            manifest.update(finish(run_dir, raw, reference_path))
            manifest['status'] = 'completed'
    except BaseException as error:
        manifest.update(status="failed", error=f"{type(error).__name__}: {error}")
        if raise_on_error or not isinstance(error, (ValueError, TypeError, KeyError)):
            raise
    finally:
        manifest["total_elapsed_seconds"] = time.perf_counter()-started
        write_json(run_dir / "run.json", manifest)
        print(f"Run status: {manifest['status']}; artifacts: {run_dir}", flush=True)
    return run_dir


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", required=True, type=Path)
    parser.add_argument("--reference", type=Path)
    parser.add_argument("--output-dir", required=True, type=Path)
    parser.add_argument("--max-new-tokens", type=int, default=4096)
    parser.add_argument("--prompt-version", choices=("v1", "v2", "v3"), default="v1")
    args = parser.parse_args()
    run(args.input, args.output_dir, args.reference, args.max_new_tokens, prompt_version=args.prompt_version)
