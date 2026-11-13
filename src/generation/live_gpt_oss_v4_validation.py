"""Explicit v4 validation lifecycle using the tested repair engine unchanged."""
import hashlib
from pathlib import Path
import time

from src.generation.baseline import read_json, write_json, run as prepare
from src.generation.live_gpt_oss import (MODEL_ID, MODEL_REVISION,
    REASONING_EFFORT, PROMPT_DATE, QUANTIZATION)
from src.generation.live_qwen import finish
from src.generation.gpt_oss_repair import RepairEngine, PROMPT_VERSION


def run(input_path, output_root, reference_path=None, max_new_tokens=4096, seed=42,
        *, engine=None, prompt_version=PROMPT_VERSION, max_seconds=600, raise_on_error=True,
        evaluation_split='train'):
    if prompt_version != PROMPT_VERSION:
        raise ValueError('Repair pilot requires its separate v4 estimation prompt')
    raw_input = read_json(input_path)
    if evaluation_split not in {'train','validation'}:
        raise ValueError('Test generation is not enabled')
    if raw_input.get("split") != evaluation_split or raw_input.get("access") != "model_input":
        raise ValueError("This entry point requires named inputs matching the explicitly allowed split")
    token_limit, time_limit = (65536,10800) if evaluation_split=='validation' else (8192,1800)
    if not 1 <= max_new_tokens <= token_limit or not 0 < max_seconds <= time_limit:
        raise ValueError("Invalid bounded development token/time cap")
    run_dir = prepare(input_path, output_root, model_label=MODEL_ID, prompt_version=prompt_version)
    manifest = read_json(run_dir / "run.json")
    manifest.update(mode="live_single_llm", status="loading", model_id=MODEL_ID,
        purpose="validation_v4_trial" if evaluation_split=="validation" else "training_project_repair_pilot",
        evaluation_split=evaluation_split, enable_thinking=None, reasoning_effort=REASONING_EFFORT, prompt_date=PROMPT_DATE,
        quantization=QUANTIZATION,
        generation={"max_new_tokens": max_new_tokens, "do_sample": True,
                    "temperature": 0.7, "top_p": 0.8, "top_k": 20,
                    "repetition_penalty": 1.0, "max_time": max_seconds}, seed=seed,
        sampling_note="New v4 estimation prompt, chunked prefill and suppressed endoftext. Separate pilot, not comparable as unchanged v3. Token cap includes reasoning and Harmony framing.")
    write_json(run_dir / "run.json", manifest)
    print(f"RUN_DIRECTORY={run_dir}", flush=True)
    started = time.perf_counter()
    engine = engine if engine is not None else RepairEngine()
    try:
        engine.load()
        if engine.metadata.get('model_revision') != MODEL_REVISION:
            raise ValueError('Engine revision differs from the pinned GptOss revision')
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
            if manifest.get('response_format_error'):
                raise ValueError(manifest['response_format_error'])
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
