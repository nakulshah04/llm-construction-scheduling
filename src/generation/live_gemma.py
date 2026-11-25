"""Gemma 4 text-only single-LLM adapter; shared unchanged Qwen generation/evaluation.

Only the loader/chat template differ. No Qwen CUDA extensions are required.
This module is deliberately additive while the frozen Qwen trial is unfinished.
"""
import argparse
import hashlib
import importlib.metadata
from pathlib import Path
import time

from src.generation.baseline import read_json, write_json, run as prepare
from src.generation.live_qwen import QwenEngine, finish

MODEL_ID = 'google/gemma-4-31B-it'
MODEL_REVISION = '842da3794eaa0b77d5f08bae87a17459d91ff475'
NON_THINKING_SUFFIX = '<|turn>model\n<|channel>thought\n<channel|>'


def check_template(tokenizer):
    """Fail before weights if the pinned template changes non-thinking framing."""
    messages = [dict(role='system', content='Return JSON.'),
                dict(role='user', content='{"project_id":"check"}')]
    rendered = tokenizer.apply_chat_template(messages, tokenize=False,
        add_generation_prompt=True, enable_thinking=False)
    if '<|think|>' in rendered or not rendered.endswith(NON_THINKING_SUFFIX):
        raise ValueError('Gemma non-thinking template did not produce the expected empty thought prefix')
    return dict(model_id=MODEL_ID, model_revision=MODEL_REVISION,
        template_sha256=hashlib.sha256(tokenizer.chat_template.encode()).hexdigest(),
        non_thinking_prefix_verified=True)


def check_access():
    """Public metadata/tokenizer check only: does not import torch or load weights."""
    from transformers import AutoTokenizer, AutoConfig
    config = AutoConfig.from_pretrained(MODEL_ID, revision=MODEL_REVISION)
    if config.model_type != 'gemma4':
        raise ValueError('Unexpected model architecture')
    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID, revision=MODEL_REVISION)
    return check_template(tokenizer)


class GemmaEngine(QwenEngine):
    # Inherit only the shared text generation procedure: seeding, input/context
    # limits, cache lifetime, EOS checks, timing, and token/memory accounting.
    # The Gemma template inserts the empty thought block in the prompt itself;
    # no reasoning text or JSON is stripped/repaired from the response.
    def load(self):
        if self.model is not None:
            return
        import torch
        from transformers import AutoTokenizer, Gemma4ForConditionalGeneration, BitsAndBytesConfig
        from src.generation.progress import heartbeat
        if not torch.cuda.is_available() or torch.cuda.get_device_properties(0).total_memory < 75 * 1024**3:
            raise RuntimeError('Needs a CUDA GPU with at least 75 GiB memory (A100 80GB, H100, H200, ...)')
        memory = torch.cuda.get_device_properties(0).total_memory
        if memory < 75 * 1024**3:
            raise RuntimeError('This Gemma smoke configuration requires the A100 80GB runtime')
        started = time.perf_counter()
        self.metadata = dict(gpu=torch.cuda.get_device_name(0), gpu_memory_bytes=memory,
            model_revision=MODEL_REVISION, model_class='Gemma4ForConditionalGeneration',
            attention_implementation='sdpa', kernel_policy='pytorch_sdpa_no_custom_build',
            packages={name: importlib.metadata.version(name) for name in
                      ('torch','transformers','accelerate','bitsandbytes','huggingface_hub')})
        print(f'Loading {MODEL_ID} at {MODEL_REVISION}', flush=True)
        with heartbeat('Gemma download/load'):
            self.tokenizer = AutoTokenizer.from_pretrained(MODEL_ID, revision=MODEL_REVISION)
            self.metadata.update(check_template(self.tokenizer))
            quantization = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type='nf4',
                bnb_4bit_use_double_quant=True, bnb_4bit_compute_dtype=torch.bfloat16)
            self.model = Gemma4ForConditionalGeneration.from_pretrained(
                MODEL_ID, revision=MODEL_REVISION, device_map={'':0}, dtype=torch.bfloat16,
                quantization_config=quantization, attn_implementation='sdpa')
            self.model.eval()
        self.metadata['shared_model_load_seconds'] = time.perf_counter()-started


def run(input_path, output_root, reference_path=None, max_new_tokens=4096, seed=42,
        *, engine=None, prompt_version="v3", max_seconds=600, raise_on_error=True,
        evaluation_split='train'):
    raw_input = read_json(input_path)
    if evaluation_split != 'train':
        raise ValueError('Gemma smoke runner accepts training projects only; validation is not enabled yet')
    if raw_input.get("split") != evaluation_split or raw_input.get("access") != "model_input":
        raise ValueError("This entry point requires named training inputs")
    token_limit, time_limit = 8192, 1800
    if not 1 <= max_new_tokens <= token_limit or not 0 < max_seconds <= time_limit:
        raise ValueError("Invalid bounded development token/time cap")
    run_dir = prepare(input_path, output_root, model_label=MODEL_ID, prompt_version=prompt_version)
    manifest = read_json(run_dir / "run.json")
    manifest.update(mode="live_single_llm", status="loading", model_id=MODEL_ID,
        purpose="training_project_development",
        evaluation_split=evaluation_split, enable_thinking=False,
        quantization="bitsandbytes NF4 4bit double-quant, bfloat16 compute",
        generation={"max_new_tokens": max_new_tokens, "do_sample": True,
                    "temperature": 0.7, "top_p": 0.8, "top_k": 20,
                    "repetition_penalty": 1.0, "max_time": max_seconds}, seed=seed,
        sampling_note="Matched to Qwen v3 for the controlled comparison; not Google recommended sampling (1.0/0.95/64).")
    write_json(run_dir / "run.json", manifest)
    print(f"RUN_DIRECTORY={run_dir}", flush=True)
    started = time.perf_counter()
    engine = engine if engine is not None else GemmaEngine()
    try:
        engine.load()
        if engine.metadata.get('model_revision') != MODEL_REVISION:
            raise ValueError('Engine revision differs from the pinned Gemma revision')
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


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--check-access', action='store_true')
    args = parser.parse_args()
    if not args.check_access:
        parser.error('Use --check-access or src.generation.gemma_smoke for bounded inference')
    print(check_access())
