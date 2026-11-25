"""Bounded gpt-oss-20b training smoke: BF16, low reasoning, strict Harmony final."""
import argparse
import hashlib
import importlib.metadata
from pathlib import Path
import time

from src.generation.baseline import read_json, write_json, run as prepare
from src.generation.live_qwen import finish

MODEL_ID = 'openai/gpt-oss-20b'
MODEL_REVISION = '6cee5e81ee83917806bbde320786a8fb61efebee'
REASONING_EFFORT = 'low'
PROMPT_DATE = '2026-11-13'
QUANTIZATION = 'Published MXFP4 checkpoint dequantized to bfloat16; no NF4 requantization'
START, END, MESSAGE, CHANNEL, RETURN, CALL, EOT = 200006, 200007, 200008, 200005, 200002, 200012, 199999
SPECIAL = {START, END, MESSAGE, CHANNEL, RETURN, CALL, EOT}


def render_prompt(tokenizer, messages):
    # The native template inserts today's date. Freeze only that expression so
    # resuming on another day cannot change the experimental prompt.
    expression='strftime_now("%Y-%m-%d")'
    if tokenizer.chat_template.count(expression)!=1:
        raise ValueError('Unexpected native template date expression')
    template=tokenizer.chat_template.replace(expression, '"'+PROMPT_DATE+'"')
    return tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True,
        reasoning_effort=REASONING_EFFORT, chat_template=template)


def check_template(tokenizer):
    rendered = render_prompt(tokenizer, [dict(role='system',content='Return JSON.'),dict(role='user',content='Check.')])
    if (f'Reasoning: {REASONING_EFFORT}' not in rendered or f'Current date: {PROMPT_DATE}' not in rendered
            or not rendered.endswith('<|start|>assistant')
            or '<|start|>developer<|message|># Instructions\n\nReturn JSON.' not in rendered):
        raise ValueError('Unexpected gpt-oss chat framing or date/reasoning setting')
    expected = {START:'<|start|>',END:'<|end|>',MESSAGE:'<|message|>',CHANNEL:'<|channel|>',
                RETURN:'<|return|>',CALL:'<|call|>',EOT:'<|endoftext|>'}
    for token,text in expected.items():
        if tokenizer.decode([token],skip_special_tokens=False) != text:
            raise ValueError('Pinned Harmony token mapping changed')
    return dict(model_id=MODEL_ID,model_revision=MODEL_REVISION,reasoning_effort=REASONING_EFFORT,
        prompt_date=PROMPT_DATE,template_sha256=hashlib.sha256(tokenizer.chat_template.encode()).hexdigest())


def extract_final(tokens, decode):
    """Parse a completion after the open assistant header, never repair its JSON.

Only zero or more analysis messages followed by exactly one completed final
message are accepted. Tool requests, other roles/channels and partial answers fail.
"""
    tokens=list(tokens)
    position=0
    reasoning_tokens=0
    first=True
    while position<len(tokens):
        if not first:
            if tokens[position] != START:
                raise ValueError('Harmony message must start with assistant header')
            position+=1
        try:
            separator=tokens.index(MESSAGE,position)
        except ValueError:
            raise ValueError('Incomplete Harmony header') from None
        header=tokens[position:separator]
        if any(t in SPECIAL-{CHANNEL} for t in header) or header.count(CHANNEL)!=1:
            raise ValueError('Malformed Harmony header')
        channel_at=header.index(CHANNEL)
        role=decode(header[:channel_at])
        if role != ('' if first else 'assistant'):
            raise ValueError('Unexpected Harmony role or tool recipient')
        channel=decode(header[channel_at+1:])
        body_start=separator+1
        ending=next((i for i in range(body_start,len(tokens)) if tokens[i] in SPECIAL),None)
        if ending is None:
            raise ValueError('Incomplete Harmony message')
        body=tokens[body_start:ending]
        stop=tokens[ending]
        if channel=='analysis' and stop==END:
            reasoning_tokens+=len(body)
            position=ending+1
            first=False
            continue
        if channel=='final' and stop==RETURN and ending==len(tokens)-1:
            return decode(body),dict(reasoning_tokens=reasoning_tokens,final_answer_tokens=len(body))
        raise ValueError('Expected completed final answer; no tools, extra messages, or repair allowed')
    raise ValueError('No final answer in Harmony output')


def check_access():
    from transformers import AutoTokenizer, AutoConfig
    config=AutoConfig.from_pretrained(MODEL_ID,revision=MODEL_REVISION)
    if config.model_type!='gpt_oss':
        raise ValueError('Unexpected model architecture')
    return check_template(AutoTokenizer.from_pretrained(MODEL_ID,revision=MODEL_REVISION))


class GptOssEngine:
    def __init__(self):
        self.model=None
        self.metadata={}

    def load(self):
        if self.model is not None:
            return
        import torch
        from transformers import AutoTokenizer, GptOssForCausalLM, Mxfp4Config
        from src.generation.progress import heartbeat
        if not torch.cuda.is_available() or torch.cuda.get_device_properties(0).total_memory < 75 * 1024**3:
            raise RuntimeError('Needs a CUDA GPU with at least 75 GiB memory (A100 80GB, H100, H200, ...)')
        if torch.cuda.get_device_properties(0).total_memory<75*1024**3 or torch.cuda.mem_get_info()[0]<60*1024**3:
            raise RuntimeError('Need A100 80GB with at least 60 GiB free; stop other model processes first')
        started=time.perf_counter()
        self.metadata=dict(model_id=MODEL_ID,model_revision=MODEL_REVISION,gpu=torch.cuda.get_device_name(0),
            quantization=QUANTIZATION,attention_implementation='eager',experts_implementation='eager',
            kernel_policy='native_pytorch_no_remote_kernels',reasoning_effort=REASONING_EFFORT,
            prompt_date=PROMPT_DATE,packages={n:importlib.metadata.version(n) for n in
                ('torch','transformers','accelerate','huggingface_hub','jinja2')},
            generation_overrides=dict(use_cache=True,logits_to_keep=1,eos_token_id=[RETURN,CALL,EOT],pad_token_id=EOT))
        print(f'Loading {MODEL_ID} at {MODEL_REVISION} in BF16 (dequantized MXFP4)',flush=True)
        with heartbeat('gpt-oss download/load'):
            self.tokenizer=AutoTokenizer.from_pretrained(MODEL_ID,revision=MODEL_REVISION)
            self.metadata.update(check_template(self.tokenizer))
            self.model=GptOssForCausalLM.from_pretrained(MODEL_ID,revision=MODEL_REVISION,
                dtype=torch.bfloat16,device_map={'':0},quantization_config=Mxfp4Config(dequantize=True),
                attn_implementation='eager',experts_implementation='eager',use_kernels=False)
            self.model.eval()
        torch.cuda.synchronize()
        self.metadata.update(shared_model_load_seconds=time.perf_counter()-started,
            loaded_gpu_memory_bytes=torch.cuda.memory_allocated(),free_gpu_memory_bytes=torch.cuda.mem_get_info()[0])
        if torch.cuda.mem_get_info()[0]<8*1024**3:
            raise RuntimeError('Less than 8 GiB GPU headroom after loading; stop before inference')

    def generate(self,messages,settings,seed,run_dir):
        import torch
        from transformers import set_seed
        from src.generation.progress import heartbeat
        set_seed(seed)
        prompt=render_prompt(self.tokenizer,messages)
        (run_dir/'rendered_prompt.txt').write_text(prompt,encoding='utf-8')
        inputs=self.tokenizer(prompt,return_tensors='pt',add_special_tokens=False).to('cuda:0')
        count=inputs['input_ids'].shape[-1]
        if count>12000 or count+settings['max_new_tokens']>self.model.config.max_position_embeddings:
            raise ValueError('Prompt exceeds input/context budget; no truncation performed')
        torch.cuda.reset_peak_memory_stats()
        torch.cuda.synchronize()
        started=time.perf_counter()
        with heartbeat('generation'),torch.inference_mode():
            output=self.model.generate(**inputs,**settings,**self.metadata['generation_overrides'])
        torch.cuda.synchronize()
        elapsed=time.perf_counter()-started
        tokens=output[0,count:].tolist()
        decode=lambda ids:self.tokenizer.decode(ids,skip_special_tokens=False,clean_up_tokenization_spaces=False)
        raw_harmony=decode(tokens)
        (run_dir/'raw_harmony.txt').write_text(raw_harmony,encoding='utf-8')
        write_json(run_dir/'generated_token_ids.json',tokens)
        usage=dict(input_tokens=count,output_tokens=len(tokens),generation_latency_seconds=elapsed,
            ended_with_eos=bool(tokens and tokens[-1]==RETURN),rendered_prompt_sha256=hashlib.sha256(prompt.encode()).hexdigest(),
            raw_harmony_sha256=hashlib.sha256(raw_harmony.encode()).hexdigest(),
            peak_gpu_memory_bytes=torch.cuda.max_memory_allocated(),peak_gpu_reserved_bytes=torch.cuda.max_memory_reserved(),
            free_gpu_memory_bytes=torch.cuda.mem_get_info()[0],reasoning_tokens=None,final_answer_tokens=None)
        try:
            final,counts=extract_final(tokens,decode)
            usage.update(counts)
        except ValueError as error:
            # Preserve usage and native output even on malformed/truncated responses.
            final=raw_harmony
            usage['response_format_error']=str(error)
        return final,usage


def run(input_path, output_root, reference_path=None, max_new_tokens=4096, seed=42,
        *, engine=None, prompt_version="v3", max_seconds=600, raise_on_error=True,
        evaluation_split='train'):
    raw_input = read_json(input_path)
    if evaluation_split != 'train':
        raise ValueError('GptOss smoke runner accepts training projects only; validation is not enabled yet')
    if raw_input.get("split") != evaluation_split or raw_input.get("access") != "model_input":
        raise ValueError("This entry point requires named training inputs")
    token_limit, time_limit = 8192, 1800
    if not 1 <= max_new_tokens <= token_limit or not 0 < max_seconds <= time_limit:
        raise ValueError("Invalid bounded development token/time cap")
    run_dir = prepare(input_path, output_root, model_label=MODEL_ID, prompt_version=prompt_version)
    manifest = read_json(run_dir / "run.json")
    manifest.update(mode="live_single_llm", status="loading", model_id=MODEL_ID,
        purpose="training_project_development",
        evaluation_split=evaluation_split, enable_thinking=None, reasoning_effort=REASONING_EFFORT, prompt_date=PROMPT_DATE,
        quantization=QUANTIZATION,
        generation={"max_new_tokens": max_new_tokens, "do_sample": True,
                    "temperature": 0.7, "top_p": 0.8, "top_k": 20,
                    "repetition_penalty": 1.0, "max_time": max_seconds}, seed=seed,
        sampling_note="Same v3 instructions and sampling as Qwen/Gemma; low reasoning and BF16 differ. Token cap includes reasoning and Harmony framing.")
    write_json(run_dir / "run.json", manifest)
    print(f"RUN_DIRECTORY={run_dir}", flush=True)
    started = time.perf_counter()
    engine = engine if engine is not None else GptOssEngine()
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


if __name__ == '__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--check-access',action='store_true')
    args=parser.parse_args()
    if not args.check_access:
        parser.error('Use --check-access or src.generation.gpt_oss_smoke')
    print(check_access())
