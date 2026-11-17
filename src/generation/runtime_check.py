"""Exercise Qwen's optimized CUDA paths before downloading model weights."""
import argparse
import importlib.metadata
import json
import logging
from pathlib import Path


def check_runtime():
    import torch
    from causal_conv1d import causal_conv1d_fn, causal_conv1d_update
    from fla.ops.gated_delta_rule import chunk_gated_delta_rule, fused_recurrent_gated_delta_rule
    from transformers.models.qwen3_5 import modeling_qwen3_5 as qwen
    from src.generation.progress import heartbeat
    if not torch.cuda.is_available() or not any(g in torch.cuda.get_device_name(0) for g in ('A100','H100')):
        raise RuntimeError('An A100 runtime is required')
    for function in (causal_conv1d_fn, causal_conv1d_update, chunk_gated_delta_rule, fused_recurrent_gated_delta_rule):
        if not callable(function):
            raise RuntimeError('An optimized kernel is missing')
    warnings = []
    class Capture(logging.Handler):
        def emit(self, record):
            if 'falling back to its reference PyTorch' in record.getMessage():
                warnings.append(record.getMessage())
    handler = Capture()
    logger = logging.getLogger('transformers')
    logger.addHandler(handler)
    try:
        with heartbeat('optimized kernel checks/JIT warmup'), torch.inference_mode():
            x = torch.randn(1, 8, 16, device='cuda', dtype=torch.bfloat16)
            weight = torch.randn(8, 4, device='cuda', dtype=torch.bfloat16)
            conv = qwen.causal_conv1d_fn(x, weight, None, activation='silu')
            expected = torch.nn.functional.silu(torch.nn.functional.conv1d(
                x, weight.unsqueeze(1), padding=3, groups=8)[..., :16])
            torch.testing.assert_close(conv, expected, rtol=0.05, atol=0.05)
            state = torch.zeros(1, 8, 4, device='cuda', dtype=torch.bfloat16)
            update = qwen.causal_conv1d_update(x[..., :1].contiguous(), state, weight, None, activation='silu')
            query = torch.randn(1, 16, 2, 128, device='cuda', dtype=torch.bfloat16)
            key = torch.randn_like(query)
            value = torch.randn_like(query)
            g = torch.full((1, 16, 2), -0.1, device='cuda', dtype=torch.float32)
            beta = torch.full_like(g, 0.5)
            chunk, final_state = qwen.torch_chunk_gated_delta_rule(query, key, value, g, beta,
                output_final_state=True, use_qk_l2norm_in_kernel=True)
            recurrent, _ = qwen.torch_recurrent_gated_delta_rule(query[:, :1], key[:, :1],
                value[:, :1], g[:, :1], beta[:, :1], initial_state=final_state,
                output_final_state=True, use_qk_l2norm_in_kernel=True)
            torch.cuda.synchronize()
            for output in (conv, update, chunk, recurrent):
                if not torch.isfinite(output).all().item():
                    raise RuntimeError('Kernel check returned nonfinite values')
    finally:
        logger.removeHandler(handler)
    if warnings:
        raise RuntimeError('Optimized dispatch failed: ' + '; '.join(warnings))
    result = {'status':'passed', 'gpu':torch.cuda.get_device_name(0),
        'cuda':torch.version.cuda, 'tested':['causal_conv1d_fn','causal_conv1d_update',
            'chunk_gated_delta_rule','fused_recurrent_gated_delta_rule'],
        'packages':{name:importlib.metadata.version(name) for name in ('torch','triton',
            'transformers','huggingface_hub','flash-linear-attention','fla-core','causal-conv1d')}}
    print('Optimized GPU checks passed.', flush=True)
    return result


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--report', type=Path, required=True)
    args = parser.parse_args()
    try:
        result = check_runtime()
    except BaseException as error:
        args.report.parent.mkdir(parents=True, exist_ok=True)
        args.report.write_text(json.dumps({'status':'failed','error':f'{type(error).__name__}: {error}'},indent=2))
        raise
    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.report.write_text(json.dumps(result, indent=2)+'\n')
