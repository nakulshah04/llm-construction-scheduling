"""Separate v4 pilot: chunked prefill, native stop control and explicit estimation.

Never modifies v3 prompts, engines or saved validation outputs. No tools/retrieval.
"""
import argparse
import gc
import time

from src.generation.baseline import PROMPTS, SYSTEM_PROMPT
from src.generation.live_gpt_oss import GptOssEngine, EOT, RETURN, CALL

PROMPT_VERSION = 'v4-estimates'
PREFILL_CHUNK_SIZE = 512
# A new prompt, deliberately not appended to the conflicting v2/v3 abstention rules.
PROMPTS[PROMPT_VERSION] = SYSTEM_PROMPT + """
Estimation policy for this experiment:
These are predictions for a research benchmark, not verified execution schedules.
Reference durations and dependencies are intentionally hidden. Use construction
knowledge, activity meanings, WBS and supplied project context to predict them.
For recognizable construction work, give your best approximate duration in
working days for the WHOLE listed work package. Missing exact quantities or crew
sizes increases uncertainty but does not by itself require duration_days:null.
Use a plausible typical scope only when the activity and project context support
it; do not present assumed quantities or crew sizes as supplied facts. Reserve
null for an activity whose meaning or scope is genuinely too unclear to estimate.
Do not default all tasks to the same duration or arbitrarily force non-null values.
Treat resource uncertainty separately: use resources:null if assignments are
unknown, especially with an empty resource pool. Do not invent resource quantities.
For every activity, consider immediate enabling work and work that it enables.
Infer direct, defensible construction dependencies even when durations or resource
assignments are unknown. Distinguish structural work from finishes, rough-in from
fixtures, and setup from handover. Preserve parallel branches and check direction.
Do not infer chronology from ID/list order or interpret name suffixes as quantities.
Do not force an edge count, relation-type distribution, or a connected graph.
Preserve every input activity ID and exact name. Include every activity once,
then the dependencies array. Check endpoints, duplicate relations and cycles.
No tools are available or needed. Finish the complete compact JSON object in the
final answer; do not emit code, commentary, markdown, ellipses or placeholders.
"""


class RepairEngine(GptOssEngine):
    def load(self):
        super().load()
        self.metadata.update(experiment='gpt-oss-v4-estimates-chunk512',
            prefill_chunk_size=PREFILL_CHUNK_SIZE,
            stop_policy='Suppress endoftext; require native final return; tool handoffs fail')
        self.metadata['generation_overrides'].update(
            prefill_chunk_size=PREFILL_CHUNK_SIZE, cache_implementation='dynamic',
            suppress_tokens=[EOT])

    def generate(self, *args):
        try:
            raw, usage = super().generate(*args)
            from src.generation.baseline import read_json
            ids = read_json(args[-1]/'generated_token_ids.json')
            usage['last_token_id'] = ids[-1] if ids else None
            usage['stop_reason'] = ({RETURN:'final_answer', CALL:'tool_handoff', EOT:'unexpected_endoftext'}
                                    .get(usage['last_token_id'], 'budget_or_other_stop'))
            return raw, usage
        finally:
            # Release unused allocator blocks between independent projects.
            # Live weights stay loaded; this does not fix a too-large live tensor.
            import torch
            gc.collect()
            torch.cuda.empty_cache()

    def memory_probe(self, input_tokens=12000):
        """Synthetic prefill only: one discarded token, no dataset/reference scoring."""
        import torch
        from src.generation.progress import heartbeat
        self.load()
        if input_tokens != 12000:
            raise ValueError('The frozen memory probe uses 12000 synthetic tokens')
        token = self.tokenizer.encode('activity', add_special_tokens=False)[0]
        ids = torch.full((1,input_tokens),token,device='cuda:0',dtype=torch.long)
        mask = torch.ones_like(ids)
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
        started=time.perf_counter()
        try:
            with heartbeat('12000-token synthetic memory check'),torch.inference_mode():
                result=self.model.generate(input_ids=ids,attention_mask=mask,max_new_tokens=1,
                    do_sample=False,**self.metadata['generation_overrides'])
            torch.cuda.synchronize()
            report=dict(status='passed',synthetic_input_tokens=input_tokens,
                discarded_output_tokens=result.shape[-1]-input_tokens,
                elapsed_seconds=time.perf_counter()-started,
                peak_gpu_memory_bytes=torch.cuda.max_memory_allocated(),
                peak_gpu_reserved_bytes=torch.cuda.max_memory_reserved(),
                prefill_chunk_size=PREFILL_CHUNK_SIZE,
                note='Memory feasibility only; no real-project quality or long-output guarantee.')
            del result
            return report
        finally:
            del ids,mask
            gc.collect()
            torch.cuda.empty_cache()


def cpu_chunk_check():
    """Exercise actual GPT-OSS attention/cache and generate on tiny random CPU weights."""
    import torch
    from transformers import GptOssConfig, GptOssForCausalLM
    torch.manual_seed(42)
    torch.set_num_threads(2)
    config=GptOssConfig(vocab_size=128,hidden_size=32,intermediate_size=32,
        num_hidden_layers=2,num_attention_heads=4,num_key_value_heads=2,head_dim=8,
        num_local_experts=2,num_experts_per_tok=1,sliding_window=8,
        max_position_embeddings=256,rope_parameters={'rope_type':'default','rope_theta':10000.0},
        eos_token_id=127,pad_token_id=127)
    config._attn_implementation='eager'
    config._experts_implementation='eager'
    model=GptOssForCausalLM(config)
    model.eval()
    ids=torch.randint(1,100,(1,97));mask=torch.ones_like(ids)
    kwargs=dict(input_ids=ids,attention_mask=mask,max_new_tokens=3,do_sample=False,
        use_cache=True,logits_to_keep=1,return_dict_in_generate=True,output_scores=True,
        suppress_tokens=[126],cache_implementation='dynamic')
    with torch.inference_mode():
        full=model.generate(**kwargs)
        chunked=model.generate(**kwargs,prefill_chunk_size=16)
    torch.testing.assert_close(full.sequences,chunked.sequences,rtol=0,atol=0)
    for a,b in zip(full.scores,chunked.scores):
        torch.testing.assert_close(a,b,atol=2e-5,rtol=2e-4)
    assert not (chunked.sequences[:,97:]==126).any()
    return dict(status='passed',torch=torch.__version__,device='cpu',
        checks=['full/chunked greedy outputs and logits agree across sliding-window boundary',
                'suppressed token excluded'],weights_downloaded=False)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--cpu-check',action='store_true')
    args=parser.parse_args()
    if not args.cpu_check:parser.error('Use --cpu-check or the repair smoke runner')
    print(cpu_chunk_check())
