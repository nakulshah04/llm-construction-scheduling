# GPT-OSS repair pilot (v4 estimates, chunked prefill)

Open `colab_gpt_oss_repair.ipynb`, connect an A100 **80GB**, and Run All.
The ZIP is already in the same Drive project folder. Do not use the old validation
notebook for this pilot. No Hugging Face token is needed for this public model.

This is a separate, two-training-project experiment, not another full validation
run. The original 23-project trial has been reconciled: 20 completed, 1 interrupted,
1 incomplete answer and 1 out-of-memory failure; no projects remain pending.
Its raw responses, prompts, settings and scores are preserved.

## Changes

1. Process the prompt in chunks of 512 tokens, keeping the full prompt and its
   attention cache. This reduces eager-attention prefill's large temporary tensors.
   Same pinned model, BF16 weights, low reasoning, seed and sampling. No new kernels.
2. Suppress native end-of-text token 199999, which appeared halfway through the
   failed JSON. Native final-return is still required; tool handoffs are rejected.
   No partial-answer salvage, JSON repair, or automatic model retry.
3. New `v4-estimates` prompt separates unknown resource assignments from duration
   predictions and asks for approximate whole-work-package estimates when activity
   meaning/context support them. Null remains allowed for genuinely unclear tasks.
   This changes the estimation policy and does not guarantee accuracy. Treat v4
   results as a separate experiment; do not substitute them into the v3 comparison.
4. A `finally` reconciliation saves fatal failures into the pilot's status file.

## Checks and budget

After CPU software checks, a tiny randomly initialized GPT-OSS CPU model compares
full and chunked prompt processing across sliding-attention boundaries. No large
weights are downloaded for that check. It also verifies token suppression.

The real model then runs one synthetic 12,000-token memory probe, generating one
discarded token. This uses no dataset answers and is not a schedule evaluation.
If it fails, the pilot stops before trying any real project. It tests prompt
memory, not memory for a long generated schedule or real-project accuracy.

Two training projects follow: the same 7- and 24-activity smoke cases. Each has a
15-minute generation cap, with total output limits of 4096 and 8192 tokens.
The process has a one-hour outer limit including loading and the probe; package
setup is additional. Prior attempts are never automatically repeated. The pilot
stops on a failed response, activity mismatch, cycle, or zero duration coverage.
Completion alone does not imply useful accuracy. Review duration values, coverage,
dependency scores and the memory report before planning any broader run.

Results: `runs/gpt-oss-repair-v4-seed42-low-bf16-chunk512` in the Drive project folder.
The last cell shows the synthetic memory check, project scores, and sample duration
predictions. Remove the A100 server when finished to stop idle charges.

The 46 test projects remain excluded. No GPU run was launched during preparation.
