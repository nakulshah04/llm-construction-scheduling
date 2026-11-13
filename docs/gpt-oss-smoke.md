# gpt-oss-20b baseline: first GPU smoke test

Open `colab_gpt_oss_smoke.ipynb`, select a fresh **A100 80GB**, and Run All.
The notebook and `single-llm-gpt-oss-bundle.zip` belong in the existing Drive
project folder: `MyDrive/Colab Notebooks/CS7650/llm-construction-scheduling`.
Results persist in `runs/gpt-oss-smoke-v3-seed42-low-bf16`.

This runs two fixed training projects, C2013-16 (7 activities) and C2012-03
(24 activities), with one model load. It does not start validation or test runs.
Generation has 4096 and 8192 total output-token caps respectively, and a
15-minute limit per project. Reasoning and response framing consume that budget.
Loading and package installation take additional time; the inference subprocess
has a 90-minute timeout including loading. No automatic retries or output repair.
The smoke runner stops after a failed output, missing/renamed activities, or a cycle.

After completion, remove the A100 server (or disconnect and delete the Colab
runtime) to stop idle charges. Rerunning skips all recorded attempts, including
failures/interrupted attempts. Run only one notebook against this folder at once.
Inspect the saved outputs before creating any separate retry experiment.

## Model-specific choices that must appear in comparisons

- `openai/gpt-oss-20b`, pinned revision
  `6cee5e81ee83917806bbde320786a8fb61efebee`, public/ungated access.
- Same v3 task instructions, allowed input fields, evaluator, seed 42 and sampling
  as the other models: temperature 0.7, top_p 0.8, top_k 20, repetition penalty 1.
- **Low reasoning**, not non-thinking. gpt-oss's supported reasoning controls are
  low/medium/high. Do not label this as identical to Qwen/Gemma non-thinking runs.
- The published MXFP4 checkpoint is explicitly **dequantized to BF16** using
  `Mxfp4Config(dequantize=True)`. This does not restore precision lost in the
  published quantized weights, and it differs from the other models' NF4 loading.
- Native PyTorch eager attention/experts, no remote kernel downloads or CUDA
  source builds. The pinned implementation does not support SDPA for gpt-oss.
  MXFP4 inference and other optimized backends are not tested by this configuration.
- At least 60 GiB free GPU memory is required before loading and 8 GiB afterward.
  Memory checks do not guarantee every subsequent generation will fit.
- `logits_to_keep=1` avoids retaining unnecessary prompt-position logits.
- The native chat template maps task instructions into its developer message.
  Only its date expression is frozen to 2026-11-13 for repeatability; low reasoning
  is passed through the template's supported option. Native template and rendered
  prompt hashes are recorded. No system/user dataset content is rewritten.

## Output handling and scoring

The adapter parses the native Harmony message boundaries by token ID. Only a
completed assistant `final` message is sent to the existing strict JSON/schema
validator. Tool calls, unexpected roles/channels, partial final messages and
multiple final messages fail; there is no last-brace extraction or JSON repair.

`raw_harmony.txt` and `generated_token_ids.json` preserve native model output for
audit. `raw_response.txt` holds the extracted final answer when extraction succeeds,
or native output when it fails. Native analysis text is not printed in notebook
output. `output_tokens` counts all generated tokens; reasoning-body and final-body
counts are also recorded when parsing succeeds. These body counts exclude framing.
Latency includes reasoning. Peak allocated/reserved GPU memory is recorded.
References are read only after a complete, schema-valid response exists.

The training smoke has larger token caps than Gemma's smoke to accommodate reasoning;
these are operational checks, not a controlled benchmark. Freeze the eventual
validation protocol before comparing results. GPU speed and memory use must be
measured in this first live run; local tests do not establish them.

Existing Qwen/Gemma code, notebooks, bundles and run folders remain unchanged.
Use their original matching bundles to resume those frozen experiments.

Official documentation checked for this implementation:
- https://developers.openai.com/cookbook/articles/gpt-oss/run-transformers
- https://developers.openai.com/cookbook/articles/openai-harmony
