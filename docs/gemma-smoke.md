# Gemma 4 baseline: first GPU check

Open `colab_gemma_smoke.ipynb` from the prepared `outputs/colab` folder, select a
fresh Colab A100 **80GB** runtime, and Run All. Use one GPU runtime at a time.
The matching `single-llm-gemma-bundle.zip` must be in the existing Drive project
folder: `MyDrive/Colab Notebooks/CS7650/llm-construction-scheduling`.

This notebook runs only two training cases: C2013-16 (7 activities), followed by
C2012-03 (24 activities). It loads Gemma once, allows 2048/4096 output tokens and
15 minutes of generation per project, and stops early on a failed response,
missing/renamed activities, or a cycle. Setup/download time is additional;
the inference subprocess has a 90-minute outer timeout including model loading.
Ending a cell does not stop Colab billing: remove/disconnect and delete the GPU
runtime after finishing. No validation or test generation is enabled here.

Results persist in `runs/gemma-smoke-v3-seed42`. Re-running skips every prior
attempt, including failures and interrupted runs; it never retries them silently.
Run only one notebook/session against that folder at a time. If an attempt fails,
review its raw response and manifest before starting a separate experiment.

## Controlled comparison

- Model: `google/gemma-4-31B-it`, revision
  `842da3794eaa0b77d5f08bae87a17459d91ff475`.
- Official Hugging Face metadata reports public/ungated access, Apache 2.0.
  No HF token is required for public access; do not paste tokens into the notebook.
- Same v3 system/user messages, schema, scoring code, seed 42, and NF4 double
  quantization with bfloat16 compute as Qwen.
- Same sampling: temperature 0.7, top_p 0.8, top_k 20, repetition penalty 1.0.
  This deliberately differs from Google's suggested 1.0/0.95/64 to hold the
  sampling configuration fixed. Matching a seed does not match samples across models.
- Gemma's native chat template with `enable_thinking=False` inserts an empty
  thought prefix before generation. We verify it before downloading weights.
  We do not strip generated reasoning, repair JSON, or deduplicate dependencies.
- References are used only after generation and strict output validation.
- SDPA and bitsandbytes are used; Qwen's causal-conv1d/FLA builds are unnecessary.
  GPU speed, memory use and model quality remain unverified until this smoke run.

The adapter inherits the existing text generation procedure and uses the same
evaluation functions; its loader and run identity are Gemma-specific. Additive
files keep the existing Qwen source and uploaded validation bundle unchanged.
Continue Qwen only with the original `colab_validation.ipynb` and matching ZIP.
Rebuilding that frozen trial from the expanded source tree would change its hashes.

After inspecting both smoke outputs, prepare Gemma's 23-project validation trial
with frozen settings. Do not run the 46 test projects while still tuning.

Sources checked 2026-11-12:
- https://huggingface.co/google/gemma-4-31B-it
- https://huggingface.co/google/gemma-4-31B-it/commit/842da3794eaa0b77d5f08bae87a17459d91ff475
- https://huggingface.co/docs/transformers/model_doc/gemma4
