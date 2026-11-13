# Gemma: 23-project validation trial

Open `colab_gemma_validation.ipynb`, select a Colab A100 **80GB**, and Run All.
The matching archive is `single-llm-gemma-validation-bundle.zip`, already placed
in `MyDrive/Colab Notebooks/CS7650/llm-construction-scheduling`.
Only one notebook/session should run against this trial at a time.

This is one pass over all 23 named validation projects, with 1,520 activities.
It does not generate on the 46 test projects or repeat the training smoke tests.
The first plan should show **0 attempted, 23 pending**. Results persist under
`runs/gemma-validation-v3-seed42` in the same Drive project folder.

## Settings and comparison

The GPU-tested Gemma smoke loader, model revision, chat template, NF4 precision,
non-thinking mode, v3 prompt, seed 42 and sampling settings are unchanged.
Model: `google/gemma-4-31B-it`, revision
`842da3794eaa0b77d5f08bae87a17459d91ff475`.
Temperature 0.7, top_p 0.8, top_k 20, repetition penalty 1.0.

All project membership, input/reference hashes, prompt hashes, ordering, output
token caps, and per-project time allowances match Qwen's validation plan.
Only model-specific loading/framing and provenance differ. No JSON repairs,
dependency deduplication, retries, or answer-dependent selection are applied.
The same evaluator reports failures separately and duration prediction coverage
alongside MAE. A successful parse does not imply a complete or correct schedule.

All 23 prompts were tokenized locally using the actual pinned Gemma tokenizer.
The largest has 11,451 input tokens: below the 12,000-token input limit. All
input-plus-output allowances fit the model's configured context window.
This does not guarantee GPU memory sufficiency or performance on the largest case.

## Sessions, resuming, and cost

- Each inference session allows **three hours including model loading**. Package
  setup and tokenizer preflight happen before that timer.
- Several sessions may be needed. The 348-activity project is allowed about
  2.6 hours by itself. Full-trial runtime has not yet been measured for Gemma.
- A project starts only when its entire allowance fits the remaining budget.
- Re-run the same notebook from the top to continue pending projects. Completed,
  failed, truncated, and interrupted attempts are all retained and skipped.
- A fresh runtime downloads about 63 GB of weights. An existing complete Gemma
  cache on the same runtime is reused; weights are not copied to Drive.
- The outer process timeout is three hours plus 30 seconds. GPU billing does
  **not** stop when execution stops. Remove the A100 server afterward, or use
  Colab's Disconnect and delete runtime.

The first run freezes source, data and settings into `trial.json`. Do not modify
those during a trial. Use a separate experiment folder for later changes or retries.
Keep the original Qwen and Gemma smoke notebooks/bundles for their own resumptions;
this new notebook uses a separate verified snapshot and output directory.

Local validation: 55 software tests passed; all validation prompts fit token limits.
No model inference or GPU allocation is performed by notebook preparation.
