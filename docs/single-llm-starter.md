# Single-LLM preparation

The Ghent adapter, preflight and bounded Qwen inference runner are ready.
Selected models: Qwen/Qwen3.8-27B, google/gemma-4-31B-it, openai/gpt-oss-20b.

Run `python -m unittest discover -s tests -v` for the software checks.
Run `python -m src.evaluation.preflight --data-root "data/raw/collected-input/07_test-train" --report runs/preflight.json` before experiments.
Run `python -m src.generation.baseline --input PATH` to prepare a real named or masked input.
Use `--response-file PATH --reference PATH` to replay a saved response and score it.
Reference files are used only after prediction; source hashes and normalizations are recorded.

Read evaluation-contract.md for normalization rules, output fields, metrics, and limitations.
All 159 projects stay in their fixed splits. Nine records require deterministic normalization.
The original data remains untouched. Resource objects preserve name and qty; legacy string labels remain readable.

Colab uses the uploaded bundle and setup notebook, not automatic synchronization with this local folder.
After code edits, rebuild and upload the matching bundle/notebook pair. The notebook extracts each snapshot into its own versioned Drive workspace and saves runs separately.
The refreshed notebook runs preflight and tests before inference. Its final cells install inference dependencies and run Qwen on the seven-activity training project ghent-c2013-16 using an A100.

`python -m src.generation.live_qwen --input PATH --reference PATH --output-dir PATH` runs one named training input. It uses NF4 4-bit loading, bfloat16 compute, non-thinking mode, seed 42 and a 4096-token/600-second generation limit. The exact model revision, packages, prompt, output and hardware are recorded. Raw responses are preserved even on validation failure; no repair loop runs. Model weights stay on the Colab VM. This entry point rejects validation/test inputs to keep initial smoke tests separate from final evaluation.

Gemma and gpt-oss integration and the extended research metrics described in evaluation-contract.md remain future work. Only saved live-run artifacts count as model results; passing software tests does not establish model quality.

## Development batch

The first live Qwen training run completed on A100 80 GB. It preserved all seven activities, predicted no dependencies (five in the reference), and had duration MAE 42.25 days. The prompt projection was checked against the saved rendered prompt. Context was present, but scope/quantities and several activity meanings were ambiguous.

`python -m src.generation.dev_batch --data-root PATH --output-dir PATH` now runs five named training projects selected solely by nearest activity counts to 7,12,18,24,30 (at most 30); ties use filename order. `--plan-only` saves the selection without loading a model. The model loads once. Each independent request uses prompt v2, seed 42 and original revision 37561816e66b5b9153b1b64c10968c18c1e6f4a0. v1 remains available in the single-project runner. No reference values or examples were added to v2. Compare accuracy together with coverage and failure counts. The new five-project notebook is colab_development.ipynb.

The batch budget is 1200 seconds including loading, with at most 600 seconds per generation. Loading is not preempted; generation checks may overrun by one step. Failures/unfinished projects remain in batch.json. The notebook streams child stdout/stderr and persists logs; progress heartbeats appear every 15 seconds. Dependencies use versions recorded in the first successful run. Validation-based selection and other-model comparisons remain conditional on reviewing these development results; test projects stay untouched.

That first development batch exhausted its 1200-second budget: three complete predictions, one truncated attempt and one unattempted project. Use the new `colab_resume.ipynb` for continuation, not Run All on the older notebooks. Current runner defaults are 2400 seconds per batch and 900 per project, with a full-time reservation before each project. See [colab-resume.md](colab-resume.md) for optimized dependency setup, skip/retry rules and the dependency-error review. Prompt v2 is unchanged.
