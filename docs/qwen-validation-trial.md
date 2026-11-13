# Qwen validation trial: 23 projects, one seed

This is the first full validation pass, not the final test benchmark or a repeated-run
reliability study. It uses all 23 named validation inputs, prompt v3, seed 42, the
existing pinned Qwen revision, NF4 four-bit weights, and the same sampling settings
as development. The 46 test inputs remain inaccessible to the live runner.

## Size and cost

The validation split has 1,520 activities across projects of 13 through 348 activities.
A rough extrapolation of 80–120 output tokens per activity at 6.9 tokens/second is
4.9–7.3 hours generation, plus setup/loading. This is not a measured full-trial runtime
or a guarantee: larger contexts, dependencies, JIT and hardware conditions can change it.

The notebook defaults to a 10,800-second (three-hour) session budget, excluding
setup. It only starts a project when that project's full allowance fits in the
remaining session. The notebook also applies an outer process timeout with a
30-second cleanup margin. This is not a Colab billing cap: the GPU remains allocated
after the cell stops, so remove the server to stop idle charges.

Per-project output allowance is min(65,536, 512 + 160 * activity_count) tokens.
Generation allowance is min(10,800, max(900, 60 + ceil(tokens / 6))) seconds.
The largest project receives 56,192 output tokens and 9,426 seconds (about 2.6 hours).
All inputs keep a 12,000-token limit; nothing is silently truncated or excluded.
These are ceilings, not expected completion times. Runtime context limits are also
checked before generation. Oversized inputs, incomplete responses and GPU errors
are visible failures, not omitted projects.

## Run and resume

Open `colab_validation.ipynb`, select the existing/new A100 server, and Run All.
It uses `single-llm-validation-bundle.zip` from the Drive project folder and runs
dataset/software checks on local disk. It reuses the previously cached A100 wheel.

The final cell runs `python -m src.generation.validation_trial --data-root PATH
--output-dir PATH --session-seconds 10800`. Results persist in
`runs/qwen-validation-v3-seed42/`: `trial.json`, `summary.json`, and per-project
input, prompt, raw response, manifest, metrics and diagnostics.

If pending > 0, rerun the same notebook in another session. It verifies the frozen
model, prompt, settings, source and data before reusing attempts. Completed outputs
are not regenerated. Failed or interrupted attempts are also not retried automatically;
inspect them and document any later rerun as a separate experiment. Run only one
session against this trial folder at a time. A source/settings/data change requires
a new experiment folder rather than mixing results.

Projects run in activity-count order using inputs only. Reference files are opened
for scoring after a complete generation; reference answers are never prompt inputs.
No examples, RAG, output repair or test-set tuning is introduced.

## Reporting

The summary reports all 23 planned projects, attempted/completed/failed/pending
counts, and completion rate. Attempted-project macro edge F1 includes failed
attempts as zero; pending projects are counted separately. Successful-only edge
and duration metrics are explicitly conditional on completed results. Report duration
coverage with MAE, and failure counts alongside conditional metrics. Individual
metrics/diagnostics retain the broader evaluation details.

One seed does not measure repeatability. Additional seeds, other models and the
final test evaluation require separately frozen runs. Current local tests establish
runner mechanics, not successful large-project GPU inference or model accuracy.
