# GPT-OSS: 23-project validation trial

Open `colab_gpt_oss_validation.ipynb` in VS Code and connect an A100 80GB Colab
kernel. Run All. The notebook and `single-llm-gpt-oss-validation-bundle.zip`
must remain in the existing Drive project folder. Only one session at a time.

This is the full **validation** pass, not final testing. The 46 test projects
remain excluded from inference. Results go to
`runs/gpt-oss-validation-v3-seed42-low-bf16` in the Drive project folder.

The two training smoke projects passed output validation, retained every input
activity and had no cycles. Both produced zero duration estimates, so duration
MAE was undefined, not zero. This trial measures whether that limitation persists.
We do not change the prompt in response to these outputs.

## Frozen comparison

- Model: `openai/gpt-oss-20b`, revision
  `6cee5e81ee83917806bbde320786a8fb61efebee`.
- Unchanged smoke engine: published MXFP4 checkpoint dequantized to BF16,
  native PyTorch eager attention/experts, low reasoning, fixed template date.
- Same 23 validation projects, v3 task instructions, input projection, seed 42,
  sampling, evaluator, project order and per-project limits as Qwen/Gemma.
- Output limits include reasoning and Harmony framing. Low reasoning/BF16
  differ from the other models' non-thinking/NF4 settings; report this difference.
- Only the completed Harmony final answer is scored. Native output, usage and
  reasoning/final token counts are retained. No repair or automatic retry.

## Budget and resuming

Each inference session has a three-hour budget, including loading. Package
installation is additional. Every completed attempt saves to Drive immediately.
Multiple sessions may be necessary. Rerun the same notebook to continue pending
projects. Failed/interrupted attempts stay recorded and are skipped, as are
successful attempts. Settings, sources, inputs and saved responses are checked
on resume. Do not edit or delete trial artifacts to force a retry.

The largest project has 348 activities and can receive 56,192 total output
tokens and 9,426 seconds. Tokenizer checks confirm all prompts fit the configured
context limits, but **large-project GPU memory and latency are untested**.
Eager attention can use substantially more memory for a large prompt than for
the two smoke cases. An out-of-memory exception stops the session after saving
the failed attempt; a fresh runtime can continue other pending projects.
About 31 GiB free after the small smoke tests is not a guarantee for larger cases.

Remove the A100 server after each session to stop idle charges. The notebook
reuses any complete local checkpoint cache; a new runtime downloads it again.
When no projects are pending, it skips dependencies and model loading entirely.

## Reporting

Always show attempted/completed/failed/pending counts, duration coverage and
successful-only metrics together. A completed output can still contain a cycle
or poor predictions. One seed does not measure repeated-run reliability.
This preparation runs CPU checks only; the validation model run starts when
you run the notebook's final cell on Colab.
