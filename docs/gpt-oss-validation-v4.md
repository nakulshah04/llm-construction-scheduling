# GPT-OSS v4: full 23-project validation

Open `colab_gpt_oss_validation_v4.ipynb` and connect an A100 **80GB** kernel.
Choose **Run All**, starting with the first cell. Setup cells define the paths
and imports used later. If a setup cell fails, stop at that error rather than
continuing. The notebook gives a setup reminder if an essential variable is missing.
The matching ZIP has already been uploaded to the existing Drive project folder.

## What runs

All 23 validation projects, once each, using the exact engine and prompt from the
successful repair pilot: `v4-estimates`, seed 42, low reasoning, BF16 dequantized
MXFP4, 512-token prefill chunks, dynamic cache, and suppression of end-of-text
token 199999. The model revision and sampling are unchanged. Native final-return
is required. Raw responses and usage are saved; no output repair or automatic retry.

The same project inputs, order, evaluator and per-project output/time caps as v3
are used. The largest case has 348 activities, a 56,192-token total output budget
and a 9,426-second generation cap. Output caps include reasoning and native framing.
The 46 test projects remain excluded from generation.

This is a NEW validation experiment. Results save separately to:
`runs/gpt-oss-validation-v4-seed42-low-bf16-chunk512`.
Do not combine these results with v3 or call them the unchanged three-model
comparison: the duration-estimation prompt and generation controls changed.

## Evidence and limits

The repaired pilot completed both training projects with full activity coverage,
no cycles and 100% duration coverage. Its 12,000-token synthetic memory probe
passed at 41.62 GiB peak allocated. This supports prompt-memory feasibility, not
a guarantee for long generated schedules or prediction quality. Pilot dependency
F1 remained weak (0 and 0.118); duration MAE was 43.39 and 4.25 days. The new
validation pass measures whether this configuration generalizes; improvement
is not assumed. No further prompt changes were made after that pilot.

## Sessions and cost

One session at a time. Each inference session has a three-hour budget including
model loading; dependency setup is additional. Several sessions may be needed.
Every attempt is saved. Rerun this same notebook to continue unattempted projects;
both successes and failures are skipped. The source/data/settings are frozen.
Fatal saved failures are now reconciled into the summary before the exception
escapes, so they do not remain incorrectly marked as pending.

No GPU memory probe is repeated in this validation run: the unchanged engine
already passed it. The setup repeats the small CPU compatibility check before
loading large weights. Existing checkpoint downloads are reused where available.
With zero pending projects, no model or dependency setup is loaded.

The final cell displays a compact per-project table and completion/quality
summary. It reads saved files only and can be rerun after an inference error.
Always report completion and duration coverage alongside successful-only errors.
One seed cannot measure repeated-run reliability.

Remove the A100 server after each session to stop idle charges. Preparation
did not launch any GPU generation or modify earlier trial outputs.
