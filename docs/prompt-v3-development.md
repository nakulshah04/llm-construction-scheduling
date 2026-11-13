# Prompt v3 development experiment

The completed five-project v2 run works technically but has low typed-edge F1.
Replaying saved raw responses reproduces all five F1 and duration MAE values;
there is no identified scoring or ID-mapping bug causing these errors.

In the two resumed projects, all 53 activities wrongly use an empty resource list
to represent an unknown assignment. C2012-03 has 3 reversed reference pairs,
12 edges that follow a reference path but are not direct links, and 8 with no
reference path. C2014-06 has 3 reversed pairs, 17 indirect-path edges and 8 with
no reference path. These categories explain disagreement; an indirect path is
not necessarily equivalent to a direct temporal constraint, especially with lags
or SS/FF/SF relations. The original typed-edge metric is retained.

C2014-06 underestimates structural shell duration (45 versus 165 working days),
sanitary/electrical services (15 versus 70 each), and kitchens (5 versus 52).
Its supplied two-unit context agrees with the included project card, so no input
correction is justified. Scope, production rates and crew sizes remain underspecified.
Project-card answers, reference durations/edges and this audit never enter prompts.
Duplicate names within the same WBS in C2015-33 and unexplained labels in C2013-16
also limit what can be inferred from the provided inputs.

## Changes

- Separate v3 prompt asks for immediate prerequisites, checks relation direction,
  distinguishes construction stages and whole-package durations, and emphasizes
  null versus empty resource lists. Compact JSON reduces unnecessary formatting.
- `diagnostics.json` records resource warnings, unknown durations, isolated IDs,
  duplicate input names, missing/extra edges, and per-activity duration errors.
  It never changes a response or substitutes different official scores.
- Batch CLI accepts `--prompt-version` and a bounded subset via repeated
  `--project-id`. Cross-version reuse is rejected before loading the GPU model.
- Old prompts, datasets, model revision, sampling settings and v2 results remain
  unchanged. This remains one LLM call per project; no RAG or repair loop.

## Next run

Use `colab_prompt_v3.ipynb` and the matching `single-llm-v3-bundle.zip` uploaded to
the existing Drive project folder. It checks files on the Colab local disk and
reuses the cached A100 wheel. Only C2012-03 and C2014-06 are selected to bound the
next cost. Each receives up to 900 seconds generation time; total batch budget
2400 seconds includes model load but excludes setup.

This is an exploratory development comparison selected after reviewing errors,
not a held-out performance estimate. Compare duration coverage alongside MAE;
more nulls must not be counted as better accuracy by themselves. Lower empty-list
warnings also do not demonstrate correct resource assignments. Check regressions
on the other development projects before freezing the prompt for validation.
Do not run the test set while tuning.

No improvement has been measured for v3 yet. Local tests verify mechanics only.
