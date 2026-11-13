# Baseline evaluation contract

## Data normalization v1

Original source files and split hashes are immutable. Derived adapters remove
only byte-equivalent decoded activity rows with the same ID and identical
dependency records. Conflicting duplicates fail explicitly. Empty activity names
become `[Unnamed activity ID]`; no name, duration, or label is inferred from a
reference. Input and reference normalization logs are saved separately in run.json.
The same rules apply to every model and all splits. No project is excluded.

Run `python -m src.evaluation.preflight --data-root PATH --report REPORT.json`
before any benchmark. It verifies 90/23/46 membership, source hashes, and every
named/masked/reference projection. The current collection has nine normalized
files spanning five projects. Input normalization never uses reference answers.

## Outputs and scores

The schedule contains project_id, activities, and dependencies. Preserve input
activity IDs/names. Resource entries are `{name, qty}` with nonnegative fractional
quantities or null when unknown; old label-only fixtures remain readable. Null
duration/resources mean unknown; zero duration and empty resource lists are not
missing. Quantities use source resource units, not a universally comparable crew
unit. Aggregate quantity MAE is therefore descriptive and should accompany
resource-specific analysis, assignment accuracy, and coverage.

Implemented scores: activity ID and typed-edge precision/recall/F1, duration
MAE/sMAPE with known-pair coverage, resource-name set accuracy, quantity MAE and
coverage, matched-edge lag MAE, directed cycles, and fixed-ID node/typed-edge
insertion/deletion count. The latter is not an unrestricted graph edit distance.
Missing predictions reduce coverage and resource assignment accuracy; they do
not receive invented duration errors. Invalid outputs must remain in the batch
failure denominator; do not report only successful runs.

Precedence timing uses generalized FS/SS/FF/SF and lags to compute earliest
nonnegative starts, with positive-cycle detection. Report makespan error and
zero-total-float activity overlap only when both graphs have complete durations,
feasible precedence constraints, and identical activity IDs. Missing durations
yield null timing metrics. This is not the original calendar completion date,
resource-constrained makespan, or a unique critical-path comparison. Cyclic
graphs can satisfy generalized relations; graph cycles and temporal infeasibility
are reported separately.

## Before final research reporting

The full proposal also calls for repeated-run reliability, operational cost and
latency, canonical activity alignment for BIM, full hard-constraint/resource
capacity validation, and critical-path/graph-edit definitions agreed across teams.
Those are not claimed by this baseline preparation milestone. Actual usage and
latency require live generation. Full resource feasibility requires scheduling
or leveling and availability-unit interpretation; it cannot be inferred from
an acyclic dependency graph. Confirm the common metric definitions with Zehan
and the RAG group before final comparisons.

Test labels have been inspected only for mechanical integrity, not prompt or
model selection. Develop on train, select settings on validation, freeze before
test. Synthetic tests and reference self-comparisons are software checks only.
