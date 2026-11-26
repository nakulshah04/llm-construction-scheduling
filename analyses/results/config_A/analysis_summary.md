# Configuration A: analysis summary (two-stage pipeline)

Model: `google/gemma-4-31B-it` (single LLM, prompt v3). Validation split, 23 projects × seeds 42/43/44: 69 planned project-runs, 66 completed.

Reproduce from the repository root:

```bash
python analyses/generate_metrics.py --config A   # writes the 4 CSVs here
python analyses/plot_results.py --configs A      # draws figures/ from those CSVs only
```

Every number below is a row of `summary_metrics.csv`, or follows directly from `project_metrics.csv`, `edge_metrics.csv` or `activity_metrics.csv`. The longer first-pass write-up is `analyses/outputs/config_A/analysis_summary.md`.

## Conventions

- **Edge unit:** a typed edge (predecessor, successor, type). Lag is ignored, as in the official scorer.
  - References are normalized by the official `reference_record`.
  - The strict duplicate-edge rule is unchanged.
- **Completed vs end-to-end:**
  - *Completed* uses only the 66 completed runs.
  - *End-to-end* keeps all 69 runs. A failed run's reference edges and durations stay in the denominator with zero correct predictions.
  - A failed run is never treated as an empty graph. In `edge_metrics.csv` its reference edges are marked `prediction_status = unavailable`.
- **Micro and macro:** micro pools counts; macro averages per run (end-to-end macro counts a failed run as 0).
- **Correlations:** Spearman on per-project means over completed seeds (n = 23), with a 10,000-permutation p-value.
- **Undefined or unavailable values** are written as N/A.
- **Cost:** tokens and latency come from the last recorded attempt only.
- **"Unmatched" predicted edges** are absent from the reference schedule. They are not necessarily invalid construction logic.

## A1 · Performance and scalability

| Typed dependency score | Precision | Recall | F1 |
|---|---:|---:|---:|
| Micro, completed | 0.212 | 0.117 | 0.150 |
| Micro, end-to-end | 0.212 | 0.107 | 0.142 |
| Macro, completed | 0.223 | 0.162 | 0.179 |
| Macro, end-to-end | 0.213 | 0.155 | 0.172 |

- **Per seed** (end-to-end macro F1): 0.163, 0.170 and 0.181.
- **Predicted vs reference edges:** the overall ratio is 0.55, and it falls with project size:

  | Reference edges | Predicted / reference |
  |---|---:|
  | < 30 | 0.91 |
  | 30–59 | 0.78 |
  | 60–119 | 0.68 |
  | ≥ 120 | 0.24 |

- **Isolated activities:** 42.6% in predictions vs 9.2% in references. 39.9% of activities that have an edge in the reference have none in the prediction.
- **Spearman correlations vs activity count:** recall −0.49 (p = 0.02), F1 −0.49 (p = 0.02), precision −0.34 (p = 0.11).
- **Pattern:** recall, not precision, drops with size, because the number of predicted edges grows much more slowly than the reference graph.

## A2 · Structural reasoning

- **Micro F1 by level:** undirected 0.204, directed (untyped) 0.162, typed 0.150. Reachability F1 is 0.359 (macro); this is a supplementary diagnostic, not a temporal equivalence.
- **Predicted edges** (n = 2,190):

  | Category | Share |
  |---|---:|
  | Exact typed match | 21.2% |
  | Correct pair, wrong type | 1.7% |
  | Reversed direct | 5.8% |
  | Indirect, same direction | 23.6% |
  | Indirect, reversed | 6.9% |
  | Unmatched in reference | 40.7% |

- **Reference edges** (n = 3,990; the categories sum to 100%):

  | Category | Share |
  |---|---:|
  | Recovered | 11.7% |
  | Endpoint isolated in prediction | 48.5% |
  | Not predicted (other) | 26.4% |
  | Implied by a predicted path | 9.3% |
  | Predicted reversed | 3.2% |
  | Pair predicted with another type | 0.9% |

- **Relationship types:**
  - Reference: 85.7% FS. Predictions: 2,189 FS and 1 SS.
  - Non-FS recall: 0 of 569. The predicted non-FS rate is 0.05%.
- **Lags:** non-zero in 0.05% of predicted edges vs 17.6% of reference edges. Lag MAE on exact matches: 0.49 days.
- **Accuracy on matched pairs:** direction 0.80; type 0.93, which reflects the FS majority rather than type skill.

## A3 · Local (within-WBS) vs global (cross-WBS)

Main set: the 12 projects with reference cross-WBS edges (34 runs; 1,593 within and 669 cross reference edges).

| Typed, micro | Precision | Recall | F1 | Macro F1 | Predicted / reference |
|---|---:|---:|---:|---:|---:|
| Within-WBS | 0.280 | 0.110 | 0.158 | 0.191 | 0.39 |
| Cross-WBS | 0.146 | 0.082 | 0.105 | 0.204 | 0.56 |

- Paired project means: within − cross F1 = −0.009 on average; within > cross in 8 of 12 projects.
- Pooled over edges, cross-WBS dependencies are harder. Per project the gap is not consistent, because two projects score high on cross-WBS edges.
- Cross-WBS precision over all completed runs is unchanged (0.146): no cross-WBS edges were predicted outside the main set.

## A4 · Consistency

Analyzed: the 20 projects whose 3 seeds all completed. Failed seeds are excluded, never filled with empty graphs.

| Measure | Value |
|---|---:|
| Mean per-project F1 SD (score consistency) | 0.020 |
| Mean pairwise typed-edge Jaccard (prediction consistency) | 0.64 |

- **Reference edges by how many seeds recovered them** (1,082 edges):

  | Seeds | Share |
  |---|---:|
  | 0 of 3 (persistent false negatives) | 83.4% |
  | 1 of 3 | 3.8% |
  | 2 of 3 | 2.6% |
  | 3 of 3 | 10.3% |

- **Persistent false positives:** 37.2% of the unique wrong edges appear in all 3 seeds.
- **Recall:** average single-run recall 0.132; oracle union recall 0.166. The union recall is a diagnostic upper bound, not a deployable ensemble.
- **Pattern:** scores are stable but the predicted graphs differ by about a third. Errors are mostly systematic, and repeated sampling would recover little.

## A5 · Duration estimation

| Metric | Value |
|---|---:|
| Pooled MAE (4,061 pairs) | 5.54 days |
| Project-macro MAE | 5.33 days |
| Median absolute error | 3.0 days |
| RMSE | 11.4 days |
| sMAPE | 67.8% |
| Mean signed error | −2.51 days |
| Coverage, completed | 99.3% |
| Coverage, end-to-end | 89.1% |

- **Median signed error by reference duration (days):**

  | Reference duration | 0 | 0–1 | 1–5 | 5–10 | 10–20 | 20–50 | > 50 |
  |---|---:|---:|---:|---:|---:|---:|---:|
  | Median signed error | +4 | +2 | 0 | −2.5 | −8 | −19 | −55 |

- **Range compression:**

  | | P90 | Max | Distinct values |
  |---|---:|---:|---:|
  | Predicted | 10 | 60 | 16 |
  | Reference | 20 | 225 | 62 |

- **Long activities:** those over 50 days are 1.3% of pairs but cause 14.8% of the absolute error.
- **Worst projects (MAE):** C2013-15 (20.9 days), C2015-09 (10.8), C2011-12 (10.7).
- **Pattern:** short activities are overestimated, long ones underestimated.
- **Hypothesis (not tested):** long umbrella or administrative items may be read as short tasks.

## A6 · Reliability and recorded cost

- **Completion:** 65/69 on the first attempt (94.2%), 66/69 after retries (95.7%), from 76 recorded attempts.
- **Final failures:** 1 missing-activity-fields error and 2 missing-dependency-fields errors.
- **Completed schedules:**
  - 1 directed cycle, which is also temporally infeasible.
  - 10 runs have null durations, so their temporal feasibility cannot be checked; the other 55 are feasible.
  - 0 missing and 2 renamed activities.
- **Recorded cost (last attempt only):** 505k tokens and 5.1 h of generation in total; median per run 5,900 tokens and 3.5 min.
- **Efficiency:** 1.00 correct typed edges per 1,000 recorded tokens in completed runs, 0.92 including the failed runs' last attempts.

## Figures (`figures/`, PNG, 300 dpi)

| File | Content | Source CSV |
|---|---|---|
| `fig1_scalability.png` | (a) project-mean typed P/R/F1 vs reference edges; (b) project-mean predicted vs reference edges, y = x | project_metrics |
| `fig2_error_composition.png` | 100% stacked predicted-edge and reference-edge composition, with denominators | project_metrics |
| `fig3_consistency.png` | Share of reference edges recovered by 0–3 of 3 seeds | summary_metrics + project_metrics |
| `fig4_duration_bias.png` | Signed duration error by reference-duration bin (box: IQR; whiskers: 5th–95th percentile) | activity_metrics |

## Limitations

- Earlier failed attempts were overwritten, so their errors, raw outputs and costs are unavailable.
- Failure causes are known only from the final error strings.
- The model's dtype is not recorded.
- Correlations use n = 23 projects; the WBS comparison uses n = 12.
