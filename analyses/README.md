# analyses/

Study-analysis scripts for the CS7650 scheduling experiments (not a software package). They only read saved
results and import official functions from `src/`; nothing outside `analyses/` is changed.

```bash
python analyses/generate_metrics.py --config A                         # one condition -> analyses/results/<config>_<variant>_<model>/
python analyses/generate_metrics.py --config B2 --runs results/b2_rag_fewshot-gemma-validation-s42
python analyses/plot_results.py A_a_single_gemma-4-31B-it              # figures from the CSVs only
python analyses/plot_results.py A_a_single_gemma-4-31B-it B2_b2_rag_fewshot_gemma-4-31B-it
```

One `generate_metrics.py` call = one condition (one model, one variant, one or more seeds). Model, variant
and split come from each run's `trial.json`; mixed conditions or duplicate project-seed runs are rejected.
A run folder needs `trial.json`, `project-results.json` and `projects/<id>/{run.json, schedule.json}`.
Dataset: `data/07_test-train` (`--data-root`). Comparisons use the project-seed pairs shared by all conditions.

| File | Role |
|---|---|
| `generate_metrics.py` | Load runs + references, score, check, summarize A1-A6, write 4 CSVs |
| `plot_results.py` | Four figures (PNG, 300 dpi) from the CSVs |
| `structure.py` | Edge taxonomy, WBS scope and degree helpers |
| `plot_f1_vs_size.py` | Original team script for the preliminary three-model figure |
| `final_report_analysis.py` | Recomputes every number in the final report: `python analyses/final_report_analysis.py . --json out.json` (needs the Git-ignored split in `data/raw/collected-input/07_test-train`) |
| `legacy/` | Earlier versions with their outputs (`analyze_runs.py`; `v2/` five-file version) |
