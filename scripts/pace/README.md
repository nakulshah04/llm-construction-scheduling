# Config b on PACE-ICE

The scripts that ran b1_rag_bm25, b2_rag_fewshot, b3_rag_both and b4_rag_hybrid on PACE-ICE (array jobs
7153865 and 7170826, November 2026). Run `run.sh` from Git Bash anywhere in this repo; everything else is copied
to `$PROJ/pace-b/` on PACE by `--stage`. `$PROJ` is `~/scratch/projects/CS7650-Scheduling` unless `PACE_PROJ` is
set, and `PACE_HOST` overrides `login-ice.pace.gatech.edu` (your PACE user name comes from `~/.ssh/config`).

## First run

```
bash scripts/pace/run.sh --stage                 # git bundle of the committed branch, cloned at $PROJ/repo
bash scripts/pace/run.sh --data PATH/07_test-train
bash scripts/pace/run.sh --setup                 # venv on the login node, log in runs/logs/setup.log
bash scripts/pace/run.sh --models small          # BGE embedder and reranker (b4)
bash scripts/pace/run.sh --models gemma          # Gemma-4-31B-it weights
bash scripts/pace/run.sh --check                 # commit, clean tree, packages, models, corpus, unit tests
bash scripts/pace/run.sh --drycheck              # CPU job: fake model, real retrievers, prompt sizes, twins
bash scripts/pace/run.sh --submit                # tasks 1-4 = b1..b4; --submit 4 runs b4 alone
```

`--status`, `--log TASK` and `--fetch` follow a run; `--fetch` copies the trials to `runs/pace/` here, which git
ignores. Results that belong in the repo go to `results/<run>/` as described in `results/README.md`.

## What a task does

`job.sbatch` asks for one H100 or A100-80GB for 6 hours. The Gemma engine refuses any other GPU, so H200 is
excluded. `work.sh` checks the GPU, the staged commit, a clean tree and the offline models. It then runs a smoke
test on the 3 smallest train projects, which needs at least one completed schedule with dependencies and
evidence. Then come validation sessions of up to 3 hours each. They stop when nothing is pending, when a session
makes no progress, or when the next session could not reach a project that was never attempted (the runner
tries those first and retries failures after them). After a failure the node is held for 30 minutes:
`--retry TASK` reruns on it after you `--stage` a fix, and `--release TASK` gives it back. A task that runs out of
walltime is resumed by submitting it again.

## Lessons from the runs

- The last array task to start gets the array's own job id, so `squeue -j <id>` then lists every task. `work.sh`
  asks for `<array>_<task>` and stops with an error if it cannot read the walltime left.
- Gemma NF4 sometimes garbles one dependency key (`prede서`, `prede서cessor`, `predezecessor`). The runner repairs
  this at parse time and notes each rename (`repair_dependency_keys`); `scripts/rescore_key_repair.py` applies the
  same repair to the raw responses of runs made before it.
- With seed 42, a retried failure on the same GPU usually fails the same way, so the driver does not spend a
  session on retries alone.
