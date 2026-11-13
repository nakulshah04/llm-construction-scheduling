# Resume the five-project development batch

Open `colab_resume.ipynb`, connect an A100 with the 2026.10 runtime, and Run All. This notebook has its own `single-llm-resume-bundle.zip` so earlier notebook snapshots remain usable.

The original batch is `runs/qwen-development/20261112T060420Z-e8d17616`. Completed projects C2013-16, C2015-33 and C2011-04 are reused after verifying their input, prompt, model, seed, response checksums and saved evaluation. Only C2012-03 (truncated) and C2014-06 (not attempted) need new generations. Each retry is stored in a new directory under `runs/qwen-resume`; original artifacts are preserved. A later restart also discovers successful matching resumes and skips them.

Prompt v2, seed 42, the model revision and NF4 settings stay fixed. Optimized kernels and the compatible Hub version change the execution environment: preserve per-run package/backend records and do not pool old/new latency as one uniform configuration. Sampling can change with numerical kernel differences even at the same seed.

The notebook previews the resume plan before installing dependencies or downloading weights. It installs pinned causal-conv1d and flash-linear-attention, keeps the existing Torch version, checks dependencies, then exercises Qwen's convolution and Gated DeltaNet GPU paths before model loading. Any missing kernel, fallback dispatch, compilation error or failed numerical check stops the notebook. Kernel installation/JIT compilation can take several minutes. GPU validation has to happen on Colab; local CPU tests do not establish CUDA compatibility or a measured speedup.

Each pending project gets up to 900 seconds and its original size-based token ceiling. The 2400-second batch budget includes model loading but excludes package installation/kernel preflight. A project is skipped if less than its full 900-second allowance plus 30 seconds remains; its time allowance is not shortened. Generation may overshoot by one model step, and loading is not preempted. Time-limited output is preserved with a timed_out/incomplete status and is not scored as a complete schedule.

The budget stops this script, not the Colab server: remove the A100 server after results are saved to stop idle credit usage.

## Dependency review before more prompt changes

The first seven-activity project missed all five reference links, including three SS links, and now abstains from every duration estimate. There is no demonstrated prompt improvement on that project.

The roadwork project matched 2 of 11 reference edges with 12 predicted. Repeated foundation/curb/formwork labels make element-specific matching ambiguous. For example, it linked both foundations to breaking-out/sewerage; the reference instead links foundations to particular curb/earthwork activities. This is an inferred error pattern, not proof of the model's internal reasoning.

The facade project matched 10 of 32 reference edges with 21 predicted. Some extra links connect nodes already reachable indirectly in the reference (for example external joinery to site cleanup), while direct links such as bluestone removal to restoration were omitted. Reference reachability is only a graph diagnostic, not proof of equivalent temporal constraints or a replacement for typed-edge scoring.

Keep exact typed-edge F1 as the agreed metric. Review ambiguity, wrong pairs, missing direct links and indirect-only links separately; do not rewrite reference labels or force predicted edge counts to fit the answers. Complete the two remaining training examples before another prompt revision or validation experiments.

Sources for installation/compatibility: https://github.com/Dao-AILab/causal-conv1d ; https://github.com/fla-org/flash-linear-attention ; https://pypi.org/pypi/transformers/5.22.2/json .
