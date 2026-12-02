# Algorithm-performance benchmark (zeroRL PPO)

Measures **what PPO learns** (eval-return curves) and **how long training
took** (rollout vs update timing) for `Pendulum-v1` and `Hopper-v5`.
Separate from `benchmarks/scalability/` (throughput) and
`benchmarks/resources/` (resource consumption).

## Commands

All commands are prefixed `CUDA_VISIBLE_DEVICES=""` (dev box has a broken
sm_61 GPU).

Pipeline smoke check (tiny budget — **NOT evidence of learning**):

```bash
CUDA_VISIBLE_DEVICES="" uv run python -m benchmarks.algorithm_performance.run \
    --smoke --env Pendulum-v1 --seeds 0 --device cpu
```

Real campaign (no source edits needed to reproduce):

```bash
CUDA_VISIBLE_DEVICES="" uv run python -m benchmarks.algorithm_performance.run \
    --env Hopper-v5 --seed-range 0 3 --budget 262144 --eval-episodes 10 \
    --device cpu
```

Compare a candidate revision against a reference JSONL (report-only):

```bash
CUDA_VISIBLE_DEVICES="" uv run python -m benchmarks.algorithm_performance.run \
    --env Hopper-v5 --seed-range 0 3 --budget 262144 --eval-episodes 10 \
    --baseline benchmarks/algorithm_performance/results/hopper-v5_ppo.jsonl
```

Lint: `uv run ruff check --select F benchmarks/algorithm_performance/`

Rows are appended to `benchmarks/algorithm_performance/results/<env>_ppo.jsonl`
(gitignored — one JSONL row per (env, algorithm, train seed)).

## Protocol (identical for every comparison)

- Budget = requested transitions; **actual = `num_update * rollout_steps *
  num_envs`** (floor division) is recorded per run — never assume equality.
- Eval uses a **separate env** (fresh `gym.make`), a **fixed eval-seed list**
  (`derive_env_seeds(42, eval_episodes)`), deterministic actions,
  `processing_state(..., update=False)`; eval interactions never count
  toward the training budget and never touch weights/optimizer/normalizer.
- Checkpoints: pre-training (0 transitions), every
  `max(1, num_update // 10)` updates (`--eval-every` overrides), and the
  final update. Evaluation time is excluded from training timings.
- Timing comes from zeroRL's `PhaseProfiler` (`PhaseMetrics`): `rollout_ms`,
  `update_ms`, `total_ms`, `fps`, `vram_peak_gb`, `vram_allocated_gb`,
  `ram_mb`; `perf_counter` wall clock with CUDA sync if ever on GPU.
- Threads fixed via `--threads` (default 1); repetitions run sequentially.

## Metrics in each row

- `checkpoints[]`: `update`, `transitions`, `mean_return`, `std_return`,
  `returns`, `eval_seconds`.
- `metrics.learning`: `initial_return`, `final_return` (+ std/returns),
  `auc_return` (trapezoid of eval mean return over env-steps),
  `auc_mean_return` (AUC / span = time-average return over progress).
- `metrics.runtime`: `rollout_seconds`, `update_seconds`, `train_seconds`
  (profiler total, eval excluded), `eval_seconds`, `wall_seconds`, `fps`,
  `vram_peak_gb`, `ram_mb`.
- `transitions`: `budget_requested`, `actual`, `num_update`, exactness flag.
- `environment`: python/torch/gymnasium/mujoco versions, device, threads,
  git SHA; `config`: full `RunSpec` incl. train/algo/eval configs.
- `status`/`error`: failed runs are recorded, never dropped.

## Interpreting / comparing revisions

A future candidate revision is compared to a reference by re-running the
**same env, budget, config, seeds, and eval protocol**, then passing
`--baseline <reference.jsonl>`. The report shows per-metric
candidate/baseline `summary_stats` (mean/std/min/max over all ok seeds),
`delta_mean`, and `pct_change`, plus warnings when conditions differ.

Revision identity (`git_sha`) is **provenance, not a matching condition**:
candidate and baseline are expected to run different commits, so a sha
difference is reported under `report["provenance"]` (both sides, sorted)
and never as a warning. What still warns: env/budget/config/eval-protocol
mismatches, and rows *spanning multiple revisions within one side*
(append-mode mixing of treatments).

**NO thresholds are defined yet** — deltas are reported for human judgment
only; there is no automatic pass/fail. A `--smoke` run validates the
pipeline only and does **not** demonstrate learning.
