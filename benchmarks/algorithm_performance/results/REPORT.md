# Algorithm-performance benchmark report (PPO learning quality + runtime)

Generated: 2026-12-01 · budget 400,000 transitions · CPU only (`CUDA_VISIBLE_DEVICES=""`)

## Environment

| key | value |
| --- | --- |
| python | 3.11.14 |
| platform | Linux-5.15.167.4-microsoft-standard-WSL2-x86_64-with-glibc2.39 |
| processor | x86_64 |
| device | cpu |
| hostname | darrius |
| torch | 2.13.0+cu130 |
| torch_num_threads | 1 |
| cuda_available | false |
| gymnasium | 1.3.0 |
| mujoco | 3.12.0 |
| sb3 | 2.9.2 |
| torchrl | 0.14.1 |
| tensordict | 0.14.3 |
| git_sha | 3e54b6f91a1e5b146cd7d5bb73cc9ff379b8f3ca+dirty.2ebefca8 |

> CUDA is **unavailable on this box by design**: the dev GPU (GTX 1050 Ti, sm_61)
> is not supported by the installed torch build, so every run here is CPU-only and
> every command is prefixed with `CUDA_VISIBLE_DEVICES=""`. CI timings are not
> comparable to this box.

## Methodology (summary)

- Algorithm: zeroRL PPO (`easy_train_ppo` path via `benchmarks.algorithm_performance.run`).
- Budget: `--budget 400000` requested → **399,360 actual** (floor division:
  `num_update=195 × rollout_steps=2048 × num_envs=1`). Every row records
  `transitions.exact=false` with this note; no row claims an exact budget.
- Repetitions: **5 train seeds** (Pendulum-v1, seeds 0–4) and **3 train seeds**
  (Hopper-v5, seeds 0–2). Every statistic aggregates **all** ok rows — mean ± std,
  never best-of.
- Evaluation protocol (identical across all rows, enforced by `eval_protocol`):
  5 fixed eval seeds `[2684470948, 4091952314, 233227757, 3276785861, 3644269654]`
  (base 42), 5 episodes per checkpoint, deterministic actions, separate eval env,
  eval does **not** count toward budget and does not update the normalizer.
- Checkpoints: `eval_every_updates = max(1, num_update // 10) = 19` → **12
  checkpoints** spanning 0 → 399,360 transitions (verified identical in the prior
  baseline, so AUC is computed on the same cadence everywhere).
- Metrics: `final_return` = mean eval return at the last checkpoint (5 episodes);
  `auc_mean_return` = mean of the per-checkpoint mean returns (area under the
  learning curve, trapezoid-normalised by the metric helper); `metrics.losses`
  records `{loss, policy_loss, value_loss, entropy_loss}`.
- Throughput: `fps` from `metrics.runtime` (train wall time only; eval excluded).
- Hyperparameters: zeroRL `AlgoConfig` defaults, recorded verbatim per row —
  lr 3e-4 linear-decay-to-zero, gamma .99, gae_lambda .95, clip_eps .2,
  ent_coef .01, value_coef .5, epochs 10, batch 64, grad_clip .5, net [64,64],
  Adam eps 1e-5. No normalisation (`normalize=false`).
- **No thresholds are defined.** This is a report-only baseline: deltas are for
  human judgment, and `compare()` sets `"thresholds": None` by design.

## Pendulum-v1 — official 5-seed baseline @400k

`results/baseline_pendulumv1_400k.jsonl` (5 rows, all `status=ok`, sha `3e54b6f…`)

| metric | n | mean | std | min | max |
| --- | --- | --- | --- | --- | --- |
| `learning.final_return` | 5 | **−1328.91** | 23.95 | −1361.25 | −1297.42 |
| `learning.auc_mean_return` | 5 | **−1358.22** | 2.72 | −1361.97 | −1354.43 |

Per-seed `final_return`: `[-1319.4, −1361.2, −1341.3, −1297.4, −1325.2]`.

- **AUC is ~9× tighter than final return** (std 2.72 vs 23.95). At 400k the
  final-return sample sits on the pre-learning plateau (random ≈ −1365), so it is
  dominated by seed noise; AUC integrates the whole curve and is the more stable
  regression signal.
- Throughput: `fps 1201 ± 55` (range 1124–1253); `train_seconds 333.2`
  (318.6–355.2). Eval adds ~2.8 s total.

### Run-to-run reproducibility (seed 0, identical protocol, two invocations)

| run | `final_return` |
| --- | --- |
| CI command (`ci_pendulumv1_ppo.jsonl`) | −1319.3805 |
| baseline seed 0 (`baseline_pendulumv1_400k.jsonl`) | −1319.3805 |
| **absolute difference** | **0.000000** |

Two separate invocations of the same protocol produce **bit-identical** results.
All observed variation is therefore **between seeds, not between runs**.

### Cross-revision determinism

The regenerated baseline (sha `3e54b6f…`) and the prior baseline
(`baseline_pendulumv1_400k.prior64c5eb3.jsonl`, sha `64c5eb3…`) agree
**bit-identically on all 5 overlapping seeds**:

```
seed 0: −1319.3805 == −1319.3805     seed 3: −1297.4239 == −1297.4239
seed 1: −1361.2461 == −1361.2461     seed 4: −1325.2357 == −1325.2357
seed 2: −1341.2520 == −1341.2520
```

The intervening changes (benchmark provenance/compare work, `deploy.py` mypy fix)
have **zero effect on training** — the prior file can be used as an
independent confirmation of these numbers.

## Hopper-v5

- **Smoke** (`results/smoke_hopperv5.jsonl`, 1 row): 4,096 transitions,
  9 checkpoints, `final_return=48.18`, `status=ok`. Pipeline check only —
  **not evidence of learning** (the runner prints this caveat explicitly).
- **Baseline @400k** (`results/baseline_hopperv5_400k.jsonl`, 3 rows, all
  `status=ok`, sha `3e54b6f…`):

| metric | n | mean | std | min | max |
| --- | --- | --- | --- | --- | --- |
| `learning.final_return` | 3 | **378.90** | 31.07 | 345.70 | 407.28 |
| `learning.auc_mean_return` | 3 | **326.34** | 28.22 | 294.11 | 346.60 |

  Per-seed `final_return`: `[345.7, 407.3, 383.7]`; per-seed
  `auc_mean_return`: `[338.3, 346.6, 294.1]`.
  Throughput: `fps 1066 ± 46` (1028–1117); `train_seconds 375.3`
  (357.6–388.3). Budget/ckpt identical to Pendulum (399,360 actual, 12
  checkpoints).

  Unlike Pendulum, Hopper **does** learn inside the 400k budget (returns rise
  well above the ~−1365-class random floor of Pendulum and above the smoke's
  48.18 at 4k transitions), so here final return and AUC carry similar spread
  (31.07 vs 28.22) rather than the 9× gap seen on Pendulum.

## Findings (computed from the data)

- Pendulum @400k, 5 seeds: final_return **−1328.91 ± 23.95**; AUC
  **−1358.22 ± 2.72**. Both are consistent with the pre-onset plateau — 400k
  transitions do not reach the learning onset seen at ~250–300k in longer runs.
- Run-to-run variance at fixed seed is **0.00** (bit-identical); the entire
  ±23.95 spread is genuine seed-to-seed variance.
- Cross-revision training determinism holds exactly (5/5 seeds bit-identical).
- Throughput Pendulum: 1201 ± 55 fps (1 thread, CPU).
- Hopper @400k, 3 seeds: final_return **378.90 ± 31.07**; AUC
  **326.34 ± 28.22**. Learning is visible within budget (smoke 4k → 48.18,
  400k → ~379), so Hopper is the informative learning-quality cell and
  Pendulum@400k the plateau/noise cell.
- Hopper throughput 1066 ± 46 fps vs Pendulum 1201 ± 55 fps (1 thread, CPU) —
  ~11% slower on the higher-dimensional Hopper dynamics; both are
  single-threaded CPU figures and must not be read as GPU performance.
- Metric guidance: use `auc_mean_return` as the primary regression signal on
  plateaued cells (Pendulum: std 2.72 vs 23.95); on learning cells (Hopper)
  final return is equally informative.

## Data integrity

| file | rows | ok | failed | seeds | `metrics.losses` | sha |
| --- | --- | --- | --- | --- | --- | --- |
| `ci_pendulumv1_ppo.jsonl` | 1 | 1 | 0 | [0] | yes | `3e54b6f…+dirty.2ebefca8` |
| `baseline_pendulumv1_400k.jsonl` | 5 | 5 | 0 | 0–4 | yes | `3e54b6f…+dirty.{2ebefca8,768f8f3c}` |
| `baseline_pendulumv1_400k.prior64c5eb3.jsonl` | 5 | 5 | 0 | 0–4 | **no** (older schema) | `64c5eb3…` |
| `smoke_hopperv5.jsonl` | 1 | 1 | 0 | [0] | yes | `3e54b6f…+dirty.2ebefca8` |
| `baseline_hopperv5_400k.jsonl` | 3 | 3 | 0 | 0–2 | yes | `3e54b6f…+dirty.{768f8f3c,43139634}` |

- **No failed rows anywhere** in this campaign; no duplicate seeds within a file.
- All rows record `transitions.exact=false` (399,360 of 400,000) — the budget is
  floored to whole updates by design, documented in the row itself.
- The prior baseline predates `metrics.losses` capture: its rows have
  `learning`/`runtime` only. Do not join `losses` across that file boundary.
- **Working-tree straddle (detected, benign):** three distinct dirty
  fingerprints appear across this campaign — `+dirty.2ebefca8` (CI +
  Pendulum seeds 0–2), `+dirty.768f8f3c` (Pendulum seeds 3–4, smoke,
  Hopper seed 0), `+dirty.43139634` (Hopper seeds 1–2) — because the
  working tree was edited *during* the run (a `compare.py` bug fix and this
  report file). `compare()` therefore correctly reports each side as
  spanning 2 revisions. The edits were benchmark-side only and provably did
  not affect training: Pendulum seeds 3–4 remain **bit-identical** to the
  prior baseline recorded at sha `64c5eb3`. Lesson: avoid editing the tree
  during a campaign, or expect this (informational) warning.
- Provenance: `git_sha` is **content-fingerprinted** when the tree is dirty
  (`+dirty.<8-hex>`), so two runs with different uncommitted edits on the same
  HEAD record *different* identities. Cross-side sha difference is reported
  under `provenance` (never a warning); only **mixing revisions within one side**
  warns.

## Appendix — protocol (from a result row)

| key | value |
| --- | --- |
| algorithm | ppo |
| env_id | Pendulum-v1 |
| budget | 400000 (actual 399360, exact=false) |
| rollout_steps | 2048 |
| num_envs | 1 |
| num_update | 195 |
| eval_episodes | 5 |
| eval_every_updates | 19 (derived: `max(1, num_update // 10)`) |
| eval_seeds | [2684470948, 4091952314, 233227757, 3276785861, 3644269654] |
| eval_seed_base | 42 |
| deterministic | true |
| separate_env | true |
| counts_toward_budget | false |
| normalizer_update | false |
| device | cpu |
| normalize | false |
| threads | 1 |
| smoke | false |
| lr | 3e-4 (linear decay to 0) |
| gamma | 0.99 |
| gae_lambda | 0.95 |
| clip_eps | 0.2 |
| ent_coef | 0.01 |
| value_coef | 0.5 |
| epochs | 10 |
| batch_size | 64 |
| grad_clip | 0.5 |
| net_arch | [64, 64] |
| optimizer | Adam, eps 1e-5, linear_decay_to_zero |
| schema_version | 1 |

---
See `README.md` (reproduction), `compare.py` (report-only comparison, no
thresholds), `results/*.jsonl` (raw data).
