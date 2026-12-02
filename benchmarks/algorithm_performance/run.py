"""CLI driver for the zeroRL PPO learning-quality/runtime benchmark.

Examples
--------
Smoke (tiny budget, 1 seed — pipeline validation ONLY, not evidence of
learning)::

    CUDA_VISIBLE_DEVICES="" uv run python -m benchmarks.algorithm_performance.run \\
        --smoke --env Pendulum-v1 --seeds 0 --device cpu

Real campaign (no source edits needed to reproduce)::

    CUDA_VISIBLE_DEVICES="" uv run python -m benchmarks.algorithm_performance.run \\
        --env Hopper-v5 --seed-range 0 3 --budget 262144 --eval-episodes 10 \\
        --device cpu --output benchmarks/algorithm_performance/results/hopper_ppo.jsonl

Compare a candidate revision against a reference JSONL (report-only)::

    ... --baseline benchmarks/algorithm_performance/results/hopper_ppo_ref.jsonl
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from benchmarks.algorithm_performance.compare import compare
from benchmarks.algorithm_performance.config import ENV_IDS, RunSpec
from benchmarks.algorithm_performance.execution import run_single
from benchmarks.algorithm_performance.metrics import aggregate_rows
from benchmarks.algorithm_performance.schema import (
    append_row,
    env_slug,
    load_rows,
    make_row,
)

DEFAULT_OUT_DIR = Path("benchmarks/algorithm_performance/results")

# Smoke budget: 8 updates x 512 transitions on Pendulum — fast, exercises
# the full train+eval+JSONL path. NEVER interpret as learning evidence.
SMOKE = {"budget": 4096, "rollout_steps": 512, "eval_episodes": 2}


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="python -m benchmarks.algorithm_performance.run",
        description="zeroRL PPO learning-quality + runtime regression benchmark",
    )
    p.add_argument("--algorithm", choices=["ppo"], default="ppo")
    p.add_argument("--env", choices=list(ENV_IDS), default="Pendulum-v1")
    seeds = p.add_mutually_exclusive_group()
    seeds.add_argument("--seeds", type=int, nargs="+", default=None,
                       help="explicit train seeds, e.g. --seeds 0 1 2")
    seeds.add_argument("--seed-range", type=int, nargs=2, metavar=("START", "STOP"),
                       default=None,
                       help="train seeds START..STOP-1 (python range semantics)")
    p.add_argument("--budget", type=int, default=100_000,
                   help="requested training transitions (actual = budget // "
                        "(rollout_steps*num_envs) * rollout_steps*num_envs)")
    p.add_argument("--rollout-steps", type=int, default=2048)
    p.add_argument("--num-envs", type=int, default=1)
    p.add_argument("--eval-episodes", type=int, default=5,
                   help="fixed eval episodes per checkpoint (one per eval seed)")
    p.add_argument("--eval-every", type=int, default=None, metavar="UPDATES",
                   help="checkpoint cadence in updates "
                        "(default: max(1, num_update // 10))")
    p.add_argument("--device", default="cpu")
    p.add_argument("--threads", type=int, default=1,
                   help="torch intra-op threads (recorded in every row)")
    p.add_argument("--normalize", action="store_true",
                   help="enable observation normalization (NormMeanStd)")
    p.add_argument("--smoke", action="store_true",
                   help="tiny budget pipeline check; NOT evidence of learning")
    p.add_argument("--output", type=Path, default=None,
                   help=f"JSONL path (default: <{DEFAULT_OUT_DIR}/"
                        "<env>_ppo.jsonl)")
    p.add_argument("--baseline", type=Path, default=None,
                   help="compare against this reference JSONL and print a "
                        "report (no thresholds, never fails on deltas)")
    return p


def resolve_seeds(args: argparse.Namespace) -> list[int]:
    if args.seeds is not None:
        return list(args.seeds)
    if args.seed_range is not None:
        start, stop = args.seed_range
        if stop <= start:
            raise SystemExit("--seed-range requires STOP > START")
        return list(range(start, stop))
    return [0]


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    seeds = resolve_seeds(args)

    budget, rollout = args.budget, args.rollout_steps
    eval_episodes = args.eval_episodes
    if args.smoke:
        budget = SMOKE["budget"]
        rollout = SMOKE["rollout_steps"]
        eval_episodes = SMOKE["eval_episodes"]

    # Thread control BEFORE torch work; recorded via environment_info.
    import torch
    torch.set_num_threads(args.threads)

    out = args.output or DEFAULT_OUT_DIR / f"{env_slug(args.env)}_{args.algorithm}.jsonl"

    # Fail fast on config errors (budget below one update, bad env, ...)
    # before any run starts; only `seed` varies inside the loop.
    RunSpec(env_id=args.env, seed=seeds[0], budget=budget, rollout_steps=rollout,
            num_envs=args.num_envs, eval_episodes=eval_episodes,
            eval_every_updates=args.eval_every, device=args.device,
            normalize=args.normalize, threads=args.threads, smoke=args.smoke)

    rows = []
    for seed in seeds:
        spec = RunSpec(
            algorithm=args.algorithm,
            env_id=args.env,
            seed=seed,
            budget=budget,
            rollout_steps=rollout,
            num_envs=args.num_envs,
            eval_episodes=eval_episodes,
            eval_every_updates=args.eval_every,
            device=args.device,
            normalize=args.normalize,
            threads=args.threads,
            smoke=args.smoke,
        )
        try:
            payload = run_single(spec)
            row = make_row(
                algorithm=spec.algorithm,
                env_id=spec.env_id,
                seed=seed,
                eval_seeds=spec.eval_seeds,
                status="ok",
                transitions=payload["transitions"],
                checkpoints=payload["checkpoints"],
                metrics=payload["metrics"],
                config=payload["config"],
                device=args.device,
            )
        except Exception as exc:  # failed runs are recorded, never dropped
            row = make_row(
                algorithm=spec.algorithm,
                env_id=spec.env_id,
                seed=seed,
                eval_seeds=spec.eval_seeds,
                status="failed",
                error=f"{type(exc).__name__}: {exc}",
                transitions={"budget_requested": budget, "actual": 0},
                checkpoints=[],
                metrics={"learning": {}, "runtime": {}},
                config=spec.to_dict(),
                device=args.device,
            )
        append_row(out, row)
        rows.append(row)
        if row["status"] == "ok":
            lr = row["metrics"]["learning"]
            rt = row["metrics"]["runtime"]
            print(f"[seed {seed}] ok  final_return={lr['final_return']:.3f} "
                  f"auc_mean={lr['auc_mean_return']:.3f} "
                  f"transitions={row['transitions']['actual']} "
                  f"train_s={rt['train_seconds']:.1f} "
                  f"eval_s={rt['eval_seconds']:.1f}")
        else:
            print(f"[seed {seed}] FAILED: {row['error']}", file=sys.stderr)

    agg = aggregate_rows(rows)
    print(f"wrote {len(rows)} row(s) -> {out}")
    print("aggregate:", json.dumps(agg, indent=2, default=str))

    if args.baseline is not None:
        baseline_rows = load_rows(args.baseline)
        report = compare(rows, baseline_rows)
        print(f"baseline comparison vs {args.baseline} "
              "(report-only, no thresholds):")
        print(json.dumps(report, indent=2, default=str))

    if args.smoke:
        print("SMOKE RUN: validates the pipeline only — do NOT read it as "
              "evidence of learning.")
    return 0 if agg["n_ok"] > 0 else 1


if __name__ == "__main__":
    sys.exit(main())
