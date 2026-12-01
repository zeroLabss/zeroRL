"""Training + evaluation execution for the algorithm-performance benchmark.

Runs the PPO rollout/update cycle by driving ``BaseTrain.rollout_phase()``
and the ``update_weights`` callable directly under ``PhaseProfiler`` — the
approved deviation from ``BaseTrain.train()``, because ``train()`` only
prints ``PhaseMetrics`` to stderr and its eval cadence (``evals`` kwarg) is
not checkpoint-configurable for a learning curve.

Side-effect checklist vs ``BaseTrain.train()`` (zerorl/helpers/train.py:211+):

- ``profiler = PhaseProfiler(config, is_cuda=...)`` with
  ``start_phase()`` -> ``track("rollout")`` -> ``track("update")`` ->
  ``end_phase()`` pairing .............. REPLICATED (always, profile=True)
- ``state, _ = env.reset(seed=trainer.seeds)`` then
  ``trainer.state = as_tensor(...)`` ... REPLICATED (seeded initialisation)
- ``buffer.size < require_buffer_size`` gate -> EmptyBufferError  REPLICATED
- ``update_weights(agent, buffer, scheduler, optimizer, algo_config)``
  (scheduler steps inside ppo_func) .... REPLICATED
- ``buffer.clear()`` after each update .. REPLICATED (after the optional
  checkpoint eval, matching train()'s ordering where eval precedes clear)
- ``env.close()`` at the end ............ REPLICATED (in ``finally``)
- ``_log_profile_metrics`` stderr print  OMITTED — PhaseMetrics are summed
  into the JSONL row instead; printing adds noise, not data.
- ``create_logger`` + ``log(metrics, step)``  OMITTED — the JSONL row is
  the result sink (no wandb/tensorboard in a regression benchmark).
- ``_should_evals`` cadence + built-in
  ``evaluate_policy(self.env, ...)`` .... REPLACED by explicit checkpoint
  evals on a plain env id with fixed eval seeds, timed separately so eval
  time never enters rollout/update totals (train()'s eval also runs after
  ``end_phase()``, so its timing is likewise excluded).
- debug weight-change check ............. OMITTED (debug=False by design).
- ``save()`` if save_model .............. OMITTED — the benchmark persists
  metrics, not checkpoints (no files outside results/).
"""

from __future__ import annotations

import time
from typing import Any

import torch

from benchmarks.algorithm_performance.config import RunSpec
from benchmarks.algorithm_performance.metrics import learning_metrics
from zerorl.algorithms.ppo.easy_ppo import easy_train_ppo
from zerorl.errors import EmptyBufferError
from zerorl.functions import evaluate_policy
from zerorl.logger import PhaseProfiler


def _sync(device: torch.device) -> None:
    """CUDA synchronize around timed regions (no-op on CPU)."""
    if str(device).startswith("cuda"):
        torch.cuda.synchronize()


def _evaluate(spec: RunSpec, agent, normalizer, device: torch.device,
              eval_seeds: list[int]) -> tuple[dict[str, Any], float]:
    """One checkpoint eval on a SEPARATE env (evaluate_policy builds a
    fresh vectorized env from the env id), fixed seeds, ``update=False``.
    Returns (result, elapsed_seconds) with CUDA synced around the clock."""
    _sync(device)
    t0 = time.perf_counter()
    result = evaluate_policy(spec.env_id, agent, eval_seeds, normalizer,
                             False, device)
    _sync(device)
    return result, time.perf_counter() - t0


def run_single(spec: RunSpec) -> dict[str, Any]:
    """Train one seed and return row payload (checkpoints/metrics/config).

    Evaluation happens at transitions==0 (pre-training anchor), every
    ``resolved_eval_every_updates`` updates, and at the final update.
    Eval interactions are NOT counted toward the training budget.
    Raises on failure; the driver records a "failed" row.
    """
    config = spec.train_config()
    algo_config = spec.algo_config()
    trainer = easy_train_ppo(spec.env_id, config, algo_config, seed=spec.seed)
    device = config.device
    eval_seeds = spec.eval_seeds
    is_cuda = str(device).startswith("cuda")
    profiler = PhaseProfiler(config, is_cuda=is_cuda)

    totals = {"rollout_ms": 0.0, "update_ms": 0.0, "total_ms": 0.0,
              "eval_seconds": 0.0}
    vram_peak_gb = 0.0
    ram_mb = 0.0
    checkpoints: list[dict[str, Any]] = []
    eval_every = spec.resolved_eval_every_updates
    loss_sums: dict[str, float] = {}
    loss_count = 0

    def record_eval(update_index: int) -> None:
        result, elapsed = _evaluate(spec, trainer.agent, trainer.normalizer,
                                    device, eval_seeds)
        totals["eval_seconds"] += elapsed
        checkpoints.append({
            "update": update_index,               # -1 = pre-training
            "transitions": (update_index + 1) * spec.transitions_per_update,
            "mean_return": result["mean"],
            "std_return": result["std"],
            "returns": result["returns"],
            "eval_seconds": elapsed,
        })

    wall_t0 = time.perf_counter()
    try:
        # REPLICATED: seeded state initialisation (train():225-226).
        state, _ = trainer.env.reset(seed=trainer.seeds)
        trainer.state = torch.as_tensor(state, dtype=torch.float32,
                                        device=device)

        record_eval(-1)  # pre-training anchor at 0 transitions

        for step in range(config.num_update):
            profiler.start_phase()

            with profiler.track("rollout"):
                trainer.rollout_phase()

            if trainer.buffer.size < trainer.require_buffer_size:
                raise EmptyBufferError(trainer.buffer.size,
                                       trainer.require_buffer_size)

            with profiler.track("update"):
                update_out = trainer.update_weights(
                    agent=trainer.agent,
                    buffer=trainer.buffer,
                    scheduler=trainer.scheduler,
                    optimizer=trainer.optimizer,
                    algo_config=trainer.algo_config)
            # ppo_func returns final_metrics = per-key means over this
            # update's minibatch epochs; accumulate run-wide means.
            if isinstance(update_out, dict):
                loss_count += 1
                for k, v in update_out.items():
                    loss_sums[k] = loss_sums.get(k, 0.0) + float(v)

            m = profiler.end_phase()
            totals["rollout_ms"] += m.rollout_ms
            totals["update_ms"] += m.update_ms
            totals["total_ms"] += m.total_ms
            vram_peak_gb = max(vram_peak_gb, m.vram_peak_gb)
            ram_mb = max(ram_mb, m.ram_mb)

            # Checkpoint eval AFTER end_phase: eval time can never enter
            # the rollout/update totals.
            if (step + 1) % eval_every == 0 or step == config.num_update - 1:
                record_eval(step)

            trainer.buffer.clear()   # REPLICATED, matches train() ordering
    finally:
        trainer.env.close()         # REPLICATED

    wall_seconds = time.perf_counter() - wall_t0
    train_seconds = totals["total_ms"] / 1000.0
    rollout_seconds = totals["rollout_ms"] / 1000.0
    update_seconds = totals["update_ms"] / 1000.0
    actual = spec.transitions_actual

    return {
        "checkpoints": checkpoints,
        "metrics": {
            "learning": learning_metrics(checkpoints),
            "runtime": {
                "rollout_seconds": rollout_seconds,
                "update_seconds": update_seconds,
                # PhaseProfiler total (rollout+update+loop overhead);
                # excludes eval by construction.
                "train_seconds": train_seconds,
                "eval_seconds": totals["eval_seconds"],
                # Full wall clock of run_single (includes eval + init).
                "wall_seconds": wall_seconds,
                "fps": actual / train_seconds if train_seconds > 0 else 0.0,
                "vram_peak_gb": vram_peak_gb,
                "ram_mb": ram_mb,
            },
            # Mean per-key training losses over all updates (ppo keys:
            # loss/policy_loss/value_loss/entropy_loss).
            "losses": ({k: v / loss_count for k, v in loss_sums.items()}
                       if loss_count else {}),
        },
        "transitions": {
            "budget_requested": spec.budget,
            "actual": actual,
            "num_update": spec.num_update,
            "rollout_steps": spec.rollout_steps,
            "num_envs": spec.num_envs,
            "per_update": spec.transitions_per_update,
            "exact": actual == spec.budget,
            "note": "actual = num_update * rollout_steps * num_envs "
                    "(floor division) and may be < budget_requested",
        },
        "config": spec.to_dict(),
    }
