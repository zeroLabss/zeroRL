"""Learning + runtime metrics for the algorithm-performance benchmark.

Pure aggregation over recorded rows/checkpoints. Reuses
``benchmarks.scalability.scaling_metrics.summary_stats`` (mean/std over ALL
seeds — never best-of).
"""

from __future__ import annotations

from typing import Any, Sequence

from benchmarks.scalability.scaling_metrics import summary_stats

# Scalar metrics aggregated across seeds (key path inside a result row).
LEARNING_KEYS = ("final_return", "final_return_std", "auc_mean_return")
RUNTIME_KEYS = (
    "rollout_seconds",
    "update_seconds",
    "train_seconds",
    "eval_seconds",
    "wall_seconds",
    "fps",
    "vram_peak_gb",
    "ram_mb",
)


def _trapz(ys: Sequence[float], xs: Sequence[float]) -> float:
    """Trapezoidal integral; numpy>=2 renamed trapz -> trapezoid."""
    try:
        from numpy import trapezoid  # numpy >= 2.0
    except ImportError:  # pragma: no cover
        from numpy import trapz as trapezoid  # type: ignore[no-redef]  # numpy<2 fallback
    return float(trapezoid(ys, xs))


def learning_metrics(checkpoints: Sequence[dict[str, Any]]) -> dict[str, Any]:
    """Summarize an eval-return curve recorded at env-step checkpoints.

    Args:
        checkpoints: entries with ``transitions`` (x) and ``mean_return`` /
            ``std_return`` (y). The first entry must be the pre-training
            eval at ``transitions == 0`` so the AUC has an anchor.

    Returns initial/final return, AUC over env-steps (raw and normalized
    to mean return over the measured span). ``final_return_std`` is the
    across-eval-seed std of the FINAL checkpoint (0.0 for 1 episode).
    """
    if not checkpoints:
        raise ValueError("learning_metrics requires at least one checkpoint")
    xs = [float(c["transitions"]) for c in checkpoints]
    ys = [float(c["mean_return"]) for c in checkpoints]
    span = xs[-1] - xs[0]
    auc = _trapz(ys, xs)
    return {
        "initial_return": ys[0],
        "final_return": ys[-1],
        "final_return_std": float(checkpoints[-1]["std_return"]),
        "final_returns": list(checkpoints[-1]["returns"]),
        "auc_return": auc,
        # AUC normalized by the measured env-step span: interpretable as the
        # time-average eval return over training progress.
        "auc_mean_return": auc / span if span > 0 else ys[-1],
        "n_checkpoints": len(checkpoints),
        "first_checkpoint_transitions": xs[0],
        "last_checkpoint_transitions": xs[-1],
    }


def aggregate_rows(rows: Sequence[dict[str, Any]]) -> dict[str, Any]:
    """Aggregate result rows of one (env, budget, config, eval protocol)
    cell across seeds using ``summary_stats`` over ALL ok runs.

    Failed rows are counted, never silently dropped: ``n_ok``/``n_total``
    plus the failing seeds are reported.
    """
    ok = [r for r in rows if r.get("status") == "ok"]
    failed_seeds = [r.get("seed") for r in rows if r.get("status") != "ok"]
    out: dict[str, Any] = {
        "n_ok": len(ok),
        "n_total": len(rows),
        "failed_seeds": failed_seeds,
        "seeds": [r.get("seed") for r in ok],
    }
    if not ok:
        return out
    out["transitions_actual"] = summary_stats(
        r["transitions"]["actual"] for r in ok
    )
    learning: dict[str, Any] = {}
    for key in LEARNING_KEYS:
        learning[key] = summary_stats(r["metrics"]["learning"][key] for r in ok)
    runtime: dict[str, Any] = {}
    for key in RUNTIME_KEYS:
        runtime[key] = summary_stats(r["metrics"]["runtime"][key] for r in ok)
    out["learning"] = learning
    out["runtime"] = runtime
    return out
