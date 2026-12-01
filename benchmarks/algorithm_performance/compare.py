"""Baseline comparison: REPORT differences, never fail on them.

There are deliberately NO thresholds here — a candidate revision is judged
by a human reading the reported deltas under matched conditions (same env,
budget, config, seeds, eval protocol). Mismatches are surfaced as warnings,
not raised as errors.
"""

from __future__ import annotations

from typing import Any, Sequence

from benchmarks.scalability.scaling_metrics import summary_stats

COMPARE_KEYS = (
    ("learning", "final_return"),
    ("learning", "auc_mean_return"),
    ("runtime", "rollout_seconds"),
    ("runtime", "update_seconds"),
    ("runtime", "train_seconds"),
    ("runtime", "fps"),
)


def _matched_conditions(candidate: Sequence[dict],
                        baseline: Sequence[dict]) -> list[str]:
    """Warnings when the two sets were not run under matched conditions."""
    warnings: list[str] = []
    ok_c = [r for r in candidate if r.get("status") == "ok"]
    ok_b = [r for r in baseline if r.get("status") == "ok"]
    if not ok_c:
        warnings.append("candidate has no ok rows")
    if not ok_b:
        warnings.append("baseline has no ok rows")
    for field, getter in (
        ("env_id", lambda r: r.get("env_id")),
        ("algorithm", lambda r: r.get("algorithm")),
        ("budget_requested",
         lambda r: r.get("transitions", {}).get("budget_requested")),
        ("actual_transitions",
         lambda r: r.get("transitions", {}).get("actual")),
        ("eval_seeds", lambda r: r.get("eval_seeds")),
        ("config", lambda r: r.get("config")),
        ("git_sha", lambda r: r.get("git_sha")),
    ):
        c_vals = {getter(r) for r in ok_c}
        b_vals = {getter(r) for r in ok_b}
        if c_vals and b_vals and c_vals != b_vals:
            warnings.append(
                f"{field} differs between candidate {sorted(map(str, c_vals))} "
                f"and baseline {sorted(map(str, b_vals))} — deltas are not "
                "apples-to-apples"
            )
    return warnings


def compare(candidate: Sequence[dict], baseline: Sequence[dict]) -> dict[str, Any]:
    """Compare two sets of result rows; returns a report dict.

    Pure reporting: never raises on content, defines no pass/fail threshold.
    """
    report: dict[str, Any] = {
        "thresholds": None,          # NO thresholds are defined (by design)
        "n_candidate": len(candidate),
        "n_baseline": len(baseline),
        "warnings": _matched_conditions(candidate, baseline),
        "metrics": {},
    }
    ok_c = [r for r in candidate if r.get("status") == "ok"]
    ok_b = [r for r in baseline if r.get("status") == "ok"]
    for group, key in COMPARE_KEYS:
        try:
            c_vals = [r["metrics"][group][key] for r in ok_c]
            b_vals = [r["metrics"][group][key] for r in ok_b]
            if not c_vals or not b_vals:
                continue
            c_stats = summary_stats(c_vals)
            b_stats = summary_stats(b_vals)
            delta = c_stats["mean"] - b_stats["mean"]
            pct = (100.0 * delta / abs(b_stats["mean"])
                   if b_stats["mean"] != 0 else None)
            report["metrics"][f"{group}.{key}"] = {
                "candidate": c_stats,
                "baseline": b_stats,
                "delta_mean": delta,
                "pct_change": pct,
            }
        except Exception as exc:  # report, never fail
            report["metrics"][f"{group}.{key}"] = {"error": repr(exc)}
    return report
