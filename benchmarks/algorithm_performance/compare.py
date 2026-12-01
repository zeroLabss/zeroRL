"""Baseline comparison: REPORT differences, never fail on them.

There are deliberately NO thresholds here — a candidate revision is judged
by a human reading the reported deltas under matched conditions (same env,
budget, config, seeds, eval protocol). Mismatches are surfaced as warnings,
not raised as errors.

Revision identity (git_sha) is PROVENANCE, not a matching condition: a
candidate revision is expected to differ from the baseline — that difference
is reported under "provenance", never as a mismatch warning. What still
gates comparability: env, budget, config, eval protocol, and rows SPANNING
multiple revisions within one side (appended across code changes mix
treatments inside a single summary_stats distribution).
"""

from __future__ import annotations

import json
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


def _condition_key(value: Any) -> str:
    """Hashable, order-insensitive representation for set comparison.

    ``eval_seeds`` is a list and ``config`` a dict — putting them straight
    into a set raised TypeError on every real row.
    """
    try:
        return json.dumps(value, sort_keys=True, default=str)
    except TypeError:  # pragma: no cover - non-JSON scalar fallback
        return str(value)


def _revision_set(rows: Sequence[dict]) -> list[str]:
    """Sorted unique git_sha values across all rows (incl. failed)."""
    return sorted({r["git_sha"] for r in rows if r.get("git_sha")})


def _config_condition(value: Any) -> Any:
    """Config with per-repetition fields stripped before set comparison.

    ``seed`` varies across rows of one campaign BY DESIGN (a campaign is
    N seeds of one treatment). Including it made the config check report
    a mismatch whenever a single-seed candidate was compared against a
    multi-seed baseline — real rows: CI seed 0 vs official seeds 0-4,
    every hyperparameter identical, yet "deltas are not apples-to-apples"
    fired. Seed-set differences are surfaced separately in
    _matched_conditions.
    """
    if isinstance(value, dict):
        return {k: v for k, v in value.items() if k != "seed"}
    return value


def _matched_conditions(candidate: Sequence[dict],
                        baseline: Sequence[dict]) -> list[str]:
    """Warnings when the two sets were not run under matched conditions.

    git_sha is deliberately NOT a cross-set condition (see module
    docstring); only revision MIXING within one side warns.
    """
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
        ("config", lambda r: _config_condition(r.get("config"))),
    ):
        c_items = [getter(r) for r in ok_c]
        b_items = [getter(r) for r in ok_b]
        c_keys = {_condition_key(v) for v in c_items}
        b_keys = {_condition_key(v) for v in b_items}
        if c_keys and b_keys and c_keys != b_keys:
            warnings.append(
                f"{field} differs between candidate "
                f"{sorted({str(v) for v in c_items})} and baseline "
                f"{sorted({str(v) for v in b_items})} — deltas are not "
                "apples-to-apples"
            )
    # Repetition-dimension mismatch: deliberately kept OUT of `config`
    # (see _config_condition) but still a real condition — a 1-seed
    # candidate vs a 5-seed baseline has incomparable dispersion.
    c_seeds = sorted({r["seed"] for r in ok_c if r.get("seed") is not None})
    b_seeds = sorted({r["seed"] for r in ok_b if r.get("seed") is not None})
    if c_seeds and b_seeds and c_seeds != b_seeds:
        warnings.append(
            f"seeds differ between candidate {c_seeds} and baseline "
            f"{b_seeds} — repetition counts differ "
            f"(n={len(ok_c)} vs n={len(ok_b)}); std not comparable"
        )
    # Revision MIXING within one side: the only git_sha defect that does
    # break attribution. Cross-side sha difference is provenance (below).
    for side, rows in (("candidate", ok_c), ("baseline", ok_b)):
        shas = _revision_set(rows)
        if len(shas) > 1:
            warnings.append(
                f"{side} rows span {len(shas)} revisions: {shas} — rows were "
                "appended across code changes; summary stats mix treatments"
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
        # Provenance: which revisions produced each side. Expected to
        # differ — never a warning (see module docstring).
        "provenance": {
            "candidate": _revision_set(candidate),
            "baseline": _revision_set(baseline),
        },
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
