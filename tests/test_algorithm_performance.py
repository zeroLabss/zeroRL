"""Unit tests for benchmarks.algorithm_performance.compare.

Covers the provenance-vs-matching split: revision identity (git_sha) is
reported under "provenance" but is NOT a mismatch condition, while env/
budget/config/eval-protocol mismatches still warn, and rows SPANNING
multiple revisions within one side are flagged. Also regression-covers
the unhashable-list crash (eval_seeds/config in set comprehensions).
"""

from __future__ import annotations

from benchmarks.algorithm_performance.compare import (
    _matched_conditions,
    compare,
)


def _row(
    *,
    sha: str = "aaaa111",
    seed: int = 0,
    env_id: str = "Pendulum-v1",
    budget: int = 400_000,
    actual: int = 399_360,
    eval_seeds: list[int] | None = None,
    config: dict | None = None,
    status: str = "ok",
    final_return: float = -1300.0,
) -> dict:
    """Minimal ok/failed row shaped like make_row() output."""
    return {
        "status": status,
        "env_id": env_id,
        "algorithm": "ppo",
        "seed": seed,
        "eval_seeds": [42, 43] if eval_seeds is None else eval_seeds,
        "git_sha": sha,
        "transitions": {"budget_requested": budget, "actual": actual},
        "config": {"lr": 3e-4, "seed": seed} if config is None else config,
        "metrics": {
            "learning": {"final_return": final_return,
                         "auc_mean_return": -1320.0},
            "runtime": {"rollout_seconds": 1.0, "update_seconds": 2.0,
                        "train_seconds": 3.0, "fps": 100.0},
        },
    }


def test_revision_difference_is_provenance_not_warning() -> None:
    """The core contract: candidate vs baseline sha differ BY DESIGN."""
    cand = [_row(sha="d29d9a3xxx", seed=s) for s in range(3)]
    base = [_row(sha="64c5eb3yyy", seed=s) for s in range(3)]
    report = compare(cand, base)
    assert report["warnings"] == []
    assert report["provenance"] == {
        "candidate": ["d29d9a3xxx"],
        "baseline": ["64c5eb3yyy"],
    }


def test_provenance_includes_failed_rows_and_dirty_suffix() -> None:
    cand = [_row(sha="abc+dirty"), _row(sha="abc+dirty", status="failed")]
    base = [_row(sha="def")]
    report = compare(cand, base)
    assert report["provenance"]["candidate"] == ["abc+dirty"]
    assert report["provenance"]["baseline"] == ["def"]


def test_eval_protocol_mismatch_still_warns() -> None:
    cand = [_row(eval_seeds=[1, 2])]
    base = [_row(eval_seeds=[42, 43])]
    warnings = _matched_conditions(cand, base)
    assert any(w.startswith("eval_seeds differs") for w in warnings)


def test_config_mismatch_still_warns() -> None:
    cand = [_row(config={"lr": 1e-4, "seed": 0})]
    base = [_row(config={"lr": 3e-4, "seed": 0})]
    warnings = _matched_conditions(cand, base)
    assert any(w.startswith("config differs") for w in warnings)


def test_budget_and_env_mismatch_still_warns() -> None:
    # cand env-set {Pendulum-v1} vs base {Pendulum-v1, Hopper-v5} -> differ.
    cand = [_row(budget=200_000, actual=199_680), _row()]
    base = [_row(budget=400_000), _row(budget=400_000, env_id="Hopper-v5")]
    warnings = _matched_conditions(cand, base)
    assert any(w.startswith("budget_requested differs") for w in warnings)
    assert any(w.startswith("actual_transitions differs") for w in warnings)
    assert any(w.startswith("env_id differs") for w in warnings)


def test_rows_spanning_revisions_within_one_side_warn() -> None:
    """Append-mode mixing: one file, two revisions = broken attribution."""
    cand = [_row(sha="aaaa111"), _row(sha="bbbb222", seed=1)]
    base = [_row(sha="64c5eb3"), _row(sha="64c5eb3", seed=1)]
    warnings = _matched_conditions(cand, base)
    assert any(w.startswith("candidate rows span 2 revisions") for w in warnings)
    assert not any(w.startswith("baseline rows span") for w in warnings)
    # ...and the sha difference itself (cross-side) still emits nothing.
    assert not any("apples-to-apples" in w and "git_sha" in w
                   for w in warnings)


def test_condition_mismatch_does_not_crash_on_real_row_types() -> None:
    """Regression: eval_seeds (list) / config (dict) used to raise
    TypeError: unhashable type inside set comprehensions."""
    cand = [_row(eval_seeds=[1, 2], config={"lr": 3e-4, "seed": 0})]
    base = [_row(eval_seeds=[42, 43], config={"lr": 3e-4, "seed": 0})]
    report = compare(cand, base)
    assert any(w.startswith("eval_seeds differs") for w in report["warnings"])


def test_ok_row_metrics_aggregate_with_provenance() -> None:
    """End-to-end report shape: provenance + metrics, thresholds=None."""
    cand = [_row(sha="c1", final_return=-1200.0)]
    base = [_row(sha="b1", final_return=-1300.0)]
    report = compare(cand, base)
    assert report["thresholds"] is None
    assert report["n_candidate"] == report["n_baseline"] == 1
    entry = report["metrics"]["learning.final_return"]
    assert entry["delta_mean"] == 100.0
    assert entry["pct_change"] > 0


def test_distinct_dirty_fingerprints_warn_within_side() -> None:
    """Content-fingerprinted dirty rows: same HEAD, different uncommitted
    edits -> distinct sha strings -> the mixed-revision warning fires
    (a bare '+dirty' would collapse and silently bypass the check)."""
    cand = [_row(sha="abc123+dirty.aaaa1111"),
            _row(sha="abc123+dirty.bbbb2222", seed=1)]
    base = [_row(sha="def456"), _row(sha="def456", seed=1)]
    warnings = _matched_conditions(cand, base)
    assert any(w.startswith("candidate rows span 2 revisions") for w in warnings)
    assert not any(w.startswith("baseline rows span") for w in warnings)


def test_identical_dirty_fingerprint_does_not_warn() -> None:
    """Same dirty state twice (e.g. two seeds of one invocation) is ONE
    treatment — pooling is correct, no warning."""
    cand = [_row(sha="abc123+dirty.aaaa1111"),
            _row(sha="abc123+dirty.aaaa1111", seed=1)]
    base = [_row(sha="def456"), _row(sha="def456", seed=1)]
    warnings = _matched_conditions(cand, base)
    assert not any("span" in w for w in warnings)


def test_git_sha_dirty_fingerprint_format() -> str | None:
    """git_sha() on a dirty tree must carry a content fingerprint, not a
    bare '+dirty' (stability + format; clean trees record the plain sha)."""
    from benchmarks.scalability.results_schema import git_sha

    a, b = git_sha(), git_sha()
    assert a == b, "same tree state must fingerprint identically"
    if "+dirty" in a:
        prefix, fp = a.split("+dirty", 1)
        assert len(prefix) == 40 and prefix.isalnum()  # 40-hex HEAD
        assert fp.startswith(".") and len(fp) == 1 + 8, a
    return None


def test_config_ignores_seed_but_seed_set_still_warns() -> None:
    """Real-data regression: CI runs seed 0, official baseline seeds 0-4.
    `seed` lives inside config and varies by design across one campaign's
    rows, so the config check fired a false 'deltas are not
    apples-to-apples' warning even when every hyperparameter matched."""
    cand = [_row(seed=0, config={"lr": 3e-4, "seed": 0, "budget": 400000})]
    base = [_row(seed=s, config={"lr": 3e-4, "seed": s, "budget": 400000})
            for s in range(5)]
    warnings = _matched_conditions(cand, base)
    assert not any(w.startswith("config differs") for w in warnings)
    assert any(w.startswith("seeds differ") for w in warnings)


def test_config_hyperparameter_drift_still_warns_after_seed_strip() -> None:
    """Stripping seed must not blind the config check to real drift."""
    cand = [_row(config={"lr": 1e-4, "seed": 0})]
    base = [_row(config={"lr": 3e-4, "seed": 0})]
    warnings = _matched_conditions(cand, base)
    assert any(w.startswith("config differs") for w in warnings)
