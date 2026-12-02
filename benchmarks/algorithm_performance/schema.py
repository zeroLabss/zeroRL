"""JSONL result-row schema for the algorithm-performance benchmark.

One row per (env, algorithm, train seed). Reuses the scalability helpers
(``SCHEMA_VERSION``, ``git_sha``, ``environment_info``, ``env_slug``,
``append_row``, ``load_rows``) — only row construction/validation is local
because the scalability validator is tied to its own experiment fields.
"""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from benchmarks.scalability.results_schema import (
    SCHEMA_VERSION,
    environment_info,
    env_slug,
    git_sha,
    load_rows,
    read_rows,
)

STATUSES = ("ok", "failed")

REQUIRED_FIELDS = (
    "schema_version",
    "algorithm",
    "env_id",
    "seed",
    "eval_seeds",
    "status",
    "error",
    "transitions",
    "checkpoints",
    "metrics",
    "config",
    "environment",
    "timestamp_utc",
)


def benchmark_environment_info(device: str) -> dict[str, Any]:
    """Scalability environment metadata + mujoco version (required here
    because Hopper runs on MuJoCo)."""
    info = environment_info(device)
    try:
        import mujoco

        info["mujoco"] = mujoco.__version__
    except Exception as exc:  # pragma: no cover - mujoco is a core dep
        info["mujoco"] = f"unavailable: {exc}"
    return info


def make_row(
    *,
    algorithm: str,
    env_id: str,
    seed: int,
    eval_seeds: list[int],
    status: str,
    transitions: dict[str, Any],
    checkpoints: list[dict[str, Any]],
    metrics: dict[str, Any],
    config: dict[str, Any],
    error: str | None = None,
    device: str = "cpu",
) -> dict[str, Any]:
    """Build and validate one result row."""
    row: dict[str, Any] = {
        "schema_version": SCHEMA_VERSION,
        "algorithm": algorithm,
        "env_id": env_id,
        "seed": seed,
        "eval_seeds": eval_seeds,
        "status": status,
        "error": error,
        "transitions": transitions,
        "checkpoints": checkpoints,
        "metrics": metrics,
        "config": config,
        "environment": benchmark_environment_info(device),
        "git_sha": git_sha(),
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
    }
    validate_row(row)
    return row


def validate_row(row: dict[str, Any]) -> None:
    missing = [k for k in REQUIRED_FIELDS if k not in row]
    if missing:
        raise ValueError(f"result row missing fields: {missing}")
    if row["status"] not in STATUSES:
        raise ValueError(f"status must be one of {STATUSES}, got {row['status']!r}")
    if row["status"] == "failed" and not row.get("error"):
        raise ValueError("failed rows must carry an error message")
    if row["status"] == "ok":
        if row["transitions"].get("actual", 0) <= 0:
            raise ValueError("ok rows must record actual training transitions")
        if not row["checkpoints"]:
            raise ValueError("ok rows must record at least one eval checkpoint")
        if row["checkpoints"][-1]["transitions"] != row["transitions"]["actual"]:
            raise ValueError(
                "final checkpoint must sit at the actual transition count"
            )


def append_row(path, row: dict[str, Any]) -> None:
    """Append one row as JSONL after OUR validation.

    Adapted from ``scalability.results_schema.append_row``: the scalability
    validator demands its own experiment fields (framework/experiment/
    phases/...), which learning rows do not carry. Same I/O contract.
    """
    validate_row(row)
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as fh:
        fh.write(json.dumps(row) + "\n")


__all__ = [
    "SCHEMA_VERSION",
    "append_row",
    "benchmark_environment_info",
    "env_slug",
    "git_sha",
    "load_rows",
    "make_row",
    "read_rows",
    "validate_row",
]
