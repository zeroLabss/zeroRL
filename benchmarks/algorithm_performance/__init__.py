"""PPO learning-quality + runtime regression benchmark (zeroRL only).

Separate from ``benchmarks/scalability`` (throughput): this package measures
WHAT the agent learns (eval return curves, AUC, final return) and how long
training took (rollout vs update phase timing), one JSONL row per
(env, train-seed) run.
"""

from benchmarks.algorithm_performance.config import RunSpec, ENV_IDS
from benchmarks.algorithm_performance.schema import (
    SCHEMA_VERSION,
    append_row,
    load_rows,
    make_row,
)

__all__ = [
    "ENV_IDS",
    "RunSpec",
    "SCHEMA_VERSION",
    "append_row",
    "load_rows",
    "make_row",
]
