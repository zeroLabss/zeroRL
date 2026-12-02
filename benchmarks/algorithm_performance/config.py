"""Run configuration for the algorithm-performance benchmark.

One :class:`RunSpec` = one (algorithm, env, train seed) run. It builds the
zeroRL ``TrainConfig`` / ``AlgoConfig`` and pins the evaluation protocol
(fixed eval seeds, fixed episode count) so two candidate revisions can only
be compared when these match.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass

import torch

from zerorl.config import AlgoConfig, TrainConfig
from zerorl.functions import derive_env_seeds

# The two supported environments (verified working: gymnasium 1.3.0).
ENV_IDS = ("Pendulum-v1", "Hopper-v5")

# Base seed for the FIXED eval-seed list. Same for every train seed and every
# candidate revision: the eval protocol must not move between comparisons.
EVAL_SEED_BASE = 42

# Default hyperparameters are zeroRL's AlgoConfig defaults (lr=3e-4,
# gamma=0.99, batch_size=64, gae_lambda=0.95, clip_eps=0.2, ent_coef=0.01,
# value_coef=0.5, epochs=10) — recorded verbatim in every result row.


@dataclass
class RunSpec:
    """Full, self-describing specification of a single benchmark run."""

    algorithm: str = "ppo"
    env_id: str = "Pendulum-v1"
    seed: int = 0
    budget: int = 100_000          # requested training transitions (timestamp)
    rollout_steps: int = 2048
    num_envs: int = 1
    eval_episodes: int = 5
    eval_every_updates: int | None = None   # None -> max(1, num_update // 10)
    device: str = "cpu"
    normalize: bool = False
    threads: int = 1
    smoke: bool = False

    def __post_init__(self) -> None:
        if self.algorithm != "ppo":
            raise ValueError(f"only 'ppo' is supported, got {self.algorithm!r}")
        if self.env_id not in ENV_IDS:
            raise ValueError(f"env must be one of {ENV_IDS}, got {self.env_id!r}")
        if self.budget < self.rollout_steps * self.num_envs:
            raise ValueError(
                f"budget {self.budget} is below one update "
                f"(rollout_steps*num_envs = {self.rollout_steps * self.num_envs}); "
                "TrainConfig.num_update would be 0"
            )
        if self.eval_episodes < 1:
            raise ValueError("eval_episodes must be >= 1")

    @property
    def num_update(self) -> int:
        """Actual PPO updates = budget // (rollout_steps * num_envs)."""
        return self.budget // (self.rollout_steps * self.num_envs)

    @property
    def transitions_per_update(self) -> int:
        return self.rollout_steps * self.num_envs

    @property
    def transitions_actual(self) -> int:
        """REAL training transitions — never assume it equals ``budget``."""
        return self.num_update * self.transitions_per_update

    @property
    def resolved_eval_every_updates(self) -> int:
        if self.eval_every_updates is not None:
            if self.eval_every_updates < 1:
                raise ValueError("eval_every_updates must be >= 1")
            return self.eval_every_updates
        return max(1, self.num_update // 10)

    @property
    def eval_seeds(self) -> list[int]:
        """FIXED eval seeds: independent of the train seed, identical for
        every run of a given eval_episodes count."""
        return derive_env_seeds(EVAL_SEED_BASE, self.eval_episodes)

    def train_config(self) -> TrainConfig:
        """zeroRL TrainConfig; ``profile=True`` so PhaseProfiler is active."""
        return TrainConfig(
            model_name=f"algo_{self.env_id}_{self.seed}",
            project_name="algorithm_performance",
            timestamp=self.budget,
            rollout_steps=self.rollout_steps,
            num_envs=self.num_envs,
            normalize=self.normalize,
            profile=True,
            debug=False,
            device=torch.device(self.device),
        )

    def algo_config(self) -> AlgoConfig:
        """zeroRL AlgoConfig with library defaults (recorded in the row)."""
        return AlgoConfig()

    def eval_protocol(self) -> dict:
        return {
            "eval_episodes": self.eval_episodes,
            "eval_seeds": self.eval_seeds,
            "eval_seed_base": EVAL_SEED_BASE,
            "eval_every_updates": self.resolved_eval_every_updates,
            "deterministic": True,
            "separate_env": True,
            "counts_toward_budget": False,
            "normalizer_update": False,
        }

    def to_dict(self) -> dict:
        d = asdict(self)
        d["num_update"] = self.num_update
        d["transitions_per_update"] = self.transitions_per_update
        d["transitions_actual"] = self.transitions_actual
        d["eval_protocol"] = self.eval_protocol()
        return d
