"""Configuration dataclasses for RL training.

Provides AlgoConfig (mutable hyperparameters) and TrainConfig (mutable
training settings with computed fields).
"""

import torch
from dataclasses import dataclass


@dataclass
class TrainConfig:
    """Training configuration with computed fields.

    model_path and num_update are derived in __post_init__(); do not
    pass them to the constructor.

    Attributes:
        model_name: Model name (used in the saved file path).
        model_save_path: Directory for model checkpoints.
        device: PyTorch device (auto-detects CUDA).
        model_path: Computed as "{model_save_path}/{model_name}.pt".
        timestamp: Total environment timesteps for training.
        rollout_steps: Steps collected before each PPO update.
        num_envs: Number of parallel environments.
        async_envs: If True, BaseTrain / easy_train_ppo wrap the env in
            AsyncVectorEnv (one worker process per env). Default False
            keeps SyncVectorEnv. On Windows and macOS, spawn requires the
            usual ``if __name__ == "__main__":`` guard when True. Linux
            workers start with ``forkserver`` when that method exists.
        num_update: Computed as timestamp // (rollout_steps * num_envs).
    """
    model_name: str
    project_name: str
    model_save_path: str = ".checkpoints"
    timestamp: int = 1_000_000
    rollout_steps: int = 2048
    num_envs: int = 1
    async_envs: bool = False
    normalize: bool = False
    profile: bool = False
    debug: bool = False
    device: torch.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    def __post_init__(self) -> None:
        if self.num_update <= 0:
            raise ValueError(f"num_update must be greater than 0, got {self.num_update}")

    @property
    def num_update(self):
        """Total PPO updates: timestamp // (rollout_steps * num_envs)."""
        return self.timestamp // (self.rollout_steps * self.num_envs)

    @num_update.setter
    def num_update(self, value: int) -> None:
        raise AttributeError(
                "TrainConfig.num_update is read-only: it is computed as "
                "timestamp // (rollout_steps * num_envs) "
                f"(currently {self.timestamp} // ({self.rollout_steps} * {self.num_envs}) "
                f"= {self.timestamp // (self.rollout_steps * self.num_envs)}). "
                "Set TrainConfig.timestamp, rollout_steps or num_envs instead.")

    @property
    def model_path(self):
        """Checkpoint path: "{model_save_path}/{model_name}.pt"."""
        return f"{self.model_save_path}/{self.model_name}.pt"

    @model_path.setter
    def model_path(self, value: str) -> None:
        raise AttributeError(
                "TrainConfig.model_path is read-only: it is derived from "
                "model_name and model_save_path. "
                "Set TrainConfig.model_name or TrainConfig.model_save_path instead.")


@dataclass
class AlgoConfig:
    """Mutable algorithm hyperparameters for PPO and off-policy methods.

    Attributes:
        lr: Learning rate.
        gamma: Discount factor.
        batch_size: Minibatch size for PPO updates.
        gae_lambda: GAE lambda.
        clip_eps: PPO clipping range.
        ent_coef: Entropy bonus coefficient.
        value_coef: Value loss coefficient.
        epochs: PPO epochs per update.
        max_grad_norm: Maximum global gradient norm (PPO update).
        clip_vf: Whether to clip the value loss like the policy ratio.
        tau: Soft update coefficient (off-policy).
    """

    lr: float = 3e-4
    gamma: float = 0.99
    batch_size: int = 64

    # For on-policy
    gae_lambda: float = 0.95
    clip_eps: float = 0.2
    ent_coef: float = 0.01
    value_coef: float = 0.5
    epochs: int = 10
    max_grad_norm: float = 0.5
    clip_vf: bool = False

    # For off-policy
    tau: float = 0.005

    def to_dict(self) -> dict:
        """Return all hyperparameters as a dictionary."""
        return self.__dict__
