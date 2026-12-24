"""Factory helpers for creating environments, buffers, and agents.

Provides convenience functions that wire together common RL components.
"""

import numpy as np
import torch
from typing import Callable, Sequence
from torch import nn
from torch import Tensor
from zerorl.functions import vectorize_env 
from zerorl.helpers.agent import BaseAgent, eval_action
from zerorl.helpers.env import BaseEnv
from zerorl.buffer import Buffer 
from zerorl.helpers.encoder import ObservationEncoder


def get_env(env_id: str | Callable | BaseEnv | Sequence[str | Callable | BaseEnv],
            num_envs: int = 1, render_mode: str | None= None,
            async_envs: bool = False):
    """Create a vectorized environment from a spec, class, or instance.

    Args:
        env_id: Gymnasium env ID string, BaseEnv class/instance, callable,
            or a sequence of those (one spec per env).
        num_envs: Number of parallel environments.
        render_mode: Render mode for the environment.
        async_envs: If True, run one worker process per env. A single
            callable keeps the same per-env construction order as sync.

    Returns:
        SyncVectorEnv, or AsyncVectorEnv when async_envs=True, with SAME_STEP autoreset.
    """
    return vectorize_env(env_id, num_envs = num_envs, render_mode = render_mode,
                         async_envs = async_envs)

def get_actor_critic_buffer(state_space: tuple,
                            action_space: tuple,
                            capacity: int,
                            num_envs: int,
                            device: torch.device = torch.device("cpu")):
    """Create a Buffer with standard Actor-Critic Standard field names.

    Args:
        state_space: Observation shape tuple, e.g. (4,) for a 4-dim vector.
        action_space: Action shape tuple, e.g. () for discrete or (n,) for continuous.
        capacity: Maximum rollout steps.
        num_envs: Number of parallel environments.
        device: Torch device to allocate tensors on.

    Returns:
        Buffer pre-allocated with keys: state, action, reward, terminated, truncated,
        entropy, value, return, log_prob, advantage.
    """
    buffer = Buffer(capacity = capacity,
                    num_envs = num_envs,
                    schema = {"state": state_space, "action": action_space, "reward": ()
                              , "terminated": (), "truncated": (), "entropy": (), "value": (),
                              "final_value": (), "return": (), "log_prob": (), "advantage": ()},
                    device = device)
    return buffer


def get_policy_buffer(state_space: tuple,
                      action_space: tuple,
                      capacity: int,
                      num_envs: int,
                      device: torch.device = torch.device("cpu")):
    """Create a Buffer with standard Policy-Gradient Standard field names.

    Args:
        state_space: Observation shape tuple, e.g. (4,) for a 4-dim vector.
        action_space: Action shape tuple, e.g. () for discrete or (n,) for continuous.
        capacity: Maximum rollout steps.
        num_envs: Number of parallel environments.
        device: Torch device to allocate tensors on.

    Returns:
        Buffer pre-allocated with keys: state, action, reward, terminated, truncated,
        log_prob.
    """
    buffer = Buffer(capacity = capacity,
                    num_envs = num_envs,
                    schema = {"state": state_space, "action": action_space, "reward": (),
                            "terminated": (), "truncated": (), "log_prob": ()},
                    device=device)
    return buffer


def get_replay_buffer(state_space: tuple,
                      action_space: tuple,
                      capacity: int,
                      num_envs: int,
                      device: torch.device = torch.device("cpu")):
    """Create a Buffer with standard Replay Buffer Standard field names.

    Args:
        state_space: Observation shape tuple, e.g. (4,) for a 4-dim vector.
        action_space: Action shape tuple, e.g. () for discrete or (n,) for continuous.
        capacity: Maximum rollout steps.
        num_envs: Number of parallel environments.
        device: Torch device to allocate tensors on.

    Returns:
        Buffer pre-allocated with keys: state, action, reward, terminated, truncated.
    """ 
    buffer = Buffer(capacity = capacity,
                    num_envs = num_envs,
                    schema = {"state": state_space, "action": action_space,
                            "reward": (), "terminated": (), "next_state": state_space, "truncated": ()},
                    device = device)
    return buffer


class ActorCriticAgent(BaseAgent):
    """Built-in actor-critic agent with orthogonal initialization.

    Supports both discrete (Categorical) and continuous (Normal) action spaces.
    Uses a shared 2-layer Tanh MLP feature extractor.

    Args:
        obs_dim: Observation dimension.
        output_dim: Action dimension (n for discrete, dim for continuous).
        is_discrete: Whether the action space is discrete.
        hidden_dim: Hidden layer size (default 64).
    """
    def __init__(self, input_dim: tuple[int, ...] | int, output_dim: int, is_discrete: bool, hidden_dim: int = 64):
        super().__init__()

        self.is_discrete = is_discrete
        # Continuous factory Normal uses loc=logits; declare for ONNX export.
        self.onnx_mean_is_logits = not is_discrete
        self.hidden_dim = hidden_dim
        self.input_dim = input_dim
        self.output_dim = output_dim

        # CNN Encoder
        self.encoder = ObservationEncoder(self.input_dim)
        self.encoder_dim = self.encoder.output_dim

        # Feature Extractor
        self.extract_layer = nn.Sequential(
                nn.Linear(self.encoder_dim, self.hidden_dim),
                nn.Tanh(),
                nn.Linear(self.hidden_dim, self.hidden_dim),
                nn.Tanh())
        # Actor
        self.actor = nn.Linear(self.hidden_dim, self.output_dim)
        # Critic
        self.critic = nn.Linear(self.hidden_dim,  1)

        if not is_discrete:
            self.log_std = nn.Parameter(torch.zeros(output_dim))

        self._orthogonal_init()

    def _init_layer(self, layer: nn.Linear | nn.Conv2d, gain: float):
        nn.init.orthogonal_(layer.weight, gain=gain)
        if layer.bias is not None: nn.init.constant_(layer.bias, 0.0)

    def _orthogonal_init(self):
        """Apply orthogonal weight initialization with gain based on layer role."""
        # CNN layers
        for layer in self.encoder.features.modules():
            if isinstance(layer, nn.Conv2d):
                self._init_layer(layer, gain=np.sqrt(2))

        # Extract layers
        for layer in self.extract_layer.modules():
            if isinstance(layer, nn.Linear):
                self._init_layer(layer, gain=np.sqrt(2))
        # Actor output
        self._init_layer(self.actor, gain=0.01)
        # Critic output
        self._init_layer(self.critic, gain=1.0)

    def forward(self, state: Tensor):
        """Forward pass returning (logits, value)."""
        x = self.encoder(state)
        x = self.extract_layer(x)
        logits = self.actor(x)
        value = self.critic(x)
        return (logits, value)

    def build_distribution(self, logits: torch.Tensor):
        """Build a torch distribution from logits (Categorical or Normal)."""
        if self.is_discrete: return torch.distributions.Categorical(logits=logits)
        log_std_clamped = torch.clamp(self.log_std, min=-3.0, max=1.0)
        std = log_std_clamped.exp().expand_as(logits)
        return torch.distributions.Normal(logits, std)

    def get_action(self, state: torch.Tensor, action: torch.Tensor | None = None):
        """Sample or evaluate an action, returning action, log_prob, entropy, value."""
        logits, value = self.forward(state)
        dist = self.build_distribution(logits)
        if action is None: action = dist.sample()
        log_prob, dist_entropy = eval_action(dist, action)
        value = value.squeeze(-1)
        return {"action": action, "log_prob": log_prob, "entropy":dist_entropy, "value":value}


class PolicyAgent(BaseAgent):
    """Built-in Policy-Gradient agent with orthogonal initialization.

    Supports both discrete (Categorical) and continuous (Normal) action spaces.
    Uses a shared 2-layer Tanh MLP feature extractor.

    Args:
        input_dim: Observation dimension.
        output_dim: Action dimension (n for discrete, dim for continuous).
        is_discrete: Whether the action space is discrete.
        hidden_dim: Hidden layer size (default 64).
    """
    def __init__(self, input_dim: int, output_dim: int, is_discrete: bool, hidden_dim: int = 64):
        super().__init__()

        self.is_discrete = is_discrete
        # Continuous factory Normal uses loc=logits; declare for ONNX export.
        self.onnx_mean_is_logits = not is_discrete
        self.hidden_dim = hidden_dim
        self.input_dim = input_dim
        self.output_dim = output_dim

        # CNN Encoder
        self.encoder = ObservationEncoder(self.input_dim)
        self.encoder_dim = self.encoder.output_dim

        # Feature Extractor
        self.extract_layer = nn.Sequential(
                nn.Linear(self.encoder_dim, self.hidden_dim),
                nn.Tanh(),
                nn.Linear(self.hidden_dim, self.hidden_dim),
                nn.Tanh()
                )
        # Actor
        self.actor = nn.Linear(self.hidden_dim, self.output_dim)

        if not is_discrete:
            self.log_std = nn.Parameter(torch.zeros(output_dim))

        self._orthogonal_init()


    def _init_layer(self, layer: nn.Linear, gain: float):
        nn.init.orthogonal_(layer.weight, gain=gain)
        if layer.bias is not None: nn.init.constant_(layer.bias, 0.0)

    def _orthogonal_init(self):
        """Apply orthogonal weight initialization with gain based on layer role."""
        # Extractor layers
        for layer in self.extract_layer:
            if isinstance(layer, nn.Linear):
                self._init_layer(layer, gain=np.sqrt(2))
        # Actor output
        self._init_layer(self.actor, gain=0.01)

    def forward(self, state: Tensor):
        """Forward pass returning logits."""
        x = self.encoder(state)
        x = self.extract_layer(x)
        logits = self.actor(x)
        return logits

    def build_distribution(self, logits: torch.Tensor):
        """Build a torch distribution from logits (Categorical or Normal)."""
        if self.is_discrete:
            return torch.distributions.Categorical(logits=logits)
        log_std_clamped = torch.clamp(self.log_std, min=-3.0, max=1.0)
        std = log_std_clamped.exp().expand_as(logits)
        return torch.distributions.Normal(logits, std)
    
    def get_action(self, state: torch.Tensor, action: torch.Tensor | None = None):
        """Sample or evaluate an action, returning action, log_prob"""
        logits = self.forward(state)
        dist = self.build_distribution(logits)
        if action is None: action = dist.sample()
        log_prob, _ = eval_action(dist, action)
        return {"action": action, "log_prob": log_prob}
