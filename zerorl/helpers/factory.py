"""Factory helpers for creating environments, buffers, and agents.

Provides convenience functions that wire together common RL components.
"""

import numpy as np
import torch
from typing import Callable, Literal
from torch import nn
from torch import Tensor
from zerorl.functions import vectorize_env 
from zerorl.helpers.agent import BaseAgent, eval_action
from zerorl.helpers.env import BaseEnv
from zerorl.buffer import Buffer 
from zerorl.helpers.encoder import ObservationEncoder


def get_env(env_id: str | Callable | BaseEnv, num_envs: int = 1, render_mode: str | None= None, frame_stack: int | None = None,
            extra_wrappers: list[tuple[type, dict]] | None = None):
    """Create a vectorized environment from a spec, class, or instance.

    Args:
        env_id: Gymnasium env ID string, BaseEnv class/instance, or callable.
        num_envs: Number of parallel environments.
        render_mode: Render mode for the environment.
        frame_stack: Number of stacked frames (None = 4 for ALE/ envs, no stacking otherwise).
        extra_wrappers: (wrapper class, kwargs) pairs applied last to each env.

    Returns:
        SyncVectorEnv with SAME_STEP autoreset.
    """
    return vectorize_env(env_id, num_envs = num_envs, render_mode = render_mode, frame_stack = frame_stack,
                         extra_wrappers = extra_wrappers)

def get_actor_critic_buffer(state_space: tuple,
                            action_space: tuple,
                            capacity: int,
                            num_envs: int,
                            device: torch.device = torch.device("cpu"),
                            rnn_state_dim: int = 0):
    """Create a Buffer with standard Actor-Critic Standard field names.

    Args:
        state_space: Observation shape tuple, e.g. (4,) for a 4-dim vector.
        action_space: Action shape tuple, e.g. () for discrete or (n,) for continuous.
        capacity: Maximum rollout steps.
        num_envs: Number of parallel environments.
        device: Torch device to allocate tensors on.
        rnn_state_dim: Recurrent state size of the agent; > 0 adds the "rnn_state" key.

    Returns:
        Buffer pre-allocated with keys: state, action, reward, terminated, truncated,
        entropy, value, return, log_prob, advantage.
    """
    schema = {"state": state_space, "action": action_space, "reward": (),
              "terminated": (), "truncated": (), "entropy": (), "value": (),
              "final_value": (), "return": (), "log_prob": (), "advantage": ()}
    if rnn_state_dim > 0:
        schema["rnn_state"] = (rnn_state_dim,)
    buffer = Buffer(capacity = capacity, num_envs = num_envs, schema = schema, device = device)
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

    With rnn="lstm" or "gru", a recurrent layer sits between the encoder (CNN for
    images) and the MLP. The recurrent state is one flat tensor per env,
    (batch, rnn_state_dim), holding h for a GRU and [h, c] for an LSTM.

    Args:
        obs_dim: Observation dimension.
        output_dim: Action dimension (n for discrete, dim for continuous).
        is_discrete: Whether the action space is discrete.
        hidden_dim: Hidden layer size (default 64).
        rnn: Recurrent layer type, or None for a feed-forward agent (default).
        rnn_hidden_dim: Recurrent hidden size (default 256).
    """
    def __init__(self, input_dim: tuple[int, ...] | int, output_dim: int, is_discrete: bool, hidden_dim: int = 64,
                 *, rnn: Literal["lstm", "gru"] | None = None, rnn_hidden_dim: int = 256):
        super().__init__()
        if rnn not in (None, "lstm", "gru"):
            raise ValueError(f"rnn must be 'lstm', 'gru' or None, got {rnn!r}")

        self.is_discrete = is_discrete
        # Continuous factory Normal uses loc=logits; declare for ONNX export.
        self.onnx_mean_is_logits = not is_discrete
        self.hidden_dim = hidden_dim
        self.input_dim = input_dim
        self.output_dim = output_dim

        # CNN Encoder
        self.encoder = ObservationEncoder(self.input_dim)
        self.encoder_dim = self.encoder.output_dim

        # Optional recurrent layer
        self.is_recurrent = rnn is not None
        self.rnn: nn.LSTM | nn.GRU | None = None
        self.rnn_state_dim = 0
        features_dim = self.encoder_dim
        if rnn is not None:
            rnn_cls = nn.LSTM if rnn == "lstm" else nn.GRU
            self.rnn = rnn_cls(self.encoder_dim, rnn_hidden_dim, batch_first=True)
            self.rnn_state_dim = rnn_hidden_dim * (2 if rnn == "lstm" else 1)
            features_dim = rnn_hidden_dim

        # Feature Extractor
        self.extract_layer = nn.Sequential(
                nn.Linear(features_dim, self.hidden_dim),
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

        # Recurrent layer
        if self.rnn is not None:
            for name, param in self.rnn.named_parameters():
                if "bias" in name: nn.init.constant_(param, 0.0)
                else: nn.init.orthogonal_(param, gain=1.0)

        # Extract layers
        for layer in self.extract_layer.modules():
            if isinstance(layer, nn.Linear):
                self._init_layer(layer, gain=np.sqrt(2))
        # Actor output
        self._init_layer(self.actor, gain=0.01)
        # Critic output
        self._init_layer(self.critic, gain=1.0)

    def initial_state(self, batch_size: int) -> Tensor:
        """Zero recurrent state, shape (batch_size, rnn_state_dim)."""
        return torch.zeros(batch_size, self.rnn_state_dim, device=self.device)

    def _forward_rnn(self, x: Tensor, rnn_state: Tensor | None, seq_len: int) -> tuple[Tensor, Tensor]:
        """Run the recurrent layer on flat (batch * seq_len, features) inputs."""
        if rnn_state is None:
            raise ValueError("A recurrent agent needs rnn_state: start each episode from agent.initial_state(batch_size)")
        x = x.reshape(-1, seq_len, x.shape[-1])
        if isinstance(self.rnn, nn.LSTM):
            h, c = rnn_state.unsqueeze(0).chunk(2, dim=-1)
            x, (h, c) = self.rnn(x, (h.contiguous(), c.contiguous()))
            next_rnn_state = torch.cat((h, c), dim=-1).squeeze(0)
        else:
            x, h = self.rnn(x, rnn_state.unsqueeze(0).contiguous()) #type: ignore[misc]
            next_rnn_state = h.squeeze(0)
        return x.reshape(-1, x.shape[-1]), next_rnn_state

    def forward(self, state: Tensor, rnn_state: Tensor | None = None, seq_len: int = 1):
        """Forward pass returning (logits, value).

        Recurrent agents return (logits, value, next_rnn_state). state is then
        flat, (batch * seq_len, *obs), ordered sequence by sequence, and
        rnn_state (batch, rnn_state_dim) is the state before the first step.
        """
        x = self.encoder(state)
        if self.is_recurrent:
            x, next_rnn_state = self._forward_rnn(x, rnn_state, seq_len)
        x = self.extract_layer(x)
        logits = self.actor(x)
        value = self.critic(x)
        if self.is_recurrent:
            return (logits, value, next_rnn_state)
        return (logits, value)

    def build_distribution(self, logits: torch.Tensor):
        """Build a torch distribution from logits (Categorical or Normal)."""
        if self.is_discrete: return torch.distributions.Categorical(logits=logits)
        log_std_clamped = torch.clamp(self.log_std, min=-3.0, max=1.0)
        std = log_std_clamped.exp().expand_as(logits)
        return torch.distributions.Normal(logits, std)

    def get_action(self, state: torch.Tensor, action: torch.Tensor | None = None, rnn_state: torch.Tensor | None = None):
        """Sample or evaluate an action, returning action, log_prob, entropy, value.

        Recurrent agents also return next_rnn_state.
        """
        logits, value, *next_rnn_state = self.forward(state, rnn_state)
        dist = self.build_distribution(logits)
        if action is None: action = dist.sample()
        log_prob, dist_entropy = eval_action(dist, action)
        value = value.squeeze(-1)
        outputs = {"action": action, "log_prob": log_prob, "entropy":dist_entropy, "value":value}
        if self.is_recurrent: outputs["next_rnn_state"] = next_rnn_state[0]
        return outputs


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
