"""Utility functions for RL training.

Provides vectorize_env() for environment wrapping, env_step() for
agent-env interaction, and helpers for state processing, seeding,
and action conversion.
"""

import os
import sys
import copy
import random
import math
import gymnasium as gym
import torch
import numpy as np
import imageio
from typing import Any, Callable
from gymnasium import spaces
from gymnasium.wrappers import AtariPreprocessing, FrameStackObservation
from gymnasium.vector import AutoresetMode, SyncVectorEnv
from torch import Tensor
from torch.nn import Parameter
from zerorl.helpers.agent import BaseAgent
from zerorl.helpers.env import BaseEnv
from zerorl.processing import NormMeanStd
from zerorl.config import TrainConfig


ATARI_PREPROCESS: dict[str, Any] = dict(
    noop_max = 30,
    frame_skip = 4,
    screen_size = 84,
    terminal_on_life_loss = False,
    grayscale_obs = True,
    grayscale_newaxis = False,
    scale_obs = False)


def vectorize_env(env_spec: str | Callable | BaseEnv,
                  *,
                  num_envs: int = 1,
                  atari_preprocess: dict | None = None,
                  frame_stack: int | None = None,
                  extra_wrappers: list[tuple[type, dict]] | None = None,
                  env_kwargs: dict | None = None,
                  render_mode: str | None = None,
                  autoreset_mode: AutoresetMode = AutoresetMode.SAME_STEP
                  ) -> SyncVectorEnv:
    """Wrap an env spec into a SyncVectorEnv with SAME_STEP autoreset.

    Args:
        env_spec: Gymnasium env ID string, BaseEnv class/instance, or callable.
        num_envs: Number of parallel environments.
        render_mode: Render mode for the environment.
        atari_preprocess: AtariPreprocessing kwargs for ALE/ envs.
        frame_stack: FrameStackObservation stack size. None (default) =
            AUTO: stack 4 frames only for ALE/ Atari envs (their standard
            protocol) and leave every other env's observations untouched;
            pass an int to opt in for non-Atari envs explicitly.

    Returns:
        SyncVectorEnv wrapping num_envs independent copies.
    """
    is_atari = False
    atari_kwargs = dict(ATARI_PREPROCESS)
    atari_kwargs.update(atari_preprocess or {})
    extra_wrappers = list(extra_wrappers or [])
    env_kwargs = dict(env_kwargs or {})

    def _ensure_ale_registered():
        try:
            import ale_py
            gym.register_envs(ale_py)
        except ImportError:
            pass

    def _make_env_fn() -> Callable:
        def _init():
            if isinstance(env_spec, str):
                if env_spec.startswith("ALE/"):
                    _ensure_ale_registered()
                    nonlocal is_atari
                    env_kwargs.setdefault("frameskip", 1)
                    is_atari = True
                env = gym.make(env_spec, render_mode = render_mode, **env_kwargs)
            elif isinstance(env_spec, type):
                env = env_spec()
            elif callable(env_spec):
                env = env_spec()
            else:
                env = copy.deepcopy(env_spec)

            if is_atari: env = AtariPreprocessing(env, **atari_kwargs)
            # stacking: explicit int = opt-in; None = auto (Atari only) so
            # non-Atari observation shapes stay untouched by default
            stack = frame_stack if frame_stack is not None else (4 if is_atari else None)
            if stack is not None and stack > 0:
                env = FrameStackObservation(env, stack_size=stack)
            for wrapper_cls, wrapper_kwargs in extra_wrappers:
                env = wrapper_cls(env, **wrapper_kwargs)
            return env
        return _init

    venv = gym.vector.SyncVectorEnv([_make_env_fn() for _ in range(num_envs)], autoreset_mode=autoreset_mode)
    effective_config = {
        "env_spec": str(env_spec),
        "num_envs": num_envs,
        "render_mode": render_mode,
        "env_kwargs": dict(env_kwargs),
        "atari_preprocess": dict(atari_kwargs) if is_atari else None,
        "frame_stack": frame_stack if frame_stack is not None else (4 if is_atari else None),
        "extra_wrappers": [(w.__name__, dict(k)) for w, k in extra_wrappers],
        "autoreset_mode": autoreset_mode.name,
    }
    venv.effective_config = lambda: dict(effective_config)
    return venv


def env_step(env: Any, agent: BaseAgent, state: Tensor) -> dict[str, Any]:
    """Run one agent-environment step: get_action -> env.step -> return transition dict."""
    with torch.inference_mode():
        outputs: dict[str, Tensor] = agent.get_action(state) #type: ignore[operator]

    #action_space = actions_limits(env, agent)
    action = to_env_action(outputs["action"], env)
    """
    if action_space is not None:
        if isinstance(action, np.ndarray):
            action = np.clip(action, *action_space)
        else:
            action = torch.clamp(action, *action_space)
    """
    # Gymnasium v1 step() returns: obs, reward, terminated, truncated, info
    # terminated = episode naturally ended; truncated = cut short by time limit
    next_state, reward, terminated, truncated, info = env.step(action)
    return {"state": state, "next_state": next_state, "reward": reward, "terminated": terminated, "truncated": truncated, "info": info, **outputs}

def deterministic_action(agent: BaseAgent, state: Tensor) -> Tensor:
    """Greedy action for eval/GIF.

    Branches on the DISTRIBUTION TYPE, not any ``is_discrete`` flag:
    Categorical -> argmax over logits; everything else -> ``dist.mean``
    (Gaussian mean for Normal). Reason: torch's ``Categorical.mean`` is
    ALWAYS nan, so using .mean on a categorical would feed nan actions to
    gym. Falls back to a sampled ``get_action`` when the agent has no
    ``build_distribution``.
    """
    if not hasattr(agent, "build_distribution"):
        return agent.get_action(state)["action"]  # type: ignore[operator]
    out = agent.forward(state)  # type: ignore[operator]
    logits = out[0] if isinstance(out, tuple) else out
    dist = agent.build_distribution(logits)  # type: ignore[operator]
    if isinstance(dist, torch.distributions.Categorical):
        return torch.argmax(logits, dim=-1)
    return dist.mean

def _resolve_env_spec(env: Any, *, render_mode: str | None = None) -> Any:
    """Resolve a vectorized env into a reusable spec for a fresh single env.

    Returns a zero-arg factory replaying the registry id + saved kwargs
    (render_mode optionally forced), or the unwrapped env class when there is
    no usable id — never a wrapper class, never a deepcopy (unsafe for a
    closed MuJoCo sub-env).
    """
    if not isinstance(env, gym.vector.VectorEnv):
        return env
    root = getattr(env.envs[0], "unwrapped", env.envs[0])
    spec = getattr(root, "spec", None)
    if spec is None or spec.id is None:
        return type(root)
    kwargs = dict(spec.kwargs)
    if render_mode is not None:
        kwargs["render_mode"] = render_mode
    return lambda: gym.make(spec.id, **kwargs)

#Eval Policy
def evaluate_policy(env_spec: Any, agent: BaseAgent, seeds: list[int], normalizer: NormMeanStd | None, update: bool, device: torch.device):
    """Run deterministic eval episodes (one env, per-seed resets).

    Uses deterministic_action and temporarily sets the agent to eval mode
    (restored on exit). One episode per seed.

    Returns:
        {"mean": float, "std": float (0.0 for a single seed), "returns": list[float]}.
    """
    env_spec = _resolve_env_spec(env_spec)

    env = vectorize_env(env_spec, num_envs=1)
    was_training = agent.training
    agent.eval()
    episode_returns = []

    for seed in seeds:
        state, _ = env.reset(seed=[seed]) #type: ignore
        total_reward = 0.0
        finished = False
        while not finished:
            state_processed = processing_state(state, normalizer, update = update, device=device)
            with torch.inference_mode():
                action = deterministic_action(agent, state_processed)
            action_env = to_env_action(action, env)
            state, reward, terminated, truncated, _ = env.step(action_env) #type: ignore
            total_reward += float(np.asarray(reward).reshape(-1)[0])
            finished = bool(terminated[0] or truncated[0])
        episode_returns.append(total_reward)
    env.close()
    if was_training: agent.train()
    values = np.asarray(episode_returns, dtype=np.float64)
    return {"mean": float(values.mean()), "std": float(values.std(ddof=1)) if len(values) > 1 else 0.0, "returns": values.tolist()}

def save_checkpoints(agent: BaseAgent, model_path: str, normalizer: NormMeanStd | None = None):
    """Save agent weights and Normalizer state to the path in config.model_path."""
    checkpoints_state = {
        "agent_state_dict": agent.state_dict(),
        "normalizer_state_dict": normalizer.state_dict() if normalizer is not None else None
            }
    directory = os.path.dirname(model_path)
    if directory: os.makedirs(directory, exist_ok=True)
    torch.save(checkpoints_state, model_path)

def processing_state(state: np.ndarray | Tensor, normalizer: NormMeanStd | None = None, update: bool = True, device: torch.device = torch.device("cpu")) -> Tensor:
    """Convert observation to tensor, optionally normalize, ensure batch dim."""
    state_tensor = torch.as_tensor(state, dtype=torch.float32, device=device)
    if state_tensor.dim() == 1: state_tensor = state_tensor.unsqueeze(0)
    if normalizer is not None:
        if update: normalizer.update(state_tensor)
        state_tensor = normalizer.normalize(state_tensor)
    return state_tensor

def parse_dict_to_tensor(output: dict[str, Any], device: torch.device = torch.device("cpu")) -> dict[str, Any]:
    """Convert next_state, reward, terminated, truncated to float32 tensors."""
    keys = ["next_state", "reward", "terminated", "truncated"]
    for k in keys:
        value = output[k]
        output[k] = torch.as_tensor(value, dtype=torch.float32, device=device) 
        if output[k].dim() == 0: output[k] = output[k].unsqueeze(0)
    return output

def parse_to_tensor(value: int | float | np.number | np.ndarray, device: torch.device = torch.device("cpu")) -> Tensor:
    """Convert a scalar to a 1-D float32 tensor."""
    output = torch.as_tensor(value, dtype=torch.float32, device=device)
    if output.dim() == 0: output = output.unsqueeze(0)
    return output

def to_env_action(action: Tensor, env: Any) -> np.ndarray | Tensor:
    """Convert action to numpy on CPU, or keep as-is if env is on CUDA."""
    device = getattr(env, "device", "cpu")
    if str(device).startswith("cuda"): return action
    return action.detach().cpu().numpy()

def get_last_obs(info: dict, num_envs: int, obs_dim: tuple, device: torch.device) -> Tensor | None:
    """Extract pre-reset observations of envs that ended this step.

        Reads ``info["final_obs"]`` (gymnasium >= 1.0) and falls back to the
        legacy ``info["final_observation"]`` (gymnasium <= 0.28), gated by the
        matching ``_final_obs`` / ``_final_observation`` mask. Returns None
        only when NO env ended this step (gymnasium then omits the key
        entirely). Otherwise returns a ``(num_envs, *obs_dim)`` float32 tensor
        whose slots for envs that did NOT end are zero-filled: callers must
        mask with their own terminated/truncated flags rather than trust those
        rows.
    """
    final_obs = info.get("final_obs", None)              # gymnasium >= 1.0
    if final_obs is None:
        final_obs = info.get("final_observation", None)  # gymnasium <= 0.28
    if final_obs is None:
        return None
    mask = info.get("_final_obs", info.get("_final_observation", None))
    if mask is None:
        mask = np.ones(num_envs, dtype=bool)
    stack = np.zeros((num_envs, *obs_dim), dtype=np.float32)
    for i in range(num_envs):
        if mask[i] and final_obs[i] is not None:
            stack[i] = final_obs[i]
    return torch.as_tensor(stack, dtype=torch.float32, device=device)

def set_seed(seed: int, num_envs: int):
    """Seed all RNGs and return per-env derived seeds."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    sequence = np.random.SeedSequence(seed)
    return [int(child.generate_state(1)[0]) for child in sequence.spawn(num_envs)]

def derive_env_seeds(seed: int, num_envs: int):
    sequence = np.random.SeedSequence(seed)
    return [int(child.generate_state(1)[0])
            for child in sequence.spawn(num_envs)]

def try_agent(env_eval: Any, agent: BaseAgent, config: TrainConfig, *, normalizer: NormMeanStd | None = None, iterations: int = 1, gif_path: str | None = None):
    """Evaluate agent and save a GIF of its behavior.

    Uses deterministic_action (distribution-type branch: Categorical ->
    argmax, else Gaussian mean) and DISABLED autoreset so the last frame
    is the terminal state, not a fresh reset.

    Notes:
        GIF frame durations are MILLISECONDS (imageio >=2.33 removed
        ``fps=``; passing it overwrites duration with 1000/fps and raises
        DeprecationWarning). Each frame is held 40 ms (25 fps); the last
        frame is held 800 ms. Pillow may merge pixel-identical consecutive
        frames and SUM their durations.

    Args:
        env_eval: Environment to evaluate in.
        agent: Trained agent.
        config: Training config (provides device and project_name).
        normalizer: Optional observation normalizer.
        iterations: Number of evaluation episodes.
        gif_path: Output GIF path (default: ./{project_name}_{i}.gif).
    """
    if torch.cuda.is_available():
        os.environ["MUJOCO_GL"] = "egl"
        os.environ["PYOPENGL_PLATFORM"] = "egl"
    env_spec = _resolve_env_spec(env_eval, render_mode="rgb_array")

    def make_env_fn():
        def _init():
            if isinstance(env_spec, str):
                e = gym.make(env_spec, render_mode="rgb_array")
            elif isinstance(env_spec, type):
                e = env_spec()
            elif callable(env_spec):
                e = env_spec()
            else:
                e = copy.deepcopy(env_spec)
            return e
        return _init

    env_eval = gym.vector.SyncVectorEnv([make_env_fn()], autoreset_mode=AutoresetMode.DISABLED)
    was_training = agent.training
    agent.eval()
    for i in range(iterations):
        frames: list[Any] = []
        done_or_trunc = False
        state, _ = env_eval.reset() #type: ignore
        start = env_eval.render()
        if start is not None: frames.append(start[0])
        while not done_or_trunc:
            state_tensor = processing_state(state, normalizer, update=False, device=config.device)
            with torch.inference_mode():
                action = deterministic_action(agent, state_tensor)
            action_input = to_env_action(action, env_eval)
            next_state, _, terminated, truncated, _ = env_eval.step(action_input) #type: ignore
            frame = env_eval.render()
            if frame is not None: frames.append(frame[0])
            done_or_trunc = bool(np.any(terminated) or np.any(truncated))
            state = next_state

        if gif_path is None:
            output_path = f"./{config.project_name}_{i}.gif"
        else:
            output_path = f"{gif_path}_{i}.gif"
        if frames:
            durations = [40] * len(frames)
            durations[-1] = 2000
            imageio.mimsave(output_path, frames, duration=durations)
    env_eval.close()
    if was_training: agent.train()
    sys.stderr.write(f"gif is saved in {output_path}")

def make_env_fn(env: Any) -> Callable[[], Any]:
    """Zero-arg factory for SyncVectorEnv from a str / class / callable / instance."""
    def _init() -> Any:
        if isinstance(env, str):
            return gym.make(env, render_mode="rgb_array")
        if isinstance(env, type):
            return env()
        if callable(env):
            return env()
        return copy.deepcopy(env)
    return _init

def add_action_noise(action: Tensor, action_space: gym.Space, *,
                     sigma: float, generator: torch.Generator) -> Tensor:
    if sigma == 0.0: return action
    if not isinstance(action_space, gym.spaces.Box):
        raise TypeError("Action noise is only supported for continuous Box spaces.")
    if not action.is_floating_point():
        raise TypeError("Continuous actions must use a floating-point dtype.")
    if not math.isfinite(sigma) or sigma < 0.0:
        raise ValueError("sigma must be finite and non-negative.")
    noise = torch.randn(action.shape, device=action.device, dtype=action.dtype, generator=generator)
    noisy_action = action + sigma * noise
    low = torch.as_tensor(action_space.low, device=action.device, dtype=action.dtype)
    high = torch.as_tensor(action_space.high, device=action.device, dtype=action.dtype)
    return torch.clamp(noisy_action, min=low, max=high)



def get_obs_act(env: SyncVectorEnv) -> Any:
    """Extract observation and action spaces from a vectorized environment.

    Args:
        env: A SyncVectorEnv or compatible vectorized environment.

    Returns:
        5-tuple of (obs_shape, act_shape, obs_n, act_n, is_discrete).
        obs_shape/act_shape are raw shape tuples from the spaces.
        obs_n matches its name for vector obs: the FLAT observation size as
        an int (np.prod of the shape — feed straight to Linear/NormMeanStd).
        For rank-3 image obs obs_n is the (C, H, W) TUPLE instead, because
        CNNs need the rank-3 shape, not a flat number.
        act_n is the action dim (int for discrete, product-of-shapes for continuous).
        is_discrete is a bool.
    """
    if hasattr(env, "single_observation_space"):
        obs_dim = env.single_observation_space
        act_dim = env.single_action_space
    else:
        obs_dim = env.observation_space
        act_dim = env.action_space

    is_discrete = isinstance(act_dim, spaces.Discrete)

    if is_discrete:
        act_n = act_dim.n #type: ignore
    else:
        act_n = int(np.prod(act_dim.shape)) #type: ignore

    if len(obs_dim.shape) > 2:  # type: ignore
        obs_n = obs_dim.shape    # image obs: (C, H, W) tuple — CNN needs the rank-3 shape
    else:
        obs_n = int(np.prod(obs_dim.shape))  # type: ignore  # flat size (matches the name)
    return (obs_dim.shape, act_dim.shape, obs_n, act_n, is_discrete)

def actions_limits(env: SyncVectorEnv, agent: BaseAgent) -> tuple[Any, Any] | None:
    """Return (low, high) clip bounds for Box action spaces, else None.

    Discrete spaces need no clipping, so None is returned for them.
    """
    act_space = getattr(env, "single_action_space", env.action_space)
    if isinstance(act_space, spaces.Box): return (act_space.low, act_space.high)
    return None

def get_buffer_params_model(model: BaseAgent) -> tuple[dict[str, Parameter], dict[str, Tensor]]:
    """Extract named parameters and buffers from a model.

    Args:
        model: The neural network model.

    Returns:
        Tuple of (parameters dict, buffers dict).
    """
    return dict(model.named_parameters()), dict(model.named_buffers())
