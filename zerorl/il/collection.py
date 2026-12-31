import math
import gymnasium as gym
import torch
from dataclasses import dataclass
from typing import Callable, Any
from gymnasium.vector import AutoresetMode
from torch import Tensor
from zerorl.demonstration import (STEP, TERMINATED, TRUNCATED, DemonstrationStore)
from zerorl.processing import NormMeanStd
from zerorl.helpers.agent import BaseAgent
from zerorl.errors import _check_store_scale
from zerorl.functions import (make_env_fn,
                              processing_state,
                              to_env_action,
                              deterministic_action,
                              add_action_noise)


@dataclass(frozen=True)
class CollectStats:
    episodes: int
    steps: int
    terminated: int
    truncated: int

@dataclass(frozen=True)
class DaggerRoundStats:
    episodes: int
    steps: int
    expert_queries: int
    expert_executions: int
    terminated: int
    truncated: int

ActionCallback = Callable[[Tensor, gym.Space | None], tuple[Tensor, Tensor]]

def _collect(env:  str | Callable[[], gym.Env], store: DemonstrationStore,
             *, agents: tuple[BaseAgent, ...],
             action_func: ActionCallback, device: torch.device,
             normalizer: NormMeanStd | None, seed: int | None,
             episodes: int, max_steps: int,
             metadata_for: Callable[[int], dict[str, Any]],
             idempotency_for: Callable[[int], str] | None = None) -> CollectStats:
    """Shared rollout behind collect_expert_demos and collect_dagger_round.

    ``execute(state)`` decides the action sent to the env; ``label(state)``
    decides the action STORED next to that state. ``label=None`` stores what
    was executed (plain expert demos) — DAgger passes the expert's labeller
    while the learner executes, which is the entire difference between the
    two collectors.

    ``metadata_for(ep)`` builds the per-episode manifest entry. ``agents`` are
    switched to eval for the rollout and restored to their prior mode after.

    Observations are stored UNBATCHED (the leading SyncVectorEnv dim is
    stripped) because DemonstrationStore.add_episode requires (T, obs_dim);
    processing_state() re-adds the batch dim for the agent. The stored
    observation is the PROCESSED one, so BC trains on the rollout-time input
    scale; ``update=False`` keeps collection from mutating the normalizer's
    running stats (the rollout loop updates them itself).
    """
    _check_store_scale(store, normalizer)
    if isinstance(env, gym.vector.VectorEnv):
        raise TypeError("the env use VectorEnv")
    if max_steps <= 0:
        raise ValueError("max_steps must be greater than 0")
    if episodes <= 0:
        raise ValueError("episodes must be greater than 0")
    dtype = store.state_spec.dtype
    modes = [a.training for a in agents]
    for a in agents:
        a.eval()
    e: Any = None
    total_episodes, total_steps, total_terminated, total_truncated = 0, 0, 0, 0

    try:
        e = gym.vector.SyncVectorEnv([make_env_fn(env)], autoreset_mode=AutoresetMode.DISABLED)
        for ep in range(episodes):
            s, _ = e.reset(seed=None if seed is None else seed + ep)  # type:ignore
            states, labels, done_types = [], [], []
            episode_terminated, episode_truncated = False, False
            for _ in range(max_steps):
                obs_raw = torch.as_tensor(s, dtype=dtype).clone()
                proc = processing_state(obs_raw, normalizer, update=False, device=device)
                with torch.inference_mode():
                    a_exec, a_store = action_func(proc)
                states.append(proc.squeeze(0))
                labels.append(a_store.detach().clone().reshape(store.action_spec.shape))
                s, _, terminated, truncated, _ = e.step(to_env_action(a_exec, e))
                total_steps += 1
                done_types.append(TRUNCATED if truncated else TERMINATED if terminated else STEP)
                if bool(terminated):
                    done_types.append(TERMINATED)
                    episode_terminated = True
                    break
                if bool(truncated):
                    done_types.append(TERMINATED)
                    episode_truncated = True
                    break
                done_types.append(STEP)
            else: 
                done_types[-1] = TRUNCATED
                episode_truncated = True

            store.add_episode(torch.stack(states), torch.stack(labels),
                              torch.tensor(done_types, dtype=torch.uint8),
                              metadata=metadata_for(ep),
                              idempotency_key=None if idempotency_for is None else idempotency_for(ep))
            total_episodes += 1
            total_terminated += int(episode_terminated)
            total_truncated += int(episode_truncated)
    finally:
        try:
            if e is not None: e.close()
        # Restore EACH module from its own prior state: conditioning on a
        # conjunction left one module in eval mode whenever the other was.
        finally:
            for a, was_training in zip(agents, modes): a.train(was_training)

    return CollectStats(episodes = total_episodes,
                        steps = total_steps,
                        terminated = total_terminated,
                        truncated = total_truncated)

def collect_expert_demos(env: Any, agent: BaseAgent, store: DemonstrationStore, *,
                         device: torch.device = torch.device("cpu"),
                         source: str, seed: int | None = None,
                         episodes: int = 3, max_steps: int = 10_000,
                         normalizer: NormMeanStd | None = None) -> None:
    """Roll out ``agent`` and append each episode to ``store``.

    Observations are stored UNBATCHED (the leading SyncVectorEnv dim is
    stripped) because DemonstrationStore.add_episode requires (T, obs_dim);
    processing_state() re-adds the batch dim for the agent.

    The stored observation is the PROCESSED one — exactly what ``agent`` was
    given — so BC trains on the rollout-time input scale. ``update=False``
    keeps collection from mutating the normalizer's running stats (the rollout
    loop updates them itself).
    """

    def _action_fn(state: Tensor, action_space = None) -> tuple[Tensor, Tensor]:
        action = deterministic_action(agent, state)
        return (action, action)

    _collect(env, store, agents=(agent,),
             action_func=_action_fn,
             device=device, normalizer=normalizer, seed=seed,
             episodes=episodes, max_steps=max_steps,
             metadata_for=lambda ep: {"source": source,
                                      "seed": None if seed is None else seed + ep,
                                      "executed_by": "expert"})

def collect_dagger_round(env: Any, learner: BaseAgent, expert: BaseAgent,
                         store: DemonstrationStore,  *, device: torch.device,
                         dagger_round: int, beta: float = 0.0,
                         action_noise: float = 0.0, seed: int | None = None,
                         episodes: int = 10, max_steps: int = 100,
                         normalizer: NormMeanStd | None = None
                         ) -> DaggerRoundStats:
    """One DAgger round: the LEARNER acts, the EXPERT labels the same states.

    ``proc`` is the observation the learner is about to act on, so the expert's
    action recorded next to it is the correct DAgger label for that state.
    Episodes land in ``store`` with ``source="dagger"`` and this round's
    ``dagger_round``: ``list_episodes(dagger_round=k)`` selects one round,
    ``list_episodes()`` the whole aggregate dataset.

    Like collect_expert_demos, observations are stored UNBATCHED and PROCESSED
    (the scale the learner actually sees); ``normalizer`` must agree with the
    store's declared ``normalize`` flag.
    """

    if not math.isfinite(beta) or not 0.0 <= beta <= 1.0:
        raise ValueError("beta must be between 0.0 and 1.0")

    if not math.isfinite(action_noise) or action_noise < 0.0:
        raise ValueError("action_noise must be finite and non-negative")

    if dagger_round < 0:
        raise ValueError("dagger_round must be non-negative")

    if action_noise > 0.0 and store.action_spec.kind != "continuous":
        raise ValueError("action_noise is only supported for continuous actions")

    def _make_dagger_generator(seed: int|None, dagger_round: int, device: torch.device) -> tuple[torch.Generator, torch.Generator]:
        max_seed = 2**63 - 1
        mix_rng = torch.Generator(device="cpu")

        if seed is None:
            mix_seed = mix_rng.seed()
        else:
            mix_seed = (int(seed) * 1_000_003 + dagger_round) % max_seed
            mix_rng.manual_seed(mix_seed)

        noise_seed = (mix_seed + 97_400) % max_seed
        noise_rng = torch.Generator(device=device)
        noise_rng.manual_seed(noise_seed)
        return mix_rng, noise_rng

    mix_rng, noise_rng = _make_dagger_generator(seed, dagger_round, device)
    expert_queries = 0
    expert_executions = 0

    def _action_fn(state: Tensor, action_space: gym.Space | None) -> tuple[Tensor, Tensor]:
        nonlocal expert_queries, expert_executions
        use_expert = (beta == 1.0 or
                      (beta > 0.0 and torch.rand((), generator=mix_rng).item() < beta))

        expert_action = deterministic_action(expert, state)
        expert_queries += 1

        if use_expert:
            executed_action = expert_action
            expert_executions += 1
        else:
            executed_action = deterministic_action(learner, state)

        if action_noise > 0.0:
            if action_space is None:
                raise ValueError("action_space is required  when action_noise > 0.0")
            executed_action = add_action_noise(executed_action,action_space, sigma = action_noise, generator = noise_rng)
        return (executed_action, expert_action)

    stats = _collect(env, store, agents = (learner, expert),
                     action_func = _action_fn, device = device,
                     normalizer = normalizer, seed = seed,
                     episodes = episodes, max_steps = max_steps,
                     metadata_for=lambda ep: {"source": "dagger", "dagger_round": dagger_round,
                                              "seed": None if seed is None else seed + ep,
                                              "beta": beta, "action_noise": action_noise,
                                              "behavoir_policy": "beta_mixture"})
    return DaggerRoundStats(episodes = stats.episodes,
                            steps = stats.steps,
                            expert_queries = expert_queries,
                            expert_executions = expert_executions,
                            terminated = stats.terminated,
                            truncated = stats.truncated)
