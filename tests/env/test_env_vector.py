"""Integration tests for vectorize_env (zerorl.functions)."""

import multiprocessing
import numpy as np
import pytest
import gymnasium as gym
from gymnasium.vector import AsyncVectorEnv, SyncVectorEnv, AutoresetMode
from gymnasium.wrappers import TimeLimit
from zerorl.helpers.env import BaseEnv
from zerorl.functions import get_last_obs, vectorize_env
import torch


def _child_pids() -> set[int]:
    return {p.pid for p in multiprocessing.active_children()}


class CrashOnSecondStep(gym.Env):
    metadata = {"render_modes": []}

    def __init__(self) -> None:
        self.observation_space = gym.spaces.Box(-1.0, 1.0, (2,), dtype=np.float32)
        self.action_space = gym.spaces.Discrete(2)
        self._n = 0

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        self._n = 0
        return np.zeros(2, dtype=np.float32), {}

    def step(self, action):
        self._n += 1
        if self._n >= 2:
            raise RuntimeError("worker exploded")
        return np.zeros(2, dtype=np.float32), 0.0, False, False, {}

    def close(self) -> None:
        pass


def _make_timelimit_cartpole():
    return TimeLimit(gym.make("CartPole-v1"), max_episode_steps=2)


class _TaggedCartPole(gym.Wrapper):
    def __init__(self, tag: int) -> None:
        super().__init__(gym.make("CartPole-v1"))
        self.tag = tag

    def reset(self, *, seed=None, options=None):
        obs, info = self.env.reset(seed=seed, options=options)
        tagged = np.array(obs, copy=True)
        tagged[0] = float(self.tag)
        return tagged, info


class _CounterCartPoleFactory:
    def __init__(self) -> None:
        self.i = 0

    def __call__(self):
        tag = self.i
        self.i += 1
        return _TaggedCartPole(tag)


def _make_tagged_cartpole_0():
    return _TaggedCartPole(0)


def _make_tagged_cartpole_1():
    return _TaggedCartPole(1)


class CustomCartPole(BaseEnv):
    """A custom env class to test the Callable initialization of vectorize_env."""
    def __init__(self):
        super().__init__()
        self._env = gym.make("CartPole-v1")
        self.observation_space = self._env.observation_space
        self.action_space = self._env.action_space

    def reset(self, *, seed=None, options=None):
        return self._env.reset(seed=seed)

    def step(self, action):
        return self._env.step(action)

    def close(self):
        self._env.close()


class TestVectorizeEnvInit:
    """Verify vectorize_env initializes correctly with strings, classes, and instances."""

    def test_init_with_string_id(self) -> None:
        env = vectorize_env("CartPole-v1", num_envs=4)
        assert isinstance(env, SyncVectorEnv)
        assert env.observation_space.shape == (4, 4)
        assert env.single_action_space.n == 2
        env.close()

    def test_init_with_callable_class(self) -> None:
        env = vectorize_env(CustomCartPole, num_envs=2)
        assert isinstance(env, SyncVectorEnv)
        assert env.observation_space.shape == (2, 4)
        env.close()

    def test_init_with_instance_deepcopies_independent_envs(self) -> None:
        """Regression: an env instance must be deep-copied per slot.

        Pins the fix for the shared-instance bug where every slot referenced
        the same env object.
        """
        original = CustomCartPole()
        env = vectorize_env(original, num_envs=3)
        assert all(sub is not original for sub in env.envs)
        assert len({id(sub) for sub in env.envs}) == 3
        env.close()

    def test_invalid_env_spec_raises_error(self) -> None:
        # Contract change: non-str/callable/class specs are deep-copied and
        # fail at the construction-time reset() call.
        with pytest.raises(AttributeError):
            vectorize_env(env_spec=12345, num_envs=1)  # type: ignore[arg-type]


class TestVectorizeEnvProperties:
    """Verify specific vectorize_env behaviors."""

    def test_autoreset_mode_is_same_step(self) -> None:
        env = vectorize_env("CartPole-v1", num_envs=2)
        assert env.metadata["autoreset_mode"] == AutoresetMode.SAME_STEP
        env.close()


class TestVectorizeEnvInteraction:
    """Verify step and reset produce correctly batched data."""

    def setup_method(self) -> None:
        self.num_envs = 4
        self.env = vectorize_env("CartPole-v1", num_envs=self.num_envs)

    def teardown_method(self) -> None:
        self.env.close()

    def test_reset_returns_batched_obs(self) -> None:
        obs, info = self.env.reset(seed=42)  # type: ignore[var-annotated]
        assert isinstance(obs, np.ndarray)
        assert obs.shape == (self.num_envs, 4)
        assert isinstance(info, dict)

    def test_step_returns_batched_data(self) -> None:
        self.env.reset(seed=42)
        actions = np.array([0, 1, 0, 1])
        obs, reward, terminated, truncated, info = self.env.step(actions)  # type: ignore[var-annotated]

        assert obs.shape == (self.num_envs, 4)
        assert reward.shape == (self.num_envs,)
        assert terminated.shape == (self.num_envs,)
        assert truncated.shape == (self.num_envs,)

    def test_auto_reset_on_termination(self) -> None:
        """Ensures env resets automatically and can be stepped indefinitely."""
        self.env.reset(seed=42)

        for _ in range(550):
            actions = np.zeros(self.num_envs, dtype=np.int64)
            obs, reward, terminated, truncated, info = self.env.step(actions)  # type: ignore[var-annotated]

            assert obs.shape == (self.num_envs, 4)
            assert reward.shape == (self.num_envs,)


class TestAsyncVectorizeEnv:
    def test_async_returns_async_vector_env(self) -> None:
        env = vectorize_env("CartPole-v1", num_envs=2, async_envs=True)
        try:
            assert isinstance(env, AsyncVectorEnv)
            assert env.metadata["autoreset_mode"] == AutoresetMode.SAME_STEP
            assert env.effective_config()["async_envs"] is True
        finally:
            env.close()

    def test_sync_counter_factory_keeps_call_order(self) -> None:
        env = vectorize_env(_CounterCartPoleFactory(), num_envs=2)
        try:
            obs, _ = env.reset(seed=[0, 1])
            assert obs[0, 0] == 0.0
            assert obs[1, 0] == 1.0
        finally:
            env.close()

    def test_async_counter_factory_keeps_call_order(self) -> None:
        env = vectorize_env(_CounterCartPoleFactory(), num_envs=2, async_envs=True)
        try:
            obs, _ = env.reset(seed=[0, 1])
            assert obs[0, 0] == 0.0
            assert obs[1, 0] == 1.0
        finally:
            env.close()

    def test_async_sequence_factories_keep_distinct_tags(self) -> None:
        env = vectorize_env(
            [_make_tagged_cartpole_0, _make_tagged_cartpole_1],
            num_envs=2, async_envs=True)
        try:
            obs, _ = env.reset(seed=[0, 1])
            assert obs[0, 0] == 0.0
            assert obs[1, 0] == 1.0
        finally:
            env.close()

    def test_async_reset_step_are_batched(self) -> None:
        env = vectorize_env("CartPole-v1", num_envs=2, async_envs=True)
        try:
            obs, _ = env.reset(seed=[0, 1])
            assert obs.shape == (2, 4)
            obs, reward, terminated, truncated, info = env.step(env.action_space.sample())
            assert obs.shape == (2, 4)
            assert reward.shape == (2,)
            assert terminated.shape == (2,)
            assert truncated.shape == (2,)
        finally:
            env.close()

    def test_async_close_reaps_workers(self) -> None:
        before = _child_pids()
        env = vectorize_env("CartPole-v1", num_envs=2, async_envs=True)
        try:
            env.reset(seed=[0, 1])
        finally:
            env.close()
        assert _child_pids() <= before

    def test_async_timelimit_exposes_final_obs(self) -> None:
        env = vectorize_env(_make_timelimit_cartpole, num_envs=2, async_envs=True)
        try:
            env.reset(seed=[0, 1])
            env.step(env.action_space.sample())
            _obs, _rew, _term, truncated, info = env.step(env.action_space.sample())
            assert truncated.all()
            last = get_last_obs(info, 2, (4,), torch.device("cpu"))
            assert last is not None
            assert last.shape == (2, 4)
        finally:
            env.close()

    def test_async_worker_crash_raises_and_reaps(self) -> None:
        before = _child_pids()
        env = vectorize_env(CrashOnSecondStep, num_envs=2, async_envs=True)
        try:
            env.reset()
            env.step(env.action_space.sample())
            with pytest.raises(RuntimeError, match="worker exploded"):
                env.step(env.action_space.sample())
        finally:
            env.close()
        assert _child_pids() <= before
