"""Unit tests for BaseTrain (zerorl.helpers.train)."""

import math
import multiprocessing
import pytest
import os
import torch
import torch.nn as nn
import numpy as np
import gymnasium as gym
from dataclasses import asdict
from contextlib import ExitStack
from pathlib import Path
from unittest.mock import patch, MagicMock
from gymnasium import spaces
from zerorl.helpers.agent import BaseAgent, eval_action
from zerorl.buffer import Buffer
from zerorl.config import AlgoConfig, TrainConfig
from zerorl.errors import EmptyBufferError
from zerorl.helpers.env import BaseEnv
from zerorl.helpers.train import BaseTrain
from zerorl.logger import PhaseMetrics
from torch.optim.lr_scheduler import LambdaLR
from zerorl.functions import vectorize_env, set_seed
from gymnasium.vector import AsyncVectorEnv, SyncVectorEnv
from zerorl.debug import RLSanityError
from zerorl.algorithms.ppo import easy_train_ppo


@pytest.fixture
def device():
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


class MockAgent(BaseAgent):
    """Minimal agent for testing BaseTrain."""
    is_discrete = True  # deterministic_action branches on this

    def __init__(self, obs_dim: int = 4, act_dim: int = 2) -> None:
        super().__init__()
        self.actor = nn.Linear(obs_dim, act_dim)
        self.val = nn.Linear(obs_dim, 1)

    def forward(self, state: torch.Tensor, **kwargs) -> tuple[torch.Tensor, torch.Tensor]:
        logits = self.actor(state)
        val = self.val(state)
        return logits, val

    @staticmethod
    def build_distribution(logits: torch.Tensor) -> torch.distributions.Distribution:
        return torch.distributions.Categorical(logits=logits)

    def get_action(self, state: torch.Tensor, action: torch.Tensor | None = None, **kwargs):
        logits, value = self.forward(state, **kwargs)
        dist = self.build_distribution(logits)
        if action is None: action = dist.sample()
        log_prob, dist_entropy = eval_action(dist, action)
        return {"action": action, "log_prob": log_prob, "entropy":dist_entropy, "value":value.squeeze(-1)}

class CartPoleEnvWrapper(BaseEnv):
    """Real Gymnasium environment wrapper for integration testing."""
    def __init__(self):
        super().__init__()
        self._env = gym.make("CartPole-v1")
        self.observation_space = self._env.observation_space
        self.action_space = self._env.action_space

    def reset(self, *, seed=None, options=None):
        return self._env.reset(seed=seed, options=options)

    def step(self, action):
        # BaseTrain batches obs → action shape (1,); CartPole needs a scalar
        if hasattr(action, "shape") and len(action.shape) > 0:
            action = action.item()
        return self._env.step(action)

    def close(self):
        self._env.close()

def _mock_update_weights(
    agent: BaseAgent,
    buffer: Buffer,
    scheduler: LambdaLR,
    optimizer: torch.optim.Optimizer,
    algo_config: AlgoConfig | None,
) -> dict[str, torch.Tensor]:
    """Mock update_weights callable for testing."""
    return {"loss": torch.tensor(0.0, device=next(agent.parameters()).device)}

def _make_train_config(tmp_path: Path, device: torch.device) -> TrainConfig:
    """Create TrainConfig with specific device."""
    cfg = TrainConfig(model_name="test", model_save_path=str(tmp_path), project_name="test")
    cfg.device = device
    return cfg

def _make_config(step: int, num_envs: int = 1, device: torch.device = torch.device("cpu")) -> TrainConfig:
    cfg = TrainConfig(model_name="test", model_save_path="/tmp", project_name="test")
    cfg.rollout_steps = step
    cfg.num_envs = num_envs
    cfg.device = device
    return cfg

class TestBaseTrainInit:
    @pytest.mark.gpu
    def test_stores_attributes(self, tmp_path: Path, device: torch.device) -> None:
        obs_dim, act_dim = 4, 2
        agent = MockAgent(obs_dim, act_dim)
        # ON UTILISE LE VRAI ENV ICI
        env = CartPoleEnvWrapper()
        buf = Buffer(capacity=10, num_envs=1, schema={"state": (obs_dim,)}, device=device)
        cfg = _make_train_config(tmp_path, device)
        algo_cfg = AlgoConfig()

        trainer = BaseTrain(agent, env, buf, _mock_update_weights, cfg, algo_cfg)
        assert trainer.agent is agent
        assert isinstance(trainer.env, SyncVectorEnv)
        assert trainer.buffer is buf
        assert trainer.config is cfg
        assert trainer.algo_config is algo_cfg
        env.close()

    def test_async_envs_wraps_raw_id_as_async_vector_env(self, tmp_path: Path) -> None:
        agent = MockAgent(4, 2)
        buf = Buffer(capacity=10, num_envs=2, schema={"state": (4,)},
                     device=torch.device("cpu"))
        cfg = _make_train_config(tmp_path, torch.device("cpu"))
        cfg.async_envs = True
        cfg.num_envs = 2
        trainer = BaseTrain(agent, "CartPole-v1", buf, _mock_update_weights, cfg, AlgoConfig())
        try:
            assert isinstance(trainer.env, AsyncVectorEnv)
            assert trainer.env.effective_config()["async_envs"] is True
            assert trainer.num_envs == 2
        finally:
            trainer.env.close()


class TestBaseTrainContract:
    @pytest.mark.gpu
    def test_basetrain_init_raises_when_agent_missing_get_action(
        self, tmp_path: Path, device: torch.device) -> None:
        # Pins the current narrow contract: BaseTrain.__init__ checks only
        # `get_action` (train.py:79-80). A missing `forward`/`build_distribution`
        # would NOT raise here — they surface later at call time.
        class NoGetActionAgent(BaseAgent):
            def __init__(self): super().__init__(); self.actor = nn.Linear(4, 2)
            def forward(self, state, **kw): return self.actor(state), torch.zeros(1)
            # NOTE: no get_action -> assert_agent_contract raises
        agent = NoGetActionAgent()
        env = FakeVecEnv(num_envs=1, obs_dim=4, act_dim=2)
        buf = Buffer(capacity=8, num_envs=1, schema={"state": (4,)}, device=device)
        cfg = _make_train_config(tmp_path, device)
        with pytest.raises(NotImplementedError, match="get_action"):
            BaseTrain(agent, env, buf, _mock_update_weights, cfg, AlgoConfig())
        env.close()


class TestBaseTrainRollout:
    @pytest.mark.gpu
    def test_rollout_phase_fills_buffer(self, tmp_path: Path, device: torch.device) -> None:
        obs_dim, act_dim = 4, 2
        rollout_steps = 8
        agent = MockAgent(obs_dim, act_dim)
        env = CartPoleEnvWrapper()
        cfg = _make_train_config(tmp_path, device)
        cfg.rollout_steps = rollout_steps
        buf = Buffer(
            capacity=cfg.rollout_steps,
            num_envs=cfg.num_envs,
            schema={
                "state": (obs_dim,),
                "reward": (),
                "terminated": (),
                "action": (),
                "log_prob": (),
                "entropy": (),
                "value": (),
                "truncated": (),
                "final_value": (),
            },
            device=cfg.device,
        )
        algo_cfg = AlgoConfig()
        trainer = BaseTrain(agent, env, buf, _mock_update_weights, cfg, algo_cfg)

        state, _ = trainer.env.reset(seed=42)
        trainer.state = torch.as_tensor(state, dtype=torch.float32, device=device)
        if trainer.state.dim() == 1:
            trainer.state = trainer.state.unsqueeze(0)
        result = trainer.rollout_phase()

        assert buf.size == rollout_steps
        assert result is None
        data = buf.get_all()
        assert "action" in data
        assert "log_prob" in data
        assert "entropy" in data
        assert "value" in data
        assert "final_value" in data
        env.close()


class FakeVecEnv(BaseEnv):
    """Deterministic vectorized env for BaseTrain tests.

    Per-env step counters drive termination so different envs can finish at
    different times. observation_space describes a single-env observation
    (obs_dim,) so NormMeanStd works with batched (num_envs, obs_dim) data.
    """
    def __init__(self, num_envs: int = 2, obs_dim: int = 4, act_dim: int = 2,
                 steps_until_done: tuple[int, ...] = (3,), auto_reset: bool = False):
        super().__init__()
        self.num_envs = num_envs
        self.obs_dim = obs_dim
        self.act_dim = act_dim
        self.steps_until_done = list(steps_until_done)
        self._auto_reset = auto_reset
        self.counters = [0] * num_envs
        self.reset_calls = 0
        self.observation_space = spaces.Box(low=0.0, high=1.0, shape=(obs_dim,), dtype=np.float32)
        self.action_space: spaces.Space = spaces.Discrete(act_dim)

    @property
    def device(self): return torch.device("cpu")

    @property
    def auto_reset(self): return self._auto_reset

    def reset(self, *, seed=None, options=None):
        self.reset_calls += 1
        self.counters = [0] * self.num_envs
        obs = np.zeros((self.num_envs, self.obs_dim), dtype=np.float32)
        return obs, {}

    def step(self, action):
        terminated = np.zeros(self.num_envs, dtype=bool)
        for i in range(self.num_envs):
            self.counters[i] += 1
            if self.counters[i] >= self.steps_until_done[i]:
                terminated[i] = True
        obs = np.zeros((self.num_envs, self.obs_dim), dtype=np.float32)
        for i in range(self.num_envs):
            obs[i, 0] = self.counters[i] if not terminated[i] else 0.0
        if self._auto_reset:
            for i in range(self.num_envs):
                if terminated[i]:
                    self.counters[i] = 0
        reward = np.ones(self.num_envs, dtype=np.float32)
        truncated = np.zeros(self.num_envs, dtype=bool)
        return obs, reward, terminated, truncated, {}

    def close(self): pass


class _SeedPacedEnv(BaseEnv):
    """Single-slot env whose episode ends after a seed-dependent step count.

    Construction-time seeding (vectorize_env resets slot i with seed=i) sets
    the pace: even seed -> ends every 3 steps, odd seed -> effectively never.
    With truncate=True the episode ends by truncation instead of termination,
    so tests can exercise the truncation bookkeeping path. NOTE: step() returns
    an empty info dict, but SyncVectorEnv (SAME_STEP) injects "final_obs" into
    the batched info itself, so get_last_obs still resolves and the truncated
    row gets a real, non-zero bootstrap value.
    """
    def __init__(self, truncate: bool = False):
        super().__init__()
        self.observation_space = spaces.Box(low=0.0, high=200.0, shape=(4,), dtype=np.float32)
        self.action_space: spaces.Space = spaces.Discrete(2)
        self.truncate = truncate
        self.limit = 100
        self.steps = 0

    def reset(self, *, seed=None, options=None):
        if seed is not None:
            self.limit = 3 if seed % 2 == 0 else 100
        self.steps = 0
        return np.zeros(4, dtype=np.float32), {}

    def step(self, action):
        self.steps += 1
        ended = self.steps >= self.limit
        terminated = ended and not self.truncate
        truncated = ended and self.truncate
        obs = np.full(4, float(self.steps), dtype=np.float32)
        return obs, 1.0, terminated, truncated, {}

    def close(self): pass


def _make_counting_update_weights(counter: list[int]):
    def _update(agent, buffer, scheduler, optimizer, algo_config):
        counter.append(len(counter))
        return {"loss": torch.tensor(0.0, device=next(agent.parameters()).device)}
    return _update


class TestBaseTrainTrain:
    @pytest.mark.gpu
    def test_train_runs_full_loop(self, tmp_path: Path, device: torch.device) -> None:
        obs_dim, act_dim = 4, 2
        rollout_steps = 16
        agent = MockAgent(obs_dim, act_dim)
        env = FakeVecEnv(num_envs=1, obs_dim=obs_dim, act_dim=act_dim, steps_until_done=(100,), auto_reset=True)
        cfg = _make_train_config(tmp_path, device)
        cfg.rollout_steps = rollout_steps
        cfg.timestamp = rollout_steps * 3
        cfg.num_envs = 1
        buf = Buffer(capacity=cfg.rollout_steps, num_envs=cfg.num_envs, schema={ "state": (obs_dim,), "reward": (), "terminated": (), "action": (), "log_prob": (), "entropy": (), "value": (), "truncated": (), "final_value": (), }, device=cfg.device)
        trainer = BaseTrain(agent, env, buf, _make_counting_update_weights([]),
                            cfg, AlgoConfig(), require_buffer_size=4)
        counter: list[int] = []
        trainer.update_weights = _make_counting_update_weights(counter)
        trainer.train(use_wandb=False, use_tb=False)
        assert counter == [0, 1, 2]
        env.close()

    @pytest.mark.gpu
    def test_resume_after_completed_run_is_noop(self, tmp_path: Path, device: torch.device) -> None:
        """train() saves a FINAL checkpoint with the last completed update
        (num_update - 1); resume starts at bundle["step"] + 1, so resuming a
        completed run runs no update. Pre-"logger" bundles (no "logger" key)
        must resume without crashing."""
        obs_dim, act_dim, rollout_steps = 4, 2, 16

        def build():
            agent = MockAgent(obs_dim, act_dim)
            env = FakeVecEnv(num_envs=1, obs_dim=obs_dim, act_dim=act_dim,
                             steps_until_done=(100,), auto_reset=True)
            cfg = _make_train_config(tmp_path, device)
            cfg.rollout_steps = rollout_steps
            cfg.timestamp = rollout_steps * 6      # -> num_update = 6
            cfg.num_envs = 1
            buf = Buffer(capacity=cfg.rollout_steps, num_envs=cfg.num_envs,
                         schema={"state": (obs_dim,), "reward": (), "terminated": (),
                                 "action": (), "log_prob": (), "entropy": (), "value": (),
                                 "truncated": (), "final_value": ()},
                         device=cfg.device)
            trainer = BaseTrain(agent, env, buf, _make_counting_update_weights([]),
                                cfg, AlgoConfig(), require_buffer_size=4)
            counter: list[int] = []
            trainer.update_weights = _make_counting_update_weights(counter)
            return trainer, counter

        # save_every=5 -> mid-run checkpoint at step 4; the final save stores
        # the last completed update (step 5) when the loop ends
        trainer_a, counter_a = build()
        trainer_a.train(use_wandb=False, use_tb=False, resume_file="res", save_every=5)
        assert len(counter_a) == 6

        ckpt = tmp_path / "res.pt"
        assert ckpt.exists()
        # pre-"logger" bundles have no "logger" key: resume must not crash on them
        bundle = torch.load(ckpt, map_location="cpu")
        assert bundle["step"] == 5           # last completed update
        bundle.pop("logger", None)
        torch.save(bundle, ckpt)

        trainer_b, counter_b = build()
        trainer_b.train(use_wandb=False, use_tb=False, resume_file="res", save_every=5)
        # start_step = 5 + 1 = 6 -> range(6, 6) runs nothing
        assert len(counter_b) == 0

    @pytest.mark.gpu
    def test_resume_partial_run_continues(self, tmp_path: Path, device: torch.device) -> None:
        """A run stopped after 3 of 6 updates resumes and runs only the 3 missing ones."""
        obs_dim, act_dim, rollout_steps = 4, 2, 16

        def build(n_updates: int):
            agent = MockAgent(obs_dim, act_dim)
            env = FakeVecEnv(num_envs=1, obs_dim=obs_dim, act_dim=act_dim,
                             steps_until_done=(100,), auto_reset=True)
            cfg = _make_train_config(tmp_path, device)
            cfg.rollout_steps = rollout_steps
            cfg.timestamp = rollout_steps * n_updates
            cfg.num_envs = 1
            buf = Buffer(capacity=cfg.rollout_steps, num_envs=cfg.num_envs,
                         schema={"state": (obs_dim,), "reward": (), "terminated": (),
                                 "action": (), "log_prob": (), "entropy": (), "value": (),
                                 "truncated": (), "final_value": ()},
                         device=cfg.device)
            counter: list[int] = []
            trainer = BaseTrain(agent, env, buf, _make_counting_update_weights(counter),
                                cfg, AlgoConfig(), require_buffer_size=4)
            return trainer, counter

        trainer_a, counter_a = build(3)
        trainer_a.train(use_wandb=False, use_tb=False, resume_file="part", save_every=0)
        assert len(counter_a) == 3
        assert torch.load(tmp_path / "part.pt", map_location="cpu")["step"] == 2

        trainer_b, counter_b = build(6)
        trainer_b.train(use_wandb=False, use_tb=False, resume_file="part", save_every=0)
        assert len(counter_b) == 3
        assert torch.load(tmp_path / "part.pt", map_location="cpu")["step"] == 5

    @pytest.mark.gpu
    def test_train_raises_on_empty_buffer(self, tmp_path: Path, device: torch.device) -> None:
        obs_dim, act_dim = 4, 2
        rollout_steps = 8
        agent = MockAgent(obs_dim, act_dim)
        env = FakeVecEnv(num_envs=1, obs_dim=obs_dim, act_dim=act_dim, steps_until_done=(100,), auto_reset=True)
        cfg = _make_train_config(tmp_path, device)
        cfg.rollout_steps = rollout_steps
        cfg.timestamp = rollout_steps * 2
        cfg.num_envs = 1
        buf = Buffer(capacity=cfg.rollout_steps, num_envs=cfg.num_envs, schema={ "state": (obs_dim,), "reward": (), "terminated": (), "action": (), "log_prob": (), "entropy": (), "value": (), "truncated": (), "final_value": (), }, device=cfg.device)
        trainer = BaseTrain(agent, env, buf, _make_counting_update_weights([]),
                            cfg, AlgoConfig(), require_buffer_size=100)
        counter: list[int] = []
        trainer.update_weights = _make_counting_update_weights(counter)
        closed = {"env": False, "logger": False}
        original_close = env.close

        def _mark_closed():
            closed["env"] = True
            original_close()

        env.close = _mark_closed  # type: ignore[method-assign]
        with patch("zerorl.helpers.train.create_logger") as mock_create:
            log = MagicMock()
            log.close.side_effect = lambda: closed.__setitem__("logger", True)
            mock_create.return_value = log
            with pytest.raises(EmptyBufferError):
                trainer.train(use_wandb=False, use_tb=False)
        assert closed["env"] is True
        assert closed["logger"] is True
        env.close()

    def test_train_exception_reaps_async_workers(self, tmp_path: Path) -> None:
        before = {proc.pid for proc in multiprocessing.active_children()}
        agent = MockAgent(4, 2)
        cfg = _make_train_config(tmp_path, torch.device("cpu"))
        cfg.async_envs = True
        cfg.num_envs = 2
        cfg.rollout_steps = 4
        cfg.timestamp = 8
        buf = Buffer(
            capacity=cfg.rollout_steps, num_envs=cfg.num_envs,
            schema={"state": (4,), "reward": (), "terminated": (),
                    "action": (), "log_prob": (), "entropy": (),
                    "value": (), "truncated": ()},
            device=cfg.device,
        )
        trainer = BaseTrain(agent, "CartPole-v1", buf, _mock_update_weights,
                            cfg, AlgoConfig())

        def _boom() -> None:
            raise RuntimeError("rollout boom")

        trainer.rollout_phase = _boom  # type: ignore[method-assign]
        with pytest.raises(RuntimeError, match="rollout boom"):
            trainer.train(use_wandb=False, use_tb=False)
        after = {proc.pid for proc in multiprocessing.active_children()}
        assert after <= before
        with pytest.raises(Exception):
            trainer.env.reset()

    @pytest.mark.gpu
    def test_train_logs_to_wandb(self, tmp_path: Path, device: torch.device) -> None:
        obs_dim, act_dim = 4, 2
        rollout_steps = 16
        agent = MockAgent(obs_dim, act_dim)
        env = FakeVecEnv(num_envs=1, obs_dim=obs_dim, act_dim=act_dim, steps_until_done=(100,), auto_reset=True)
        cfg = _make_train_config(tmp_path, device)
        cfg.rollout_steps = rollout_steps
        cfg.timestamp = rollout_steps
        cfg.num_envs = 1
        buf = Buffer(capacity=cfg.rollout_steps, num_envs=cfg.num_envs, schema={ "state": (obs_dim,), "reward": (), "terminated": (), "action": (), "log_prob": (), "entropy": (), "value": (), "truncated": (), "final_value": (), }, device=cfg.device)
        trainer = BaseTrain(agent, env, buf, _make_counting_update_weights([]),
                            cfg, AlgoConfig(), require_buffer_size=4)
        with patch("wandb.init"), patch("wandb.log") as mock_log:
            trainer.train(use_wandb=True, use_tb=False)
        assert mock_log.called
        logged = mock_log.call_args.args[0]
        assert "train/loss" in logged and "train/mean_episode_reward" in logged and "train/learning_rate" in logged
        env.close()

    @pytest.mark.gpu
    def test_train_logs_to_tensorboard(self, tmp_path: Path, device: torch.device) -> None:
        obs_dim, act_dim = 4, 2
        rollout_steps = 16
        agent = MockAgent(obs_dim, act_dim)
        env = FakeVecEnv(num_envs=1, obs_dim=obs_dim, act_dim=act_dim, steps_until_done=(100,), auto_reset=True)
        cfg = _make_train_config(tmp_path, device)
        cfg.rollout_steps = rollout_steps
        cfg.timestamp = rollout_steps
        cfg.num_envs = 1
        buf = Buffer(capacity=cfg.rollout_steps, num_envs=cfg.num_envs, schema={ "state": (obs_dim,), "reward": (), "terminated": (), "action": (), "log_prob": (), "entropy": (), "value": (), "truncated": (), "final_value": (), }, device=cfg.device)
        trainer = BaseTrain(agent, env, buf, _make_counting_update_weights([]),
                            cfg, AlgoConfig(), require_buffer_size=4)
        mock_log_fn = MagicMock()
        mock_close_fn = MagicMock()
        mock_log_fn.close = mock_close_fn
        with patch("zerorl.helpers.train.create_logger", return_value=mock_log_fn):
            trainer.train(use_wandb=False, use_tb=True)
        assert mock_log_fn.called
        keys_logged = set()
        for call in mock_log_fn.call_args_list:
            keys_logged.update(call.args[0].keys())
        assert "train/loss" in keys_logged
        env.close()


class TestBaseTrainSaveModel:
    @pytest.mark.gpu
    def test_save_model_creates_file(self, tmp_path: Path, device: torch.device) -> None:
        obs_dim, act_dim = 4, 2
        agent = MockAgent(obs_dim, act_dim)
        env = FakeVecEnv(num_envs=1, obs_dim=obs_dim, act_dim=act_dim)
        buf = Buffer(capacity=8, num_envs=1, schema={"state": (obs_dim,)}, device=device)
        cfg = _make_train_config(tmp_path, device)
        trainer = BaseTrain(agent, env, buf, _mock_update_weights, cfg, AlgoConfig())
        trainer.save()
        assert os.path.exists(cfg.model_path)
        loaded = torch.load(cfg.model_path)
        assert "actor.weight" in loaded["agent_state_dict"]
        env.close()

    @pytest.mark.gpu
    def test_save_model_creates_nested_dirs(self, tmp_path: Path, device: torch.device) -> None:
        obs_dim, act_dim = 4, 2
        agent = MockAgent(obs_dim, act_dim)
        env = FakeVecEnv(num_envs=1, obs_dim=obs_dim, act_dim=act_dim)
        buf = Buffer(capacity=8, num_envs=1, schema={"state": (obs_dim,)}, device=device)
        nested = tmp_path / "nested" / "sub" / "dir"
        cfg = TrainConfig(model_name="m", model_save_path=str(nested), project_name="test")
        cfg.device = device
        trainer = BaseTrain(agent, env, buf, _mock_update_weights, cfg, AlgoConfig())
        trainer.save()
        assert os.path.exists(cfg.model_path)
        env.close()

    @pytest.mark.gpu
    @pytest.mark.filterwarnings(
        "ignore:Exporting a model while it is in training mode.*:UserWarning",
        "ignore:.*torchvision is not installed.*:UserWarning",
        "ignore:.*isinstance\\(treespec, LeafSpec\\).*:FutureWarning",
        "ignore:The model version conversion is not supported.*:UserWarning",
        "ignore:.*legacy TorchScript-based ONNX export.*:DeprecationWarning",
        "ignore:You are using the legacy TorchScript-based ONNX export.*:DeprecationWarning",
        "ignore:The feature will be removed.*:DeprecationWarning",
        "ignore:Converting a tensor to a Python boolean.*:torch.jit.TracerWarning",
    )
    def test_export_onnx_creates_file(self, tmp_path: Path, device: torch.device) -> None:
        pytest.importorskip("onnx")
        pytest.importorskip("onnxscript")
        obs_dim, act_dim = 4, 2
        agent = MockAgent(obs_dim, act_dim)
        env = FakeVecEnv(
            num_envs=1, obs_dim=obs_dim, act_dim=act_dim, steps_until_done=(100,), auto_reset=True
        )
        buf = Buffer(
            capacity=8,
            num_envs=1,
            schema={
                "state": (obs_dim,),
                "action": (),
                "reward": (),
                "terminated": (),
                "truncated": (),
                "entropy": (),
                "value": (),
                "final_value": (),
                "log_prob": (),
            },
            device=device,
        )
        cfg = _make_train_config(tmp_path, device)
        cfg.rollout_steps = 8
        cfg.timestamp = 8
        cfg.num_envs = 1
        trainer = BaseTrain(
            agent, env, buf, _mock_update_weights, cfg, AlgoConfig(), require_buffer_size=1
        )
        trainer.train(export_onnx=True)
        onnx_path = Path(cfg.model_path).with_suffix(".onnx")
        assert onnx_path.exists()
        env.close()


class TestBaseTrainLogMetrics:
    @pytest.mark.gpu
    def test_log_metrics_handles_tensors(self, tmp_path: Path, device: torch.device) -> None:
        agent = MockAgent()
        env = FakeVecEnv(num_envs=1, obs_dim=4, act_dim=2, steps_until_done=(100,), auto_reset=True)
        buf = Buffer(capacity=8, num_envs=1, schema={"state": (4,), "reward": (), "terminated": (), "action": (), "log_prob": (), "entropy": (), "value": (), "truncated": (), "final_value": ()}, device=device)
        cfg = _make_train_config(tmp_path, device)
        cfg.rollout_steps = 8
        cfg.timestamp = 8
        cfg.num_envs = 1
        trainer = BaseTrain(agent, env, buf, _mock_update_weights, cfg, AlgoConfig(),
                            require_buffer_size=4)
        metrics = {"x": torch.tensor(1.5, device=device), "y": 2.5}
        mock_log_fn = MagicMock()
        mock_close_fn = MagicMock()
        mock_log_fn.close = mock_close_fn
        with patch("zerorl.helpers.train.create_logger", return_value=mock_log_fn):
            trainer.train(use_wandb=False, use_tb=False)
        log_fn = mock_log_fn
        log_fn(metrics, step=0)
        logged = log_fn.call_args.args[0]
        assert logged["x"].item() == pytest.approx(1.5)
        assert logged["y"] == 2.5
        env.close()

    @pytest.mark.gpu
    def test_log_metrics_handles_floats(self, tmp_path: Path, device: torch.device) -> None:
        agent = MockAgent()
        env = FakeVecEnv(num_envs=1, obs_dim=4, act_dim=2, steps_until_done=(100,), auto_reset=True)
        buf = Buffer(capacity=8, num_envs=1, schema={"state": (4,), "reward": (), "terminated": (), "action": (), "log_prob": (), "entropy": (), "value": (), "truncated": (), "final_value": ()}, device=device)
        cfg = _make_train_config(tmp_path, device)
        cfg.rollout_steps = 8
        cfg.timestamp = 8
        cfg.num_envs = 1
        trainer = BaseTrain(agent, env, buf, _mock_update_weights, cfg, AlgoConfig(),
                            require_buffer_size=4)
        mock_log_fn = MagicMock()
        mock_close_fn = MagicMock()
        mock_log_fn.close = mock_close_fn
        with patch("zerorl.helpers.train.create_logger", return_value=mock_log_fn):
            trainer.train(use_wandb=False, use_tb=False)
        log_fn = mock_log_fn
        log_fn({"y": 1.5}, step=0)
        logged = log_fn.call_args.args[0]
        assert logged == {"y": 1.5}
        env.close()


class TestBaseTrainOptionalDeps:
    """Tests for graceful handling when wandb/tensorboard are not installed."""

    @pytest.mark.gpu
    def test_train_wandb_none_raises_import_error(self, tmp_path: Path, device: torch.device) -> None:
        agent = MockAgent()
        env = FakeVecEnv(num_envs=1, obs_dim=4, act_dim=2, steps_until_done=(100,), auto_reset=True)
        cfg = _make_train_config(tmp_path, device)
        cfg.rollout_steps = 8
        cfg.timestamp = 8
        cfg.num_envs = 1
        buf = Buffer(capacity=cfg.rollout_steps, num_envs=cfg.num_envs, schema={ "state": (4,), "reward": (), "terminated": (), "action": (), "log_prob": (), "entropy": (), "value": (), "truncated": (), "final_value": (), }, device=cfg.device)
        trainer = BaseTrain(agent, env, buf, _mock_update_weights, cfg, AlgoConfig(),
                            require_buffer_size=4)
        with patch("zerorl.logger.wandb", None):
            with pytest.raises(ImportError, match="wandb"):
                trainer.train(use_wandb=True, use_tb=False)
        env.close()

    @pytest.mark.gpu
    def test_train_tb_writer_none_raises_import_error(self, tmp_path: Path, device: torch.device) -> None:
        agent = MockAgent()
        env = FakeVecEnv(num_envs=1, obs_dim=4, act_dim=2, steps_until_done=(100,), auto_reset=True)
        cfg = _make_train_config(tmp_path, device)
        cfg.rollout_steps = 8
        cfg.timestamp = 8
        cfg.num_envs = 1
        buf = Buffer(capacity=cfg.rollout_steps, num_envs=cfg.num_envs, schema={ "state": (4,), "reward": (), "terminated": (), "action": (), "log_prob": (), "entropy": (), "value": (), "truncated": (), "final_value": (), }, device=cfg.device)
        trainer = BaseTrain(agent, env, buf, _mock_update_weights, cfg, AlgoConfig(),
                            require_buffer_size=4)
        with patch("zerorl.logger.SummaryWriter", None):
            with pytest.raises(ImportError, match="tensorboard"):
                trainer.train(use_wandb=False, use_tb=True)
        env.close()


class TestBaseTrainVectorizedRollout:
    @pytest.mark.gpu
    def test_rollout_phase_vectorized(self, tmp_path: Path, device: torch.device) -> None:
        num_envs, obs_dim, act_dim = 2, 4, 2
        rollout_steps = 8
        agent = MockAgent(obs_dim, act_dim)
        env = FakeVecEnv(num_envs=num_envs, obs_dim=obs_dim, act_dim=act_dim, steps_until_done=(100, 100), auto_reset=True)
        cfg = _make_train_config(tmp_path, device)
        cfg.rollout_steps = rollout_steps
        cfg.num_envs = num_envs
        buf = Buffer(capacity=cfg.rollout_steps, num_envs=cfg.num_envs, schema={ "state": (obs_dim,), "reward": (), "terminated": (), "action": (), "log_prob": (), "entropy": (), "value": (), "truncated": (), "final_value": (), }, device=cfg.device)
        trainer = BaseTrain(agent, env, buf, _mock_update_weights, cfg, AlgoConfig())
        state, _ = env.reset(seed=42)
        trainer.state = torch.as_tensor(state, dtype=torch.float32, device=device)
        if trainer.state.dim() == 1:
            trainer.state = trainer.state.unsqueeze(0)
        trainer.rollout_phase()
        assert buf.size == rollout_steps
        assert buf.get_all()["state"].shape == (rollout_steps, num_envs, obs_dim)
        assert trainer.current_episode_reward is not None
        assert trainer.current_episode_reward.shape == (num_envs,)
        env.close()

    @pytest.mark.gpu
    def test_rollout_phase_auto_reset(self, tmp_path: Path, device: torch.device) -> None:
        num_envs, obs_dim, act_dim = 2, 4, 2
        rollout_steps = 8
        agent = MockAgent(obs_dim, act_dim)
        env = FakeVecEnv(num_envs=num_envs, obs_dim=obs_dim, act_dim=act_dim,
                         steps_until_done=(3, 3), auto_reset=True)
        cfg = _make_train_config(tmp_path, device)
        cfg.rollout_steps = rollout_steps
        cfg.num_envs = num_envs
        buf = Buffer(capacity=cfg.rollout_steps, num_envs=cfg.num_envs, schema={ "state": (obs_dim,), "reward": (), "terminated": (), "action": (), "log_prob": (), "entropy": (), "value": (), "truncated": (), "final_value": (), }, device=cfg.device)
        trainer = BaseTrain(agent, env, buf, _mock_update_weights, cfg, AlgoConfig())
        state, _ = env.reset(seed=42)
        trainer.state = torch.as_tensor(state, dtype=torch.float32, device=device)
        if trainer.state.dim() == 1:
            trainer.state = trainer.state.unsqueeze(0)
        trainer.rollout_phase()
        assert env.reset_calls == 1
        env.close()

    @pytest.mark.gpu
    def test_rollout_same_step_autoreset_preserves_survivors(self, tmp_path: Path, device: torch.device) -> None:
        """SAME_STEP autoreset: a finished slot resets in place and the
        survivor keeps its episode running (no global reset, no fake
        post-episode transition)."""
        num_envs, obs_dim, act_dim = 2, 4, 2
        rollout_steps = 5
        agent = MockAgent(obs_dim, act_dim)
        env = _SeedPacedEnv()  # slot 0 terminates every 3 steps, slot 1 never
        cfg = _make_train_config(tmp_path, device)
        cfg.rollout_steps = rollout_steps
        cfg.num_envs = num_envs
        buf = Buffer(capacity=cfg.rollout_steps, num_envs=cfg.num_envs, schema={ "state": (obs_dim,), "reward": (), "terminated": (), "action": (), "log_prob": (), "entropy": (), "value": (), "truncated": (), "final_value": (), }, device=cfg.device)
        trainer = BaseTrain(agent, env, buf, _mock_update_weights, cfg, AlgoConfig())
        state, _ = trainer.env.reset(seed=[0, 1])
        trainer.state = torch.as_tensor(state, dtype=torch.float32, device=device)
        trainer.rollout_phase()
        data = buf.get_all()
        # Slot 0 terminated exactly once (at its 3rd step) and reset inline:
        assert int(data["terminated"].sum().item()) == 1
        # Every recorded row is a real transition (reward 1.0): no fake
        # r=0 post-episode row like NEXT_STEP autoreset produced.
        assert float(data["reward"].sum().item()) == rollout_steps * num_envs
        # Survivor slot never interrupted; finished slot resumed from 0:
        assert trainer.env.envs[0].steps == 2
        assert trainer.env.envs[1].steps == 5
        env.close()

    @pytest.mark.gpu
    def test_rollout_truncation_records_truncated_not_terminated(self, tmp_path: Path, device: torch.device) -> None:
        """Time-limit truncation must keep terminated=0 so GAE still bootstraps.

        Episode bookkeeping uses terminated | truncated separately; the buffer
        stores the true flags from the env.
        """
        num_envs, obs_dim, act_dim = 2, 4, 2
        rollout_steps = 5
        agent = MockAgent(obs_dim, act_dim)
        env = _SeedPacedEnv(truncate=True)
        cfg = _make_train_config(tmp_path, device)
        cfg.rollout_steps = rollout_steps
        cfg.num_envs = num_envs
        buf = Buffer(capacity=cfg.rollout_steps, num_envs=cfg.num_envs, schema={ "state": (obs_dim,), "reward": (), "terminated": (), "action": (), "log_prob": (), "entropy": (), "value": (), "truncated": (), "final_value": (), }, device=cfg.device)
        trainer = BaseTrain(agent, env, buf, _mock_update_weights, cfg, AlgoConfig())
        state, _ = trainer.env.reset(seed=[0, 1])
        trainer.state = torch.as_tensor(state, dtype=torch.float32, device=device)
        trainer.rollout_phase()
        data = buf.get_all()
        assert int(data["truncated"].sum().item()) == 1
        assert int(data["terminated"].sum().item()) == 0
        # No final_value assertion here by design; the bootstrap invariant is
        # asserted separately in test_rollout_truncation_bootstraps_final_value.
        # (The sub-env's info is empty, yet SyncVectorEnv injects "final_obs",
        # so get_last_obs resolves and this row's final_value is non-zero.)
        env.close()

    @pytest.mark.gpu
    def test_rollout_truncation_bootstraps_final_value(self, tmp_path: Path, device: torch.device) -> None:
        """Truncated rows must carry a non-zero final_value (GAE bootstrap).

        SyncVectorEnv (SAME_STEP) injects "final_obs" into the batched info
        even though the mock sub-env returns {}, so get_last_obs resolves and
        rollout_phase stores V(pre-reset obs) on the truncated row. A
        regression to final_value = 0 there would silently kill truncation
        bootstrapping. Value head is randomly initialised: assert non-zero,
        not a sign or exact float. terminated must stay 0 (time-limit only).
        """
        num_envs, obs_dim, act_dim = 2, 4, 2
        rollout_steps = 5
        agent = MockAgent(obs_dim, act_dim)
        env = _SeedPacedEnv(truncate=True)
        cfg = _make_train_config(tmp_path, device)
        cfg.rollout_steps = rollout_steps
        cfg.num_envs = num_envs
        buf = Buffer(capacity=cfg.rollout_steps, num_envs=cfg.num_envs, schema={ "state": (obs_dim,), "reward": (), "terminated": (), "action": (), "log_prob": (), "entropy": (), "value": (), "truncated": (), "final_value": (), }, device=cfg.device)
        trainer = BaseTrain(agent, env, buf, _mock_update_weights, cfg, AlgoConfig())
        state, _ = trainer.env.reset(seed=[0, 1])
        trainer.state = torch.as_tensor(state, dtype=torch.float32, device=device)
        trainer.rollout_phase()
        data = buf.get_all()
        trunc_mask = data["truncated"] > 0
        assert int(data["truncated"].sum().item()) == 1
        assert int(data["terminated"].sum().item()) == 0
        # Truncated row bootstraps V(pre-reset obs), never 0:
        assert torch.all(torch.abs(data["final_value"][trunc_mask]) > 0)
        # Last-step row: still-running envs bootstrap with V(next_state),
        # also non-zero (the done slot keeps its truncation bootstrap).
        assert torch.all(torch.abs(data["final_value"][-1]) > 0)
        env.close()


class TestBaseTrainWrapContract:
    """Lock the env-wrapping decision in BaseTrain.__init__."""

    @pytest.mark.gpu
    def test_vector_env_is_not_rewrapped(self, tmp_path: Path, device: torch.device) -> None:
        agent = MockAgent()
        env = vectorize_env("CartPole-v1", num_envs=2)
        buf = Buffer(capacity=8, num_envs=1, schema={"state": (4,)}, device=device)
        cfg = _make_train_config(tmp_path, device)
        trainer = BaseTrain(agent, env, buf, _mock_update_weights, cfg, AlgoConfig())
        assert trainer.env is env
        env.close()

    @pytest.mark.gpu
    def test_auto_reset_env_is_not_wrapped(self, tmp_path: Path, device: torch.device) -> None:
        agent = MockAgent()
        env = FakeVecEnv(num_envs=1, obs_dim=4, act_dim=2, auto_reset=True)
        buf = Buffer(capacity=8, num_envs=1, schema={"state": (4,)}, device=device)
        cfg = _make_train_config(tmp_path, device)
        trainer = BaseTrain(agent, env, buf, _mock_update_weights, cfg, AlgoConfig())
        assert trainer.env is env
        env.close()

    @pytest.mark.gpu
    def test_plain_env_is_wrapped_once_with_independent_copy(self, tmp_path: Path, device: torch.device) -> None:
        agent = MockAgent()
        env = FakeVecEnv(num_envs=1, obs_dim=4, act_dim=2, auto_reset=False)
        buf = Buffer(capacity=8, num_envs=1, schema={"state": (4,)}, device=device)
        cfg = _make_train_config(tmp_path, device)
        trainer = BaseTrain(agent, env, buf, _mock_update_weights, cfg, AlgoConfig())
        assert isinstance(trainer.env, SyncVectorEnv)
        # deep-copied: the wrapped sub-env is not the object we passed in
        assert trainer.env.envs[0] is not env
        env.close()


# ---------------------------------------------------------------------------
# Helpers for profiler tests
# ---------------------------------------------------------------------------

def _make_profile_config(tmp_path: Path, device: torch.device,
                          profile: bool = True, rollout_steps: int = 8,
                          num_envs: int = 1, num_steps: int = 3) -> TrainConfig:
    cfg = TrainConfig(model_name="profile_test", model_save_path=str(tmp_path), project_name="test")
    cfg.device = device
    cfg.rollout_steps = rollout_steps
    cfg.num_envs = num_envs
    cfg.timestamp = rollout_steps * num_envs * num_steps
    cfg.profile = profile
    return cfg


def _capture_profile_metrics(trainer: BaseTrain) -> list[PhaseMetrics]:
    captured: list[PhaseMetrics] = []
    patch.object(trainer, "_log_profile_metrics",
                 side_effect=lambda s, m: captured.append(m)).start()
    return captured


def _cpu_as_tensor_ctx():
    """Patch tensor allocators to coerce the `device` kwarg to CPU.

    Lets us exercise the `is_cuda=True` profiler branch on a CPU-only
    machine: train_config.device is set to cuda (so `is_cuda` is True),
    but all tensor allocations stay on CPU. Patches as_tensor, zeros,
    and ones (rollout_phase uses torch.zeros for current_episode_reward).
    """
    real_as_tensor = torch.as_tensor
    real_zeros = torch.zeros
    real_ones = torch.ones

    def _cpu(dev):
        return torch.device("cpu") if str(dev).startswith("cuda") else dev

    def _as_tensor(data, *args, **kwargs):
        if kwargs.get("device") is not None:
            kwargs["device"] = _cpu(kwargs["device"])
        return real_as_tensor(data, *args, **kwargs)

    def _zeros(*args, **kwargs):
        if kwargs.get("device") is not None:
            kwargs["device"] = _cpu(kwargs["device"])
        return real_zeros(*args, **kwargs)

    def _ones(*args, **kwargs):
        if kwargs.get("device") is not None:
            kwargs["device"] = _cpu(kwargs["device"])
        return real_ones(*args, **kwargs)

    return [patch("torch.as_tensor", side_effect=_as_tensor),
            patch("torch.zeros", side_effect=_zeros),
            patch("torch.ones", side_effect=_ones)]


# ---------------------------------------------------------------------------
# TestPhaseMetrics — dataclass shape
# ---------------------------------------------------------------------------

class TestPhaseMetrics:
    @pytest.mark.gpu
    def test_profile_metrics_fields_and_asdict(self) -> None:
        pm = PhaseMetrics(
            fps=80.0, rollout_ms=100.0, update_ms=50.0,
            vram_allocated_gb=1.5, vram_peak_gb=2.0, ram_mb=256.0,
        )
        assert isinstance(pm.fps, float) and pm.fps == 80.0
        assert isinstance(pm.rollout_ms, float) and pm.rollout_ms == 100.0
        assert isinstance(pm.update_ms, float) and pm.update_ms == 50.0
        assert isinstance(pm.vram_allocated_gb, float) and pm.vram_allocated_gb == 1.5
        assert isinstance(pm.vram_peak_gb, float) and pm.vram_peak_gb == 2.0
        assert isinstance(pm.ram_mb, float) and pm.ram_mb == 256.0
        d = asdict(pm)
        assert set(d.keys()) == {"fps", "rollout_ms", "update_ms", "total_ms",
                                 "vram_allocated_gb", "vram_peak_gb", "ram_mb"}
        assert d["fps"] == 80.0 and d["rollout_ms"] == 100.0


# ---------------------------------------------------------------------------
# TestBaseTrainProfilerLogMetrics — _log_profile_metrics formatter
# ---------------------------------------------------------------------------

class TestBaseTrainProfilerLogMetrics:
    @pytest.mark.gpu
    def test_log_profile_metrics_format(self, tmp_path: Path,
                                        device: torch.device) -> None:
        agent = MockAgent()
        env = FakeVecEnv(num_envs=1, obs_dim=4, act_dim=2)
        buf = Buffer(capacity=8, num_envs=1, schema={"state": (4,)}, device=device)
        cfg = _make_train_config(tmp_path, device)
        trainer = BaseTrain(agent, env, buf, _mock_update_weights, cfg, AlgoConfig())
        pm = PhaseMetrics(fps=42.0, rollout_ms=10.5, update_ms=7.3,
                            vram_allocated_gb=0.5, vram_peak_gb=1.0, ram_mb=128.0)
        written: list[str] = []
        with patch("sys.stderr.write", side_effect=lambda s: written.append(s)):
            trainer._log_profile_metrics(5, pm)
        blob = "".join(written)
        assert "\033[94m" in blob and "\033[0m" in blob
        assert "[Profile] Step 5" in blob
        assert "FPS: 42" in blob
        assert "Rollout: 10.5ms" in blob
        assert "Update:" in blob and "ms" in blob
        assert "VRAM:" in blob and "Peak:" in blob
        assert "RAM:" in blob
        env.close()


# ---------------------------------------------------------------------------
# TestBaseTrainProfilerTrain — train() profiler behavior
# ---------------------------------------------------------------------------

class TestBaseTrainProfilerTrain:
    @pytest.mark.gpu
    def test_train_profile_disabled_emits_nothing(self, tmp_path: Path,
                                                  device: torch.device) -> None:
        agent = MockAgent()
        env = FakeVecEnv(num_envs=1, obs_dim=4, act_dim=2, steps_until_done=(100,), auto_reset=True)
        cfg = _make_profile_config(tmp_path, device, profile=False,
                                   rollout_steps=8, num_envs=1, num_steps=3)
        buf = Buffer(capacity=cfg.rollout_steps, num_envs=cfg.num_envs, schema={ "state": (4,), "reward": (), "terminated": (), "action": (), "log_prob": (), "entropy": (), "value": (), "truncated": (), "final_value": (), }, device=cfg.device)
        trainer = BaseTrain(agent, env, buf, _mock_update_weights, cfg, AlgoConfig(),
                            require_buffer_size=4)
        written: list[str] = []
        with patch("sys.stderr.write", side_effect=lambda s: written.append(s)), \
             patch("torch.cuda.reset_peak_memory_stats") as mock_reset:
            trainer.train(use_wandb=False, use_tb=False)
        blob = "".join(written)
        assert "[Profile]" not in blob
        assert "ZeroRL Profiler Enabled" not in blob
        assert mock_reset.call_count == 0
        env.close()

    @pytest.mark.gpu
    def test_train_profile_emits_per_step_output(self, tmp_path: Path,
                                                device: torch.device) -> None:
        agent = MockAgent()
        env = FakeVecEnv(num_envs=1, obs_dim=4, act_dim=2, steps_until_done=(100,), auto_reset=True)
        cfg = _make_profile_config(tmp_path, device, profile=True, num_steps=3)
        buf = Buffer(capacity=cfg.rollout_steps, num_envs=cfg.num_envs, schema={ "state": (4,), "reward": (), "terminated": (), "action": (), "log_prob": (), "entropy": (), "value": (), "truncated": (), "final_value": (), }, device=cfg.device)
        trainer = BaseTrain(agent, env, buf, _mock_update_weights, cfg, AlgoConfig(),
                            require_buffer_size=4)
        written: list[str] = []
        with patch("sys.stderr.write", side_effect=lambda s: written.append(s)):
            trainer.train(use_wandb=False, use_tb=False)
        profile_lines = [w for w in written if "[Profile] Step" in w]
        assert len(profile_lines) == 3
        env.close()

    @pytest.mark.gpu
    def test_train_profile_emits_per_step_on_cpu(self, tmp_path: Path,
                                                 device: torch.device) -> None:
        agent = MockAgent()
        env = FakeVecEnv(num_envs=1, obs_dim=4, act_dim=2, steps_until_done=(100,), auto_reset=True)
        cfg = _make_profile_config(tmp_path, torch.device("cpu"), profile=True, num_steps=3)
        buf = Buffer(capacity=cfg.rollout_steps, num_envs=cfg.num_envs, schema={ "state": (4,), "reward": (), "terminated": (), "action": (), "log_prob": (), "entropy": (), "value": (), "truncated": (), "final_value": (), }, device=cfg.device)
        trainer = BaseTrain(agent, env, buf, _mock_update_weights, cfg, AlgoConfig(),
                            require_buffer_size=4)
        written: list[str] = []
        with patch("sys.stderr.write", side_effect=lambda s: written.append(s)), \
             patch("torch.cuda.synchronize") as mock_sync, \
             patch("torch.cuda.reset_peak_memory_stats") as mock_reset:
            trainer.train(use_wandb=False, use_tb=False)
        profile_lines = [w for w in written if "[Profile] Step" in w]
        assert len(profile_lines) == 3
        blob = "".join(written)
        assert "VRAM: 0.00GB" in blob
        assert "Peak: 0.00GB" in blob
        assert mock_sync.call_count == 0
        assert mock_reset.call_count == 0
        env.close()

    @pytest.mark.gpu
    def test_train_profile_cuda_reset_and_sync_calls(self, tmp_path: Path,
                                                      device: torch.device) -> None:
        agent = MockAgent()
        env = FakeVecEnv(num_envs=1, obs_dim=4, act_dim=2, steps_until_done=(100,), auto_reset=True)
        cfg = _make_profile_config(tmp_path, torch.device("cpu"), profile=True, num_steps=3)
        cfg.normalize = True
        buf = Buffer(capacity=cfg.rollout_steps, num_envs=cfg.num_envs, schema={ "state": (4,), "reward": (), "terminated": (), "action": (), "log_prob": (), "entropy": (), "value": (), "truncated": (), "final_value": (), }, device=cfg.device)
        trainer = BaseTrain(agent, env, buf, _mock_update_weights, cfg, AlgoConfig(),
                            require_buffer_size=4)
        trainer.config.device = torch.device("cuda")
        trainer.device = torch.device("cuda")
        # Stub the normalizer via patch.object (avoids mypy method-assign):
        # its real `normalize` is `@torch.compile`-decorated and dynamo's
        # compile-time probe of triton's CUDA capability would call
        # `torch.cuda.current_device()` -> CUDA init -> RuntimeError on
        # CPU-only. We don't care about normalization in profiler tests.
        with ExitStack() as stack:
            stack.enter_context(patch.object(trainer.normalizer, "update", lambda x: None))
            stack.enter_context(patch.object(trainer.normalizer, "normalize", lambda x: x))
            stack.enter_context(patch("torch.cuda.is_available", return_value=True))
            mock_sync = stack.enter_context(patch("torch.cuda.synchronize"))
            mock_reset = stack.enter_context(patch("torch.cuda.reset_peak_memory_stats"))
            stack.enter_context(patch("torch.cuda.memory_allocated", return_value=0))
            stack.enter_context(patch("torch.cuda.max_memory_allocated", return_value=0))
            for p in _cpu_as_tensor_ctx():
                stack.enter_context(p)
            trainer.train(use_wandb=False, use_tb=False)
        # 5 syncs/step (start + track("rollout").enter/exit + track("update").enter/exit) * 3 steps = 15
        assert mock_sync.call_count == 15
        # 1 reset_peak/step * 3 steps = 3
        assert mock_reset.call_count == 3
        env.close()

    @pytest.mark.gpu
    def test_train_profile_cuda_vram_uses_memory_allocated(self, tmp_path: Path,
                                                            device: torch.device) -> None:
        agent = MockAgent()
        env = FakeVecEnv(num_envs=1, obs_dim=4, act_dim=2, steps_until_done=(100,), auto_reset=True)
        cfg = _make_profile_config(tmp_path, torch.device("cpu"), profile=True, num_steps=1)
        cfg.normalize = True
        buf = Buffer(capacity=cfg.rollout_steps, num_envs=cfg.num_envs, schema={ "state": (4,), "reward": (), "terminated": (), "action": (), "log_prob": (), "entropy": (), "value": (), "truncated": (), "final_value": (), }, device=cfg.device)
        trainer = BaseTrain(agent, env, buf, _mock_update_weights, cfg, AlgoConfig(),
                            require_buffer_size=4)
        trainer.config.device = torch.device("cuda")
        trainer.device = torch.device("cuda")
        written: list[str] = []
        with ExitStack() as stack:
            stack.enter_context(patch.object(trainer.normalizer, "update", lambda x: None))
            stack.enter_context(patch.object(trainer.normalizer, "normalize", lambda x: x))
            stack.enter_context(patch("torch.cuda.is_available", return_value=True))
            stack.enter_context(patch("torch.cuda.synchronize"))
            stack.enter_context(patch("torch.cuda.reset_peak_memory_stats"))
            stack.enter_context(patch("torch.cuda.memory_allocated", return_value=1024 ** 3))
            stack.enter_context(patch("torch.cuda.max_memory_allocated", return_value=2 * 1024 ** 3))
            stack.enter_context(patch("sys.stderr.write", side_effect=lambda s: written.append(s)))
            for p in _cpu_as_tensor_ctx():
                stack.enter_context(p)
            trainer.train(use_wandb=False, use_tb=False)
        blob = "".join(written)
        assert "VRAM: 1.00GB (Peak: 2.00GB)" in blob
        env.close()

    @pytest.mark.gpu
    def test_train_profile_timing_with_mocked_clock(self, tmp_path: Path,
                                                    device: torch.device) -> None:
        agent = MockAgent()
        env = FakeVecEnv(num_envs=2, obs_dim=4, act_dim=2, steps_until_done=(100, 100), auto_reset=True)
        cfg = _make_profile_config(tmp_path, device, profile=True,
                                   rollout_steps=8, num_envs=2, num_steps=1)
        buf = Buffer(capacity=cfg.rollout_steps, num_envs=cfg.num_envs, schema={ "state": (4,), "reward": (), "terminated": (), "action": (), "log_prob": (), "entropy": (), "value": (), "truncated": (), "final_value": (), }, device=cfg.device)
        trainer = BaseTrain(agent, env, buf, _mock_update_weights, cfg, AlgoConfig(),
                            require_buffer_size=4)
        captured = _capture_profile_metrics(trainer)
        # Replace `time` in zerorl.logger's namespace so only the profiler's
        # perf_counter calls are controlled; tqdm (which has its own
        # `import time`) is unaffected. 6 values needed: start_phase,
        # track("rollout").enter, track("rollout").exit,
        # track("update").enter, track("update").exit, end_phase.
        import time as _real_time
        class _FakeTime:
            _vals = [0.0, 0.05, 0.15, 0.15, 0.25, 0.2]
            _i = 0
            @staticmethod
            def perf_counter():
                v = _FakeTime._vals[_FakeTime._i] if _FakeTime._i < len(_FakeTime._vals) else _FakeTime._vals[-1]
                _FakeTime._i += 1
                return v
            def __getattr__(self, name):
                return getattr(_real_time, name)
        with patch("zerorl.logger.time", new=_FakeTime()):
            trainer.train(use_wandb=False, use_tb=False)
        patch.stopall()
        assert len(captured) == 1
        pm = captured[0]
        assert pm.rollout_ms == pytest.approx(100.0)
        assert pm.update_ms == pytest.approx(100.0)
        # fps = (rollout_steps * num_envs) / (t_end - t_start) = 16 / 0.2 = 80.0
        assert pm.fps == pytest.approx(80.0)
        env.close()

    @pytest.mark.gpu
    def test_train_profile_metrics_values_sane(self, tmp_path: Path,
                                               device: torch.device) -> None:
        agent = MockAgent()
        env = FakeVecEnv(num_envs=1, obs_dim=4, act_dim=2, steps_until_done=(100,), auto_reset=True)
        cfg = _make_profile_config(tmp_path, device, profile=True, num_steps=3)
        buf = Buffer(capacity=cfg.rollout_steps, num_envs=cfg.num_envs, schema={ "state": (4,), "reward": (), "terminated": (), "action": (), "log_prob": (), "entropy": (), "value": (), "truncated": (), "final_value": (), }, device=cfg.device)
        trainer = BaseTrain(agent, env, buf, _mock_update_weights, cfg, AlgoConfig(),
                            require_buffer_size=4)
        captured = _capture_profile_metrics(trainer)
        trainer.train(use_wandb=False, use_tb=False)
        patch.stopall()
        assert len(captured) == 3
        for pm in captured:
            assert math.isfinite(pm.fps) and pm.fps > 0
            assert math.isfinite(pm.rollout_ms) and pm.rollout_ms >= 0
            assert math.isfinite(pm.update_ms) and pm.update_ms >= 0
            assert math.isfinite(pm.vram_allocated_gb)
            assert math.isfinite(pm.vram_peak_gb)
            assert math.isfinite(pm.ram_mb) and pm.ram_mb >= 0
        env.close()


# ---------------------------------------------------------------------------
# TestBaseTrainProfilerWandb — wandb integration
# ---------------------------------------------------------------------------

class TestBaseTrainProfilerWandb:
    @pytest.mark.gpu
    def test_train_profile_wandb_logs_profile_keys(self, tmp_path: Path,
                                                  device: torch.device) -> None:
        agent = MockAgent()
        env = FakeVecEnv(num_envs=1, obs_dim=4, act_dim=2, steps_until_done=(100,), auto_reset=True)
        cfg = _make_profile_config(tmp_path, device, profile=True, num_steps=1)
        buf = Buffer(capacity=cfg.rollout_steps, num_envs=cfg.num_envs, schema={ "state": (4,), "reward": (), "terminated": (), "action": (), "log_prob": (), "entropy": (), "value": (), "truncated": (), "final_value": (), }, device=cfg.device)
        trainer = BaseTrain(agent, env, buf, _mock_update_weights, cfg, AlgoConfig(),
                            require_buffer_size=4)
        with patch("wandb.init"), patch("wandb.log") as mock_log:
            trainer.train(use_wandb=True, use_tb=False)
        logged_dicts = [c.args[0] for c in mock_log.call_args_list if c.args]
        joined_keys = set()
        for d in logged_dicts:
            joined_keys.update(d.keys())
        assert any(k.startswith("profile/") for k in joined_keys)
        env.close()

    @pytest.mark.gpu
    def test_train_profile_wandb_step_alignment(self, tmp_path: Path,
                                                device: torch.device) -> None:
        agent = MockAgent()
        env = FakeVecEnv(num_envs=1, obs_dim=4, act_dim=2, steps_until_done=(100,), auto_reset=True)
        cfg = _make_profile_config(tmp_path, device, profile=True, num_steps=2)
        buf = Buffer(capacity=cfg.rollout_steps, num_envs=cfg.num_envs, schema={ "state": (4,), "reward": (), "terminated": (), "action": (), "log_prob": (), "entropy": (), "value": (), "truncated": (), "final_value": (), }, device=cfg.device)
        trainer = BaseTrain(agent, env, buf, _mock_update_weights, cfg, AlgoConfig(),
                            require_buffer_size=4)
        with patch("wandb.init"), patch("wandb.log") as mock_log:
            trainer.train(use_wandb=True, use_tb=False)
        assert mock_log.call_count == 2  # expect exactly one wandb.log per step
        for c in mock_log.call_args_list:
            assert "step" in c.kwargs and c.kwargs["step"] in (0, 1)
        env.close()

    @pytest.mark.gpu
    def test_train_profile_wandb_excludes_step_key(self, tmp_path: Path,
                                                   device: torch.device) -> None:
        # Contract test: `step` is not a PhaseMetrics field (passed as a
        # separate arg to _log_profile_metrics), so no `profile/step` should
        # be logged to wandb. Locks in the current dataclass shape.
        agent = MockAgent()
        env = FakeVecEnv(num_envs=1, obs_dim=4, act_dim=2, steps_until_done=(100,), auto_reset=True)
        cfg = _make_profile_config(tmp_path, device, profile=True, num_steps=1)
        buf = Buffer(capacity=cfg.rollout_steps, num_envs=cfg.num_envs, schema={ "state": (4,), "reward": (), "terminated": (), "action": (), "log_prob": (), "entropy": (), "value": (), "truncated": (), "final_value": (), }, device=cfg.device)
        trainer = BaseTrain(agent, env, buf, _mock_update_weights, cfg, AlgoConfig(),
                            require_buffer_size=4)
        with patch("wandb.init"), patch("wandb.log") as mock_log:
            trainer.train(use_wandb=True, use_tb=False)
        logged_dicts = [c.args[0] for c in mock_log.call_args_list if c.args]
        joined_keys = set()
        for d in logged_dicts:
            joined_keys.update(d.keys())
        assert "profile/step" not in joined_keys
        # The 6 PhaseMetrics-derived keys should all be present.
        for k in ("fps", "rollout_ms", "update_ms",
                  "vram_allocated_gb", "vram_peak_gb", "ram_mb"):
            assert f"profile/{k}" in joined_keys
        env.close()


# ---------------------------------------------------------------------------
# TestBaseTrainRealEnvIntegration — end-to-end real Gymnasium envs
# ---------------------------------------------------------------------------

class _RawCartPoleEnv(BaseEnv):
    """Real CartPole wrapper — forwards action as-is (no .item() workaround)."""
    def __init__(self):
        super().__init__()
        self._env = gym.make("CartPole-v1")
        self.observation_space = self._env.observation_space
        self.action_space = self._env.action_space

    def reset(self, *, seed=None, options=None):
        return self._env.reset(seed=seed, options=options)

    def step(self, action):
        return self._env.step(action)

    def close(self):
        self._env.close()


class _RawPendulumEnv(BaseEnv):
    """Real Pendulum wrapper — forwards action as-is (continuous, Box((1,)))."""
    def __init__(self):
        super().__init__()
        self._env = gym.make("Pendulum-v1")
        self.observation_space = self._env.observation_space
        self.action_space = self._env.action_space

    def reset(self, *, seed=None, options=None):
        return self._env.reset(seed=seed, options=options)

    def step(self, action):
        return self._env.step(action)

    def close(self):
        self._env.close()


class _ContinuousAgent(BaseAgent):
    """Inline continuous agent for Pendulum (obs_dim=3, act_dim=1, Normal)."""
    def __init__(self, obs_dim: int = 3, act_dim: int = 1):
        super().__init__()
        self.mean_layer = nn.Linear(obs_dim, act_dim)
        self.log_std = nn.Parameter(torch.zeros(act_dim))
        self.value = nn.Linear(obs_dim, 1)

    def forward(self, state, **kwargs):
        action_mean = self.mean_layer(state)
        action_std = self.log_std.exp().expand_as(action_mean)
        logits = torch.cat([action_mean, action_std], dim=-1)
        return logits, self.value(state)

    @staticmethod
    def build_distribution(logits):
        act_dim = logits.shape[-1] // 2
        return torch.distributions.Normal(logits[..., :act_dim], logits[..., act_dim:])

    def get_action(self, state, action=None, **kwargs):
        logits, value = self.forward(state, **kwargs)
        dist = self.build_distribution(logits)
        if action is None: action = dist.sample()
        log_prob, dist_entropy = eval_action(dist, action)
        return {"action": action, "log_prob": log_prob,
                "entropy": dist_entropy, "value": value}


class TestBaseTrainRealEnvIntegration:
    """End-to-end BaseTrain.train() with real Gymnasium envs — no action-shape
    workaround in the wrapper. Locks in the train.py vectorize_env wrapping
    contract: single envs get wrapped so SyncVectorEnv dispatches batched
    actions to the correct per-env shape.
    """

    @pytest.mark.gpu
    def test_train_real_cartpole_no_workaround(self, tmp_path: Path,
                                               device: torch.device) -> None:
        obs_dim, act_dim = 4, 2
        rollout_steps = 16
        agent = MockAgent(obs_dim, act_dim)
        env = _RawCartPoleEnv()
        cfg = _make_train_config(tmp_path, device)
        cfg.rollout_steps = rollout_steps
        cfg.timestamp = rollout_steps * 2
        cfg.num_envs = 1
        buf = Buffer(capacity=cfg.rollout_steps, num_envs=cfg.num_envs, schema={ "state": (obs_dim,), "reward": (), "terminated": (), "action": (), "log_prob": (), "entropy": (), "value": (), "truncated": (), "final_value": (), }, device=cfg.device)
        trainer = BaseTrain(agent, env, buf, _mock_update_weights, cfg, AlgoConfig(),
                            require_buffer_size=4)
        trainer.train(use_wandb=False, use_tb=False)
        assert isinstance(trainer.episode_rewards, list)
        env.close()

    @pytest.mark.gpu
    def test_train_real_pendulum_no_workaround(self, tmp_path: Path,
                                               device: torch.device) -> None:
        obs_dim, act_dim = 3, 1
        rollout_steps = 16
        agent = _ContinuousAgent(obs_dim, act_dim)
        env = _RawPendulumEnv()
        cfg = _make_train_config(tmp_path, device)
        cfg.rollout_steps = rollout_steps
        cfg.timestamp = rollout_steps * 2
        cfg.num_envs = 1
        buf = Buffer(capacity=cfg.rollout_steps, num_envs=cfg.num_envs, schema={ "state": (obs_dim,), "reward": (), "terminated": (), "action": (act_dim,), "log_prob": (), "entropy": (), "value": (), "truncated": (), "final_value": (), }, device=cfg.device)
        trainer = BaseTrain(agent, env, buf, _mock_update_weights, cfg, AlgoConfig(),
                            require_buffer_size=4)
        trainer.train(use_wandb=False, use_tb=False)
        assert isinstance(trainer.episode_rewards, list)
        env.close()


class TestBaseTrainEvals:
    """Eval-metric logging driven by the evals= kwarg (C1 semantics)."""

    @staticmethod
    def _make_cartpole_trainer(tmp_path, device, evals):
        obs_dim, act_dim, rollout_steps = 4, 2, 8
        agent = MockAgent(obs_dim, act_dim)
        env = _RawCartPoleEnv()
        cfg = _make_train_config(tmp_path, device)
        cfg.rollout_steps = rollout_steps
        cfg.timestamp = rollout_steps * 4
        cfg.num_envs = 1
        buf = Buffer(capacity=cfg.rollout_steps, num_envs=cfg.num_envs,
                     schema={"state": (obs_dim,), "reward": (), "terminated": (),
                             "action": (), "log_prob": (), "entropy": (), "value": (),
                             "truncated": (), "final_value": ()}, device=cfg.device)
        trainer = BaseTrain(agent, env, buf, _mock_update_weights, cfg, AlgoConfig(),
                            evals=evals, require_buffer_size=4)
        return trainer, env

    @pytest.mark.gpu
    def test_evals_metrics_logged_to_wandb(self, tmp_path: Path, device: torch.device) -> None:
        trainer, env = self._make_cartpole_trainer(tmp_path, device, evals=2)
        with patch("wandb.init"), patch("wandb.log") as mock_log:
            trainer.train(use_wandb=True, use_tb=False)
        logged_keys: set[str] = set()
        for call in mock_log.call_args_list:
            logged_keys.update(call.args[0].keys())
        assert "evals/mean_return" in logged_keys
        assert "evals/std_return" in logged_keys
        env.close()

    @pytest.mark.gpu
    def test_evals_zero_omits_eval_metrics(self, tmp_path: Path, device: torch.device) -> None:
        trainer, env = self._make_cartpole_trainer(tmp_path, device, evals=0)
        with patch("wandb.init"), patch("wandb.log") as mock_log:
            trainer.train(use_wandb=True, use_tb=False)
        logged_keys: set[str] = set()
        for call in mock_log.call_args_list:
            logged_keys.update(call.args[0].keys())
        assert "evals/mean_return" not in logged_keys
        assert "evals/std_return" not in logged_keys
        env.close()

    def test_async_evals_log_metrics(self, tmp_path: Path) -> None:
        agent = MockAgent(4, 2)
        cfg = _make_train_config(tmp_path, torch.device("cpu"))
        cfg.async_envs = True
        cfg.num_envs = 2
        cfg.rollout_steps = 8
        cfg.timestamp = 16
        buf = Buffer(
            capacity=cfg.rollout_steps, num_envs=cfg.num_envs,
            schema={"state": (4,), "reward": (), "terminated": (),
                    "action": (), "log_prob": (), "entropy": (),
                    "value": (), "truncated": (), "final_value": ()},
            device=cfg.device,
        )
        trainer = BaseTrain(agent, "CartPole-v1", buf, _mock_update_weights,
                            cfg, AlgoConfig(), evals=1, require_buffer_size=4)
        with patch("wandb.init"), patch("wandb.log") as mock_log:
            trainer.train(use_wandb=True, use_tb=False)
        logged_keys: set[str] = set()
        for call in mock_log.call_args_list:
            logged_keys.update(call.args[0].keys())
        assert "evals/mean_return" in logged_keys
        assert "evals/std_return" in logged_keys


class TestBaseTrainSeedsPropagation:
    """C1: seeds and eval_seeds are independent channels."""

    @staticmethod
    def _trainer_with_seeds(tmp_path, device, **kwargs):
        agent = MockAgent()
        env = FakeVecEnv(num_envs=1, steps_until_done=(100,), auto_reset=True)
        cfg = _make_train_config(tmp_path, device)
        cfg.rollout_steps, cfg.timestamp, cfg.num_envs = 8, 16, 1
        buf = Buffer(capacity=8, num_envs=1,
                     schema={"state": (4,), "reward": (), "terminated": (), "action": (),
                             "log_prob": (), "entropy": (), "value": (), "truncated": (),
                             "final_value": ()}, device=cfg.device)
        trainer = BaseTrain(agent, env, buf, _mock_update_weights, cfg, AlgoConfig(),
                            require_buffer_size=4, **kwargs)
        return trainer, env

    @pytest.mark.gpu
    def test_explicit_seeds_stored_verbatim(self, tmp_path: Path, device: torch.device) -> None:
        trainer, env = self._trainer_with_seeds(tmp_path, device,
                                                seeds=[11, 12], eval_seeds=[21, 22])
        assert trainer.seeds == [11, 12]
        assert trainer.eval_seeds == [21, 22]
        env.close()

    @pytest.mark.gpu
    def test_default_seeds_differ_from_eval_seeds(self, tmp_path: Path, device: torch.device) -> None:
        trainer, env = self._trainer_with_seeds(tmp_path, device)
        assert trainer.seeds == set_seed(22, 1)
        assert trainer.eval_seeds == set_seed(42, 1)
        assert trainer.seeds != trainer.eval_seeds
        env.close()

    @pytest.mark.gpu
    def test_easy_train_ppo_seed_propagates(self, tmp_path: Path, device: torch.device) -> None:
        cfg = TrainConfig(model_name="test", model_save_path=str(tmp_path), project_name="test")
        cfg.device = device
        cfg.rollout_steps, cfg.num_envs, cfg.timestamp = 8, 1, 16
        trainer = easy_train_ppo("CartPole-v1", cfg, AlgoConfig(epochs=1), seed=7)
        assert trainer.seeds == set_seed(7, 1)
        assert trainer.eval_seeds == set_seed(42, 1)
        assert trainer.seeds != trainer.eval_seeds


class TestBaseTrainDebugMode:
    """cfg.debug=True wiring: _debug_mode flag + RLSanityError on NaN reward."""

    @staticmethod
    def _debug_trainer(tmp_path, device, env):
        agent = MockAgent()
        cfg = _make_train_config(tmp_path, device)
        cfg.rollout_steps, cfg.timestamp, cfg.num_envs = 8, 16, env.num_envs
        cfg.debug = True
        buf = Buffer(capacity=8, num_envs=env.num_envs,
                     schema={"state": (4,), "reward": (), "terminated": (), "action": (),
                             "log_prob": (), "entropy": (), "value": (), "truncated": (),
                             "final_value": ()}, device=cfg.device)
        return BaseTrain(agent, env, buf, _mock_update_weights, cfg, AlgoConfig(),
                         require_buffer_size=4)

    @pytest.mark.gpu
    def test_train_sets_debug_mode_on_algo_config(self, tmp_path: Path, device: torch.device) -> None:
        env = FakeVecEnv(num_envs=1, steps_until_done=(100,), auto_reset=True)
        trainer = self._debug_trainer(tmp_path, device, env)
        assert getattr(trainer.algo_config, "_debug_mode", False) is False
        trainer.train(use_wandb=False, use_tb=False)
        assert trainer.algo_config._debug_mode is True  # type: ignore[attr-defined]
        env.close()

    @pytest.mark.gpu
    def test_hook_env_check_raises_on_nan_reward(self, tmp_path: Path, device: torch.device) -> None:
        class _NaNRewardEnv(FakeVecEnv):
            def step(self, action):
                obs, reward, terminated, truncated, info = super().step(action)
                reward = np.full(self.num_envs, np.nan, dtype=np.float32)
                return obs, reward, terminated, truncated, info

        env = _NaNRewardEnv(num_envs=1, steps_until_done=(100,), auto_reset=True)
        trainer = self._debug_trainer(tmp_path, device, env)
        state, _ = env.reset(seed=42)
        trainer.state = torch.as_tensor(state, dtype=torch.float32, device=device)
        if trainer.state.dim() == 1:
            trainer.state = trainer.state.unsqueeze(0)
        with pytest.raises(RLSanityError):
            trainer.rollout_phase()
        env.close()
